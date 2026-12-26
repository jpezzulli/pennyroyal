"""Background disk cleaner for the NIXL FILE HiCache backend."""

from __future__ import annotations

import concurrent.futures
import logging
import math
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable, Optional

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.storage.nixl.nixl_routing import BUCKET_HEX_CHARS

logger = logging.getLogger(__name__)

# GiB units: the cache byte budget is configured in gibibytes.
GIBIBYTE = 1024**3
_DEFAULT_INTERVAL_SEC = 30.0
_QUOTA_REFRESH_SEC = 300.0
_DEFAULT_RECHECK_GROUPS = 50
_REFRESH_QUEUE_SIZE = 64
_REFRESH_STOP = object()
_STOP_TIMEOUT_SEC = 90.0
_ALLOC_BLOCK_BYTES = 512
_QUOTA_TARGET_FRACTION = 0.9
_DEFAULT_HIGH_WATERMARK = 80.0
_DEFAULT_LOW_WATERMARK = 70.0
_RANK_SUFFIX_RE = re.compile(r"_(\d+)_(\d+)$")
_KV_SUFFIXES = ("_k", "_v")
_POOL_NAME_PATTERN = "|".join(
    sorted((re.escape(pool.value) for pool in PoolName), key=len, reverse=True)
)
_HYBRID_COMPONENT_SUFFIX_RE = re.compile(
    rf"_(?:{_POOL_NAME_PATTERN})(?:_(?:temporal|conv_\d+|[kv]|\d+))?$"
    # Flash-Next stores both PLE states alongside the same Mamba checkpoint.
    rf"|_{PoolName.MAMBA.value}_ple_(?:short_conv|ngram)$"
)
_BUCKET_NAME_RE = re.compile(rf"^[0-9a-f]{{{BUCKET_HEX_CHARS}}}$")


@dataclass
class _GroupInfo:
    """Metadata for one logical cache key group in a cleaner tick."""

    base_key: str
    mtime: float = 0.0
    size: int = 0
    allocated: int = 0
    # path -> scan-time allocated bytes, so bytes proven gone during unlink
    # (even by another actor) can be credited against the quota estimate.
    paths: dict[str, int] = field(default_factory=dict)
    # Physical files in one logical group can hash to different base dirs
    # because TP-rank and zero-copy K/V suffixes are part of the routed key.
    base_dirs: set[str] = field(default_factory=set)


def _parse_group_key(name: str) -> str:
    """Return the logical cache-key group for one NIXL FILE object name.

    The physical names are produced by ``HiCacheNixl._get_suffixed_key``,
    ``HiCacheNixl._get_key_list_from_meta``, and
    ``HiCacheNixl._get_hybrid_component_keys``.
    """
    stem = name
    stem = _HYBRID_COMPONENT_SUFFIX_RE.sub("", stem)
    for suffix in _KV_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    match = _RANK_SUFFIX_RE.search(stem)
    if match is not None:
        stem = stem[: match.start()]
    return stem


def _allocated_bytes(stat_result: os.stat_result) -> int:
    """Allocated on-disk bytes for quota accounting (not apparent file length).

    Uses st_blocks * 512 so sparse files are counted by real disk usage; falls
    back to apparent size on platforms without st_blocks.
    """
    blocks = getattr(stat_result, "st_blocks", None)
    if blocks is None:
        return stat_result.st_size
    return blocks * _ALLOC_BLOCK_BYTES


def _safe_unlink(path: str, estimated_bytes: int = 0) -> tuple[bool, int]:
    """Best-effort unlink; returns (removed, gone_bytes).

    ``removed`` says whether this call unlinked the file. ``gone_bytes`` is the
    allocated size (st_blocks-based, never the apparent sparse length) of a
    file that is gone afterwards -- deleted by this call or already removed by
    another actor -- so stale scan-time quota estimates can still be credited
    and the cleaner does not over-evict newer groups. A genuine unlink failure
    where the file stays on disk is never credited.
    """
    try:
        measured = _allocated_bytes(os.stat(path))
    except FileNotFoundError:
        logger.debug("NIXL L3 file already removed before cleanup: %s", path)
        return False, estimated_bytes
    except OSError:
        logger.debug("Failed to stat NIXL L3 file %s", path, exc_info=True)
        return False, 0
    try:
        os.unlink(path)
        return True, measured
    except FileNotFoundError:
        logger.debug("NIXL L3 file vanished during cleanup: %s", path)
        return False, measured
    except OSError:
        logger.debug("Failed to unlink NIXL L3 file %s", path, exc_info=True)
        return False, 0


def warn_on_cache_filesystem_pressure(
    storage_dirs: list[str] | str,
    high_watermark: float,
) -> None:
    """Log a startup warning when a configured NIXL FILE cache filesystem is
    full, reaches four fifths of the configured cleanup high watermark, or is
    at/above that watermark.

    The advisory threshold is exactly four fifths of the operator's own
    ``high_watermark``, derived with ``Decimal`` and compared against the raw
    integer statvfs counts (via the threshold's ``as_integer_ratio``) rather
    than a hard-coded percentage. This scales for any preset and does not miss
    the exact-boundary case to binary-float round-up (e.g. an 80.4% preset must
    advise at exactly 64.32%, but the float ``80.4 * 4 / 5`` evaluates to
    64.32000000000001 and skips it). The FULL and at/above-cleanup states are
    decided first, and a non-finite (``nan``/``inf``) watermark -- which the
    backend's float parser can produce -- simply skips the advisory instead of
    raising inside the Decimal comparison.

    Retired-cache cleanup is owned by the user; this is a read-only inspection
    that never scans, deletes, or touches cache contents, and it runs even
    when the automatic HiCacheL3Cleaner is disabled. It uses one statvfs per
    configured directory -- probing the nearest existing parent when a fresh
    namespace has not been created yet -- logs at most once per distinct
    filesystem, and swallows inspection failures so warning checks can never
    crash serving.
    """
    if isinstance(storage_dirs, str):
        storage_dirs = [storage_dirs]
    seen_devices: set[int] = set()
    for path in storage_dirs:
        if not path:
            continue
        try:
            # Only the probe is absolutized (relative user paths would walk
            # to '' and statvfs('') fails); the message keeps the configured
            # path verbatim.
            probe = os.path.abspath(path)
            while not os.path.exists(probe):
                parent = os.path.dirname(probe)
                if parent == probe:
                    break
                probe = parent
            stat = os.statvfs(probe)
            device = os.stat(probe).st_dev
            if device in seen_devices:
                continue
            seen_devices.add(device)
            frsize = stat.f_frsize or stat.f_bsize
            total = stat.f_blocks * frsize
            available = stat.f_bavail * frsize
            used_pct = 100.0 * (total - available) / total if total > 0 else 0.0
            inode_total = stat.f_files
            free_inodes = stat.f_favail
            inode_used_pct = (
                100.0 * (inode_total - free_inodes) / inode_total
                if inode_total > 0
                else 0.0
            )
            exhausted = (total > 0 and available == 0) or (
                inode_total > 0 and free_inodes == 0
            )
            if exhausted:
                state = "FULL"
            elif used_pct >= high_watermark or inode_used_pct >= high_watermark:
                state = (
                    f"at or above the configured {high_watermark:.1f}% "
                    "pressure threshold"
                )
            elif math.isfinite(high_watermark):
                # Advisory fires at exactly four fifths of the operator's
                # configured cleanup watermark. Express the threshold as its
                # exact integer ratio and compare with integer cross-products,
                # so very large statvfs counts never round through the Decimal
                # context and a usage reading landing exactly on an 80.4%
                # preset's 64.32% boundary is not skipped by the float
                # ``80.4 * 4 / 5 == 64.32000000000001`` round-up. The message
                # preserves the precise configured watermark (e.g. 85.12 ->
                # 68.096%, not 85.1 -> 68.08%).
                warning_watermark = Decimal(str(high_watermark)) * 4 / 5
                ratio_num, ratio_den = warning_watermark.as_integer_ratio()
                if (
                    total > 0
                    and (total - available) * 100 * ratio_den >= ratio_num * total
                ) or (
                    inode_total > 0
                    and (inode_total - free_inodes) * 100 * ratio_den
                    >= ratio_num * inode_total
                ):
                    advisory_pct = format(warning_watermark, "f")
                    configured_pct = format(Decimal(str(high_watermark)), "f")
                    state = (
                        f"at or above the {advisory_pct}% startup advisory "
                        f"(four fifths of the configured {configured_pct}% "
                        "cleanup threshold)"
                    )
                else:
                    continue
            else:
                # A nan/inf cleanup watermark has no sensible fraction; the
                # FULL and cleanup states above already handled what applies.
                continue
            inode_note = (
                f", {free_inodes} of {inode_total} inodes free"
                if inode_total > 0
                else ""
            )
            logger.warning(
                "HiCacheNixl: the filesystem holding cache path %s is %s "
                "(%.1f%% used, %.2f GiB free%s). Retired-cache cleanup is "
                "owned by the user: free space if needed by removing only "
                "old cache namespaces you know are no longer used, and leave "
                "this active cache path and its contents untouched.",
                path,
                state,
                used_pct,
                available / GIBIBYTE,
                inode_note,
            )
        except Exception:
            # Warning inspection is best-effort; never fail serving over it.
            logger.debug(
                "Could not check cache filesystem pressure for %s",
                path,
                exc_info=True,
            )


class HiCacheL3Cleaner:
    """Delete old NIXL FILE cache entries when disk usage exceeds watermarks.

    An optional ``max_cache_bytes`` budget (0 disables it) adds cache-owned
    quota pressure: cleanup also triggers when the allocated size of the
    configured storage dirs exceeds the budget, evicting oldest groups first
    down to 90% of the cap. The budget is a soft periodic target, not a hard
    reservation or write admission limit; concurrent writers can transiently
    exceed it.

    Cleanup operates on physical file names only, so it is compatible with MHA,
    MLA, and DSA naming as long as the keys are generated by ``HiCacheNixl``.
    """

    def __init__(
        self,
        storage_dirs: list[str] | str,
        tp_rank: int,
        *,
        high_watermark: float = _DEFAULT_HIGH_WATERMARK,
        low_watermark: float = _DEFAULT_LOW_WATERMARK,
        interval_sec: float = _DEFAULT_INTERVAL_SEC,
        recheck_groups: int = _DEFAULT_RECHECK_GROUPS,
        unlink_workers: Optional[int] = None,
        max_cache_bytes: float = 0,
        file_manager: Any = None,
    ) -> None:
        if isinstance(storage_dirs, str):
            storage_dirs = [storage_dirs] if storage_dirs else []
        self.storage_dirs = [path for path in storage_dirs if path]
        self.file_manager = file_manager
        self.tp_rank = tp_rank
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark
        self.interval_sec = interval_sec
        self.recheck_groups = max(1, recheck_groups)
        self.max_cache_bytes = float(max_cache_bytes or 0)
        if not math.isfinite(self.max_cache_bytes) or self.max_cache_bytes < 0:
            raise ValueError(
                "L3 cleaner max_cache_bytes must be a finite number >= 0 "
                "(0 disables the cache-owned quota), got "
                f"{self.max_cache_bytes!r}"
            )
        self.quota_target_bytes = self.max_cache_bytes * _QUOTA_TARGET_FRACTION
        self.unlink_workers = unlink_workers or max(
            8, 8 * max(len(self.storage_dirs), 1)
        )

        if self.low_watermark >= self.high_watermark:
            raise ValueError(
                "L3 cleaner low_watermark must be lower than high_watermark "
                f"(low_watermark={self.low_watermark}, "
                f"high_watermark={self.high_watermark})"
            )

        self._stop = threading.Event()
        self._stop_lock = threading.Lock()
        self._drain_deadline: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        # Jobs carry only key metadata; this thread owns path routing.
        self._refresh_queue: queue.Queue = queue.Queue(maxsize=_REFRESH_QUEUE_SIZE)
        self._disk_usage_uncertain = False
        self._scan_complete = True
        self._quota_estimate: Optional[int] = None
        self._quota_baseline_at = 0.0
        self._quota_samples: dict[int, int] = {}
        self._quota_root_ids: dict[str, tuple[int, int]] = {}
        self._statvfs_cache: dict[str, Any] = {}

    def start(self) -> None:
        """Start the cleaner thread on TP rank 0."""
        if self.tp_rank != 0 or not self.storage_dirs:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._invalidate_quota()
        self._thread = threading.Thread(
            target=self._loop, name="hicache-l3-cleaner", daemon=True
        )
        self._thread.start()
        if self.max_cache_bytes > 0:
            budget = (
                f"{self.max_cache_bytes / (1024**3):.2f} GiB (evict to "
                f"{self.quota_target_bytes / (1024**3):.2f} GiB)"
            )
        else:
            budget = "disabled"
        logger.info(
            "HiCacheL3Cleaner started: dirs=%s high=%.1f%% low=%.1f%% "
            "interval=%.1fs unlink_workers=%d budget=%s",
            self.storage_dirs,
            self.high_watermark,
            self.low_watermark,
            self.interval_sec,
            self.unlink_workers,
            budget,
        )

    def enqueue_refresh(
        self, keys: tuple[str, ...], config_suffix: str, is_zero_copy: bool
    ) -> None:
        """Queue one immutable restore without blocking or building paths."""
        if self._stop.is_set():
            return
        try:
            self._refresh_queue.put_nowait((keys, config_suffix, is_zero_copy))
        except queue.Full:
            logger.debug("NIXL L3 refresh queue full; dropping refresh job")

    def stop(self) -> None:
        """Stop the cleaner thread if it was started."""
        with self._stop_lock:
            # Repeated stops reuse the original deadline.
            if self._drain_deadline is None:
                self._drain_deadline = time.monotonic() + _STOP_TIMEOUT_SEC
            self._stop.set()
        if self._thread is not None:
            # A full queue already has work to wake the consumer; otherwise
            # the sentinel wakes an idle wait. Never evict refresh work here.
            try:
                self._refresh_queue.put_nowait(_REFRESH_STOP)
            except queue.Full:
                pass
            remaining = max(0.0, self._drain_deadline - time.monotonic())
            self._thread.join(timeout=remaining)
            if not self._thread.is_alive():
                self._thread = None

    def _disk_usage_pct(self, path: str) -> float:
        try:
            stat = os.statvfs(path)
            self._statvfs_cache[path] = stat
        except OSError:
            self._statvfs_cache.pop(path, None)
            self._disk_usage_uncertain = True
            return 0.0
        total = stat.f_blocks * stat.f_frsize
        if total == 0:
            self._disk_usage_uncertain = True
            return 0.0
        available = stat.f_bavail * stat.f_frsize
        return 100.0 * (total - available) / total

    def _refresh_expired(self) -> bool:
        return (
            self._drain_deadline is not None
            and time.monotonic() >= self._drain_deadline
        )

    def _refresh_mtime(self, job) -> None:
        keys, config_suffix, is_zero_copy = job
        for key in keys:
            if self._refresh_expired():
                return
            representative = key + config_suffix
            if is_zero_copy:
                representative += "_k"
            try:
                path = self.file_manager.get_file_path(representative)
                if self._refresh_expired():
                    return
                os.utime(path)
            except OSError:
                # Missing files and metadata errors must not stop later files.
                logger.debug(
                    "NIXL L3 could not refresh file for key %s", key, exc_info=True
                )

    def _loop(self) -> None:
        # Refresh work never moves next_tick; pressure checks stay periodic.
        next_tick = time.monotonic()
        # On stop, drain queued refreshes without starting another scan.
        while not self._stop.is_set() or not self._refresh_queue.empty():
            if self._refresh_expired():
                # Abandon queued work without starting more timestamp writes.
                while True:
                    try:
                        self._refresh_queue.get_nowait()
                    except queue.Empty:
                        break
                break
            if not self._stop.is_set() and time.monotonic() >= next_tick:
                try:
                    self._tick()
                except Exception:
                    logger.warning("NIXL L3 cleaner tick failed", exc_info=True)
                next_tick = time.monotonic() + self.interval_sec
                continue

            timeout = (
                0 if self._stop.is_set() else max(0.0, next_tick - time.monotonic())
            )
            try:
                job = self._refresh_queue.get(timeout=timeout)
            except queue.Empty:
                continue
            if job is not _REFRESH_STOP:
                self._refresh_mtime(job)

    def _invalidate_quota(self) -> None:
        self._quota_estimate = None
        self._quota_baseline_at = 0.0
        self._quota_samples = {}
        self._quota_root_ids = {}

    def _quota_sample(self) -> tuple[dict[int, int], dict[str, tuple[int, int]]]:
        """Sample used bytes once per filesystem and identify every root."""
        samples: dict[int, int] = {}
        root_ids: dict[str, tuple[int, int]] = {}
        for path in self.storage_dirs:
            info = os.stat(path)
            root_ids[os.path.abspath(path)] = (info.st_dev, info.st_ino)
            if info.st_dev in samples:
                continue
            vfs = self._statvfs_cache.get(path)
            if vfs is None:
                vfs = os.statvfs(path)
            frsize = getattr(vfs, "f_frsize", 0) or getattr(vfs, "f_bsize", 0)
            free = getattr(vfs, "f_bfree", None)
            if free is None:
                free = vfs.f_bavail
            if vfs.f_blocks <= 0 or frsize <= 0:
                raise OSError("invalid filesystem sample")
            used = (vfs.f_blocks - free) * frsize
            if used < 0:
                raise OSError("invalid filesystem usage")
            # f_bfree measures physical growth; pressure above still uses
            # f_bavail exactly as before.
            samples[info.st_dev] = int(used)
        return samples, root_ids

    def _quota_update(
        self, samples: dict[int, int], root_ids: dict[str, tuple[int, int]]
    ) -> tuple[bool, bool]:
        """Return (skip_walk, may_seed_baseline) for a cool quota tick."""
        initialized = bool(self._quota_root_ids or self._quota_samples)
        if (self._quota_estimate is not None or initialized) and (
            self._quota_root_ids != root_ids
            or self._quota_samples.keys() != samples.keys()
        ):
            self._invalidate_quota()
            self._quota_samples = samples
            self._quota_root_ids = root_ids
            return False, False
        if self._quota_estimate is not None:
            for dev, used in samples.items():
                previous = self._quota_samples[dev]
                if used > previous:
                    self._quota_estimate += used - previous
            if (
                self._quota_estimate <= self.max_cache_bytes
                and time.monotonic() - self._quota_baseline_at < _QUOTA_REFRESH_SEC
            ):
                self._quota_samples = samples
                self._quota_root_ids = root_ids
                return True, False
        self._quota_samples = samples
        self._quota_root_ids = root_ids
        return False, True

    def _tick(self) -> bool:
        self._disk_usage_uncertain = False
        self._statvfs_cache.clear()
        initial_pcts = {path: self._disk_usage_pct(path) for path in self.storage_dirs}
        hot_dirs = {
            path for path, pct in initial_pcts.items() if pct >= self.high_watermark
        }
        uncertain_pcts = self._disk_usage_uncertain or any(
            not math.isfinite(pct) for pct in initial_pcts.values()
        )
        quota_enabled = self.max_cache_bytes > 0
        if not quota_enabled or hot_dirs or uncertain_pcts or self.tp_rank != 0:
            self._invalidate_quota()
        if not hot_dirs and not quota_enabled:
            return False

        quota_seed_ok = False
        if quota_enabled and not hot_dirs and not uncertain_pcts and self.tp_rank == 0:
            try:
                samples, root_ids = self._quota_sample()
            except Exception:
                self._invalidate_quota()
            else:
                skip, quota_seed_ok = self._quota_update(samples, root_ids)
                if skip:
                    return False

        # A real walk establishes fresh physical accounting.  An incomplete
        # walk must not leave the previous low estimate reusable.
        self._quota_estimate = None
        self._quota_baseline_at = 0.0
        scan_start = time.perf_counter()
        groups: dict[str, _GroupInfo] = {}
        self._scan_complete = True
        for base_dir in self.storage_dirs:
            self._scan_base_dir(base_dir, groups)

        # Soft cache-owned budget across this cleaner's configured storage dirs
        # (the active namespace). Concurrent writers can transiently exceed it.
        cache_bytes = sum(group.allocated for group in groups.values())
        quota_pressure = quota_enabled and cache_bytes > self.max_cache_bytes
        if not quota_pressure and (
            not hot_dirs
            or not any(group.base_dirs & hot_dirs for group in groups.values())
        ):
            # No quota pressure and no group lives on a hot filesystem.
            if quota_seed_ok and self._scan_complete:
                self._quota_estimate = cache_bytes
                self._quota_baseline_at = time.monotonic()
            else:
                self._invalidate_quota()
            return False

        # A fresh scan, not the estimate, decides whether cleanup is needed.
        self._invalidate_quota()
        ordered = sorted(groups.values(), key=lambda group: group.mtime)
        deleted_groups = 0
        deleted_files = 0
        bytes_deleted = 0
        # Soft quota budget: start from the scan-time estimate and decrement
        # with bytes this tick proved gone (deleted here or already removed by
        # another actor); the next tick re-scans and re-establishes usage.
        # The running estimate also drives batch planning, so a large
        # recheck_groups cannot wipe groups far past the quota target.
        remaining_bytes = cache_bytes

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.unlink_workers,
            thread_name_prefix="hicache-l3-unlink",
        ) as pool:
            idx = 0
            while idx < len(ordered) and not self._stop.is_set():
                if quota_pressure and remaining_bytes <= self.quota_target_bytes:
                    quota_pressure = False
                batch, consumed = self._next_batch(
                    ordered, idx, hot_dirs, quota_pressure, remaining_bytes
                )
                idx += consumed
                if not batch:
                    break
                items = list(self._iter_group_paths(batch))
                paths = [path for path, _allocated in items]
                estimates = [allocated for _path, allocated in items]
                for removed, gone_bytes in pool.map(_safe_unlink, paths, estimates):
                    # ``gone_bytes`` is 0 for genuine unlink failures where the
                    # file remains, so those are never credited as freed.
                    remaining_bytes -= gone_bytes
                    if removed:
                        deleted_files += 1
                        bytes_deleted += gone_bytes
                deleted_groups += len(batch)

                filesystem_ok = all(
                    self._disk_usage_pct(path) < self.low_watermark for path in hot_dirs
                )
                quota_ok = (
                    not quota_pressure or remaining_bytes <= self.quota_target_bytes
                )
                if filesystem_ok and quota_ok:
                    break

        final_pcts = {path: self._disk_usage_pct(path) for path in self.storage_dirs}
        quota_note = ""
        if quota_enabled:
            quota_note = ", cache_bytes=%.2f->%.2f GiB of %.2f GiB budget" % (
                cache_bytes / (1024**3),
                max(remaining_bytes, 0) / (1024**3),
                self.max_cache_bytes / (1024**3),
            )
        logger.info(
            "NIXL L3 cleanup: deleted %d groups / %d files (%.2f GiB) in %.1fs, "
            "initial_hot=%s final=%s%s",
            deleted_groups,
            deleted_files,
            bytes_deleted / (1024**3),
            time.perf_counter() - scan_start,
            {path: f"{initial_pcts[path]:.1f}%" for path in hot_dirs},
            {path: f"{pct:.1f}%" for path, pct in final_pcts.items()},
            quota_note,
        )
        return True

    def _next_batch(
        self,
        ordered: list[_GroupInfo],
        start: int,
        hot_dirs: set[str],
        quota_pressure: bool,
        remaining_bytes: float,
    ) -> tuple[list[_GroupInfo], int]:
        """Take the next oldest-first batch of groups worth deleting now.

        While the quota is over its target every group is a candidate, but
        the batch stops as soon as its planned allocated bytes would bring
        the running estimate to the quota target (whole-group granularity),
        so even a large recheck_groups deletes only about as many groups as
        the budget requires instead of a full batch. Once the quota target
        is reached (or without quota pressure), only groups on hot
        filesystems remain, so filesystem pressure cannot evict unrelated
        cold groups after quota pressure was already relieved.
        """
        batch: list[_GroupInfo] = []
        planned_bytes = 0
        index = start
        while index < len(ordered) and len(batch) < self.recheck_groups:
            group = ordered[index]
            index += 1
            if not (quota_pressure or group.base_dirs & hot_dirs):
                continue
            batch.append(group)
            if quota_pressure:
                planned_bytes += group.allocated
                if remaining_bytes - planned_bytes <= self.quota_target_bytes:
                    break
        return batch, index - start

    def _scan_base_dir(self, base_dir: str, groups: dict[str, _GroupInfo]) -> None:
        if not os.path.isdir(base_dir):
            self._scan_complete = False
            return
        try:
            bucket_entries = list(os.scandir(base_dir))
        except OSError:
            self._scan_complete = False
            logger.warning("NIXL L3 cleaner failed to scan %s", base_dir, exc_info=True)
            return

        for bucket_entry in bucket_entries:
            try:
                is_bucket_dir = bucket_entry.is_dir(follow_symlinks=False)
            except OSError:
                self._scan_complete = False
                continue
            if (
                not is_bucket_dir
                or _BUCKET_NAME_RE.fullmatch(bucket_entry.name) is None
            ):
                continue
            self._scan_bucket(base_dir, bucket_entry.path, groups)

    def _scan_bucket(
        self, base_dir: str, bucket_path: str, groups: dict[str, _GroupInfo]
    ) -> None:
        try:
            entries = list(os.scandir(bucket_path))
        except OSError:
            self._scan_complete = False
            logger.debug(
                "NIXL L3 cleaner skipped bucket %s", bucket_path, exc_info=True
            )
            return

        for entry in entries:
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                stat = entry.stat(follow_symlinks=False)
            except OSError:
                self._scan_complete = False
                continue

            group_key = _parse_group_key(entry.name)
            group = groups.setdefault(group_key, _GroupInfo(group_key))
            group.paths[entry.path] = _allocated_bytes(stat)
            group.base_dirs.add(base_dir)
            group.size += stat.st_size
            group.allocated += _allocated_bytes(stat)
            group.mtime = max(group.mtime, stat.st_mtime)

    def _iter_group_paths(
        self, groups: Iterable[_GroupInfo]
    ) -> Iterable[tuple[str, int]]:
        """Yield (path, scan-time allocated bytes) for every file in ``groups``."""
        seen: set[str] = set()
        for group in groups:
            for path, allocated in sorted(group.paths.items()):
                if path in seen:
                    continue
                seen.add(path)
                yield path, allocated
