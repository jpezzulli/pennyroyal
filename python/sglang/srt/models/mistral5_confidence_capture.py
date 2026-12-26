"""Opt-in local confidence rows for the Nano W4 native MTP draft."""

from __future__ import annotations

import atexit
import hashlib
import logging
import os
import queue
import tempfile
import threading
import uuid
import weakref

import torch

logger = logging.getLogger(__name__)

_MAX_ROWS = 16
_MAX_RUN_ROWS = 1_000_000
_SLOT_COUNT = 4
_BATCH_ROWS = 2048
_FLUSH_SECONDS = 0.05
_GROUP_REQUEST = 0
_GROUP_SESSION = 1


def _algorithm_name(value) -> str:
    return str(getattr(value, "name", value)).upper()


def _map_sha256(path: str, token_map) -> str:
    if os.path.isfile(path):
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    # A repo id is resolved by load_token_map; hash its stable contents rather
    # than the cache directory chosen for this process.
    digest = hashlib.sha256()
    for token_id in token_map.tolist():
        digest.update(str(int(token_id)).encode("ascii"))
        digest.update(b",")
    return digest.hexdigest()


def _cpu_copy(tensor):
    return torch.empty(
        tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=False
    ).copy_(tensor)


def create_nano_w4_recorder(capture_dir, config, quant_config, device):
    """Return a recorder only for the qualified Nano launch shape."""
    from sglang.srt.models.mistral5 import _wide_native_draft
    from sglang.srt.runtime_context import get_model, get_parallel, get_spec
    from sglang.srt.speculative.spec_utils import load_token_map

    try:
        spec = get_spec()
        parallel = get_parallel()
        eligible = (
            _wide_native_draft(config)
            and int(config.hidden_size) == 3072
            and int(config.vocab_size) == 262144
            and int(getattr(config, "mtp_n_layers", 0) or 0) == 1
            and bool(getattr(config, "mtp_shortcut_moe", False))
            and int(getattr(config, "num_key_value_heads", 0) or 0) == 1
            and int(parallel.tp_size) == 1
            and int(parallel.attn_tp_size) == 1
            and _algorithm_name(spec.speculative_algorithm) in ("EAGLE", "NEXTN")
            and int(spec.speculative_num_steps) == 3
            and int(spec.speculative_eagle_topk) == 1
            and int(spec.speculative_num_draft_tokens) == 4
            and not getattr(spec, "speculative_use_rejection_sampling", False)
            and not getattr(spec, "speculative_adaptive", False)
            and getattr(quant_config, "get_name", lambda: "")() == "mistral5_mxfp4"
            and bool(getattr(spec, "speculative_token_map", None))
        )
    except (
        AssertionError,
        AttributeError,
        ImportError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        eligible = False
    if not eligible:
        return None
    if not os.path.isabs(capture_dir):
        raise ValueError("SGLANG_NANO_W4_CAPTURE_DIR must be an absolute path")

    token_map = load_token_map(spec.speculative_token_map)
    if len(token_map) != 65536:
        return None
    model = get_model()
    checkpoint = getattr(model, "model_path", "") or getattr(
        config, "_name_or_path", ""
    )
    revision = getattr(model, "revision", "") or getattr(config, "revision", "")
    return NanoW4ConfidenceRecorder(
        capture_dir,
        checkpoint=str(checkpoint),
        revision=str(revision or ""),
        map_sha256=_map_sha256(spec.speculative_token_map, token_map),
        device=device,
    )


class NanoW4ConfidenceRecorder:
    """Fixed-device staging plus bounded, asynchronous local shard writing."""

    def __init__(self, capture_dir, *, checkpoint, revision, map_sha256, device):
        self._device = torch.device(device)
        self._cuda = self._device.type == "cuda"
        self._device_module = (
            torch.get_device_module(self._device) if self._cuda else None
        )
        self._pin_memory = self._cuda
        self._checkpoint = checkpoint
        self._revision = revision
        self._map_sha256 = map_sha256
        self._run_id = uuid.uuid4().hex
        self._root = os.path.abspath(capture_dir)
        root_existed = os.path.exists(self._root)
        os.makedirs(self._root, mode=0o700, exist_ok=True)
        if not root_existed:
            os.chmod(self._root, 0o700)
        self._run_dir = os.path.join(self._root, f"run-{self._run_id}")
        os.mkdir(self._run_dir, mode=0o700)
        os.chmod(self._run_dir, 0o700)

        # Allocated before graph capture; replay refreshes these fixed addresses.
        self._hidden = torch.empty(
            (_MAX_ROWS, 3072), dtype=torch.bfloat16, device=self._device
        )
        self._gap = torch.empty(_MAX_ROWS, dtype=torch.float32, device=self._device)
        self._top_values = torch.empty(
            (_MAX_ROWS, 2), dtype=torch.float32, device=self._device
        )
        self._top_indices = torch.empty(
            (_MAX_ROWS, 2), dtype=torch.int64, device=self._device
        )
        self._valid = torch.zeros((), dtype=torch.bool, device=self._device)
        self._staged_rows = torch.zeros((), dtype=torch.int64, device=self._device)
        self._slots = []
        self._free_slots = queue.Queue()
        for index in range(_SLOT_COUNT):
            slot = {
                "hidden": torch.empty(
                    (_MAX_ROWS, 3072),
                    dtype=torch.bfloat16,
                    device="cpu",
                    pin_memory=self._pin_memory,
                ),
                "gap": torch.empty(
                    _MAX_ROWS,
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=self._pin_memory,
                ),
                "accept_lens": torch.empty(
                    _MAX_ROWS,
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=self._pin_memory,
                ),
                "context_len": torch.empty(
                    _MAX_ROWS,
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=self._pin_memory,
                ),
                "valid": torch.empty(
                    (), dtype=torch.bool, device="cpu", pin_memory=self._pin_memory
                ),
                "staged_rows": torch.empty(
                    (), dtype=torch.int64, device="cpu", pin_memory=self._pin_memory
                ),
                "event": self._device_module.Event() if self._cuda else None,
            }
            self._slots.append(slot)
            self._free_slots.put_nowait(index)
        self._pending = queue.Queue()
        self._lock = threading.Lock()
        self._request_ids = weakref.WeakKeyDictionary()
        self._session_groups = weakref.WeakKeyDictionary()
        self._bare_session_groups = {}
        self._request_count = 0
        self._session_count = 0
        self._failed = False
        self._run_complete = False
        self._reserved_rows = 0
        self._rows_written = 0
        self._dropped_rows = 0
        self._dropped_rounds = 0
        self._round = 0
        self._shard = 0
        self._writer = threading.Thread(
            target=self._write_loop, name="nano-w4-confidence", daemon=True
        )
        self._writer.start()
        atexit.register(self._drain)

    def _fail(self, message):
        with self._lock:
            self._failed = True
        logger.error("Nano W4 confidence recorder: %s", message)

    def _drop(self, rows, rounds=1):
        with self._lock:
            self._dropped_rows += rows
            self._dropped_rounds += rounds

    def _request_metadata(self, req):
        request_id = self._request_ids.get(req)
        if request_id is None:
            self._request_count += 1
            request_id = self._request_count
            self._request_ids[req] = request_id

        session = getattr(req, "session", None)
        session_id = getattr(req, "session_id", None)
        group_id = None
        if session is not None:
            group_id = self._session_groups.get(session)
            if group_id is None:
                self._session_count += 1
                group_id = self._session_count
                self._session_groups[session] = group_id
        elif session_id:
            key = (
                hashlib.sha256(str(session_id).encode("utf-8")).digest(),
                getattr(req, "session_generation", None),
            )
            group_id = self._bare_session_groups.get(key)
            if group_id is None:
                self._session_count += 1
                group_id = self._session_count
                self._bare_session_groups[key] = group_id
        if group_id is None:
            return request_id, request_id, _GROUP_REQUEST
        return request_id, group_id, _GROUP_SESSION

    def stage(self, hidden_states, next_token_logits):
        """Capture the last proposal C hidden and raw-logit top-two gap."""
        try:
            with self._lock:
                if self._failed or self._run_complete:
                    return
            self._valid.fill_(False)
            rows = hidden_states.shape[0] if hidden_states is not None else 0
            self._staged_rows.fill_(rows)
            if rows == 0 or rows > _MAX_ROWS:
                return
            if (
                hidden_states.shape[1] != 3072
                or next_token_logits is None
                or next_token_logits.shape[0] != rows
                or next_token_logits.shape[1] != 65536
            ):
                logger.error(
                    "Nano W4 confidence recorder: unsupported capture shape rows=%d",
                    rows,
                )
                return
            self._hidden[:rows].copy_(hidden_states)
            torch.topk(
                next_token_logits,
                2,
                dim=-1,
                out=(self._top_values[:rows], self._top_indices[:rows]),
            )
            torch.sub(
                self._top_values[:rows, 0],
                self._top_values[:rows, 1],
                out=self._gap[:rows],
            )
            self._valid.fill_(True)
        except Exception as exc:
            self._fail(f"stage failed: {exc}")

    def commit(self, batch, accept_lens):
        """Copy one verified round without reading CUDA values on the server."""
        slot_index = None
        copied = False
        reserved = False
        rows = 0
        try:
            reqs = batch.reqs
            rows = len(reqs)
            mode = batch.forward_mode
            if not mode.is_target_verify() or mode.is_idle() or rows == 0:
                return
            if rows > _MAX_ROWS:
                self._drop(rows)
                return
            if accept_lens is None or batch.seq_lens is None:
                return
            if (
                batch.seq_lens.ndim != 1
                or accept_lens.ndim != 1
                or batch.seq_lens.shape[0] < rows
                or accept_lens.shape[0] < rows
            ):
                self._drop(rows)
                logger.error("Nano W4 confidence recorder: live row shape mismatch")
                return
            with self._lock:
                if self._failed or self._run_complete:
                    return
            try:
                slot_index = self._free_slots.get_nowait()
            except queue.Empty:
                self._drop(rows)
                return
            with self._lock:
                if self._failed or self._run_complete:
                    self._free_slots.put_nowait(slot_index)
                    slot_index = None
                    return
                if self._reserved_rows + rows > _MAX_RUN_ROWS:
                    self._run_complete = True
                    self._dropped_rows += rows
                    self._dropped_rounds += 1
                    self._free_slots.put_nowait(slot_index)
                    slot_index = None
                    return
                self._reserved_rows += rows
                reserved = True
                self._round += 1
                round_id = self._round

            # Reserve a slot and row capacity before allocating anonymous IDs.
            request_ids = []
            group_ids = []
            group_kinds = []
            for req in reqs:
                request_id, group_id, group_kind = self._request_metadata(req)
                request_ids.append(request_id)
                group_ids.append(group_id)
                group_kinds.append(group_kind)

            slot = self._slots[slot_index]
            if self._cuda:
                stream = self._device_module.current_stream(self._device)
                for tensor in (accept_lens, batch.seq_lens):
                    if tensor.is_cuda:
                        tensor.record_stream(stream)
            copied = True
            slot["hidden"][:rows].copy_(self._hidden[:rows], non_blocking=True)
            slot["gap"][:rows].copy_(self._gap[:rows], non_blocking=True)
            slot["accept_lens"][:rows].copy_(accept_lens[:rows], non_blocking=True)
            slot["context_len"][:rows].copy_(batch.seq_lens[:rows], non_blocking=True)
            slot["valid"].copy_(self._valid, non_blocking=True)
            slot["staged_rows"].copy_(self._staged_rows, non_blocking=True)
            if self._cuda:
                slot["event"].record(stream)
                done_event = slot["event"]
            else:
                done_event = None
            self._pending.put_nowait(
                {
                    "slot": slot_index,
                    "event": done_event,
                    "rows": rows,
                    "round_id": round_id,
                    "hidden": slot["hidden"][:rows],
                    "gap": slot["gap"][:rows],
                    "accept_lens": slot["accept_lens"][:rows],
                    "context_len": slot["context_len"][:rows],
                    "valid": slot["valid"],
                    "staged_rows": slot["staged_rows"],
                    "request_ids": request_ids,
                    "group_ids": group_ids,
                    "group_kinds": group_kinds,
                }
            )
            if self._reserved_rows == _MAX_RUN_ROWS:
                with self._lock:
                    self._run_complete = True
        except Exception as exc:
            if slot_index is not None and not copied:
                self._free_slots.put_nowait(slot_index)
                if reserved:
                    with self._lock:
                        self._reserved_rows -= rows
            self._fail(f"commit failed: {exc}")

    def _copy_record(self, record):
        completed = False
        try:
            if record["event"] is not None:
                record["event"].synchronize()
            completed = True
            if not bool(record["valid"].item()):
                self._drop(record["rows"])
                return None
            if int(record["staged_rows"].item()) < record["rows"]:
                self._drop(record["rows"])
                return None
            return {
                "rows": record["rows"],
                "round_id": record["round_id"],
                "hidden": _cpu_copy(record["hidden"]),
                "gap": _cpu_copy(record["gap"]),
                "accept_lens": _cpu_copy(record["accept_lens"]),
                "context_len": _cpu_copy(record["context_len"]),
                "request_ids": list(record["request_ids"]),
                "group_ids": list(record["group_ids"]),
                "group_kinds": list(record["group_kinds"]),
            }
        except Exception as exc:
            self._drop(record["rows"])
            self._fail(f"writer copy failed: {exc}")
            return None
        finally:
            if completed:
                self._free_slots.put_nowait(record["slot"])

    def _discard_record(self, record):
        completed = False
        try:
            if record["event"] is not None:
                record["event"].synchronize()
            completed = True
            self._drop(record["rows"])
        except Exception as exc:
            self._drop(record["rows"])
            logger.error("Nano W4 confidence recorder: discard failed: %s", exc)
        finally:
            if completed:
                self._free_slots.put_nowait(record["slot"])

    def _write_loop(self):
        batch = []
        batch_rows = 0
        while True:
            try:
                record = self._pending.get(timeout=_FLUSH_SECONDS)
            except queue.Empty:
                if batch:
                    self._write_batch(batch)
                    batch = []
                    batch_rows = 0
                with self._lock:
                    done = self._run_complete or self._failed
                if done and self._pending.empty():
                    return
                continue
            with self._lock:
                failed = self._failed
            if failed:
                self._discard_record(record)
                continue
            copied = self._copy_record(record)
            if copied is not None:
                if batch and batch_rows + copied["rows"] > _BATCH_ROWS:
                    self._write_batch(batch)
                    batch = []
                    batch_rows = 0
                batch.append(copied)
                batch_rows += copied["rows"]
                if batch_rows >= _BATCH_ROWS:
                    self._write_batch(batch)
                    batch = []
                    batch_rows = 0
            with self._lock:
                done = self._run_complete or self._failed
            if done and self._pending.empty():
                if batch:
                    self._write_batch(batch)
                    batch = []
                    batch_rows = 0
                return

    def _write_batch(self, records):
        try:
            accept_lens = torch.cat([r["accept_lens"] for r in records])
            if bool(((accept_lens < 1) | (accept_lens > 4)).any()):
                raise ValueError("accept_lens outside the 1..4 decode range")
            tensors = {
                "hidden": torch.cat([r["hidden"] for r in records], dim=0),
                "logit_gap": torch.cat([r["gap"] for r in records], dim=0),
                "accept_lens": accept_lens,
                "accepted": accept_lens - 1,
                "context_len": torch.cat([r["context_len"] for r in records]),
                "concurrency": torch.cat(
                    [
                        torch.full(
                            (r["rows"],), r["rows"], dtype=torch.int64, device="cpu"
                        )
                        for r in records
                    ]
                ),
                "group_id": torch.cat(
                    [
                        torch.tensor(r["group_ids"], dtype=torch.int64, device="cpu")
                        for r in records
                    ]
                ),
                "group_kind": torch.cat(
                    [
                        torch.tensor(r["group_kinds"], dtype=torch.int64, device="cpu")
                        for r in records
                    ]
                ),
                "request_id": torch.cat(
                    [
                        torch.tensor(r["request_ids"], dtype=torch.int64, device="cpu")
                        for r in records
                    ]
                ),
                "round_id": torch.cat(
                    [
                        torch.full(
                            (r["rows"],), r["round_id"], dtype=torch.int64, device="cpu"
                        )
                        for r in records
                    ]
                ),
            }
            with self._lock:
                self._shard += 1
                shard = self._shard
                metadata = {
                    "format": "nano_w4_confidence_v1",
                    "run_id": self._run_id,
                    "shard": str(shard),
                    "checkpoint": self._checkpoint,
                    "revision": self._revision,
                    "fr_spec_map_sha256": self._map_sha256,
                    "fr_spec_map_rows": "65536",
                    "group_kind_request": str(_GROUP_REQUEST),
                    "group_kind_session": str(_GROUP_SESSION),
                    "rows": str(sum(r["rows"] for r in records)),
                    "rows_written": str(
                        self._rows_written + sum(r["rows"] for r in records)
                    ),
                    "dropped_rows": str(self._dropped_rows),
                    "dropped_rounds": str(self._dropped_rounds),
                }
            final = os.path.join(self._run_dir, f"shard-{shard:06d}.safetensors")
            if os.path.exists(final):
                raise FileExistsError(final)
            fd, temporary = tempfile.mkstemp(
                prefix=".shard-", suffix=".tmp", dir=self._run_dir
            )
            os.close(fd)
            try:
                from safetensors.torch import save_file

                save_file(tensors, temporary, metadata=metadata)
                os.chmod(temporary, 0o600)
                os.replace(temporary, final)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            with self._lock:
                self._rows_written += sum(r["rows"] for r in records)
        except Exception as exc:
            with self._lock:
                self._failed = True
                self._dropped_rows += sum(r["rows"] for r in records)
                self._dropped_rounds += len(records)
            logger.error("Nano W4 confidence shard write failed: %s", exc)

    def _drain(self):
        with self._lock:
            self._run_complete = True
        self._writer.join(timeout=2.0)
