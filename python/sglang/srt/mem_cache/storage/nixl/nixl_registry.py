"""NIXL memory-registration helpers, exposed as context managers.

A ``NixlRegistry`` instance bundles the agent, the memory type, and
(optionally) the file manager.  Its ``storage(...)`` method is a context
manager that performs the entire register-and-build-descs sequence for
the storage side of a transfer on entry, yields the ``xfer_descs`` (or
None on failure), and unwinds ``agent.deregister_memory`` plus any
``os.close(fd)`` on exit.

The host side is pre-registered up front by ``HiCacheNixl`` and is not
touched per transfer.
"""

import errno
import logging
import os
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Callable, List, Optional

from .nixl_utils import NixlFileManager

logger = logging.getLogger(__name__)


def _buffer_sizes(buffers) -> Optional[List[int]]:
    """Per-buffer byte sizes for ``(addr, len)`` tuple inputs."""
    if not buffers or not isinstance(buffers[0], tuple):
        return None
    return [b[1] for b in buffers]


class NixlRegistry:
    """Owns the (agent, mem_type, file_manager) triple and provides a
    context manager for the storage side of a transfer.

    A single instance is created once per HiCacheNixl in __init__ and
    reused for every transfer.
    """

    def __init__(
        self,
        agent,
        mem_type: str,
        file_manager: Optional[NixlFileManager] = None,
        on_probe_space_error: Optional[Callable[[], bool]] = None,
        space_retry_interval: Optional[float] = None,
    ):
        self.agent = agent
        self.mem_type = mem_type
        self.file_manager = file_manager
        self._on_probe_space_error = on_probe_space_error
        self._space_retry_interval = space_retry_interval
        # OBJ devIds key a process-wide map in the NIXL OBJ plugin
        # (devIdToObjKey_) that is not protected by a lock, so concurrent
        # OBJ registrations must use disjoint devId ranges. Allocate them
        # from a single monotonic counter.
        self._obj_devid_lock = threading.Lock()
        self._obj_devid_next = 1
        # Path-mode FILE registrations are also keyed by caller-supplied
        # devId, so overlapping backup and prefetch registrations need
        # disjoint ranges as well.
        self._file_devid_lock = threading.Lock()
        self._file_devid_next = 1
        self.path_mode = mem_type == "FILE" and self._probe_path_mode()
        if mem_type == "FILE" and self.path_mode:
            logger.info("HiCacheNixl: path-mode FILE registration active.")
        elif mem_type == "FILE":
            # TODO: NIXL 1.3.0 adds path-mode support; remove this fd fallback once 1.3.0 is widely installed.
            logger.info(
                "HiCacheNixl: the installed NIXL build does not "
                "support path-mode FILE registration; using legacy "
                "fd registration."
            )

    @contextmanager
    def _open_files(self, paths: List[str], create: bool):
        """Open fds for ``paths``; close all of them on exit.

        Yields the list of fds, or None if any open fails (already-opened
        fds are closed before returning by the same ``finally``).
        """
        fds: List[int] = []
        try:
            for path in paths:
                fd = self.file_manager.open_file(path, create=create)
                if fd is None:
                    yield None
                    return
                fds.append(fd)
            yield fds
        finally:
            for fd in fds:
                self.file_manager.close_file(fd)

    @contextmanager
    def _registered(self, items: List[tuple], mem_type: str):
        """Register ``items`` with NIXL; deregister on exit.

        Yields the registration handle, or None if registration fails.
        """
        reg = None
        if items:
            reg_descs = self.agent.get_reg_descs(items, mem_type)
            if reg_descs is not None:
                try:
                    reg = self.agent.register_memory(reg_descs)
                except Exception as e:
                    logger.error(f"Failed to register memory of type {mem_type}: {e}")
        try:
            yield reg
        finally:
            if reg is not None:
                try:
                    self.agent.deregister_memory(reg)
                except Exception as e:
                    logger.debug("deregister_memory skipped: %s", e)

    def _probe_path_mode(self) -> bool:
        """Probe whether NIXL uses the path in FILE metaInfo.

        A legacy registration uses the open fd and ignores metaInfo. A
        path-mode registration creates the separate path, so inspect the
        private directory rather than inferring support from exceptions.
        """
        # Route through a writable bucket, not a traverse-only namespace root.
        base_dir = (
            os.path.dirname(self.file_manager.get_file_path("nixl-probe"))
            if self.file_manager is not None and self.file_manager.base_dirs
            else None
        )
        # Match direct I/O for NIXL and the fallback descriptor.
        direct = self.file_manager is not None and self.file_manager.use_direct_io
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        if direct and hasattr(os, "O_DIRECT"):
            flags |= os.O_DIRECT

        # Only scratch setup is retryable; agent and cleanup errors propagate.
        recovered = False
        peer_retry = (
            self._on_probe_space_error is None
            and self._space_retry_interval is not None
        )
        peer_deadline = None
        first_space_error = None
        peer_final_attempt = False
        while True:
            if (
                peer_retry
                and not peer_final_attempt
                and peer_deadline is not None
                and time.monotonic() >= peer_deadline
            ):
                peer_final_attempt = True
            stack = ExitStack()
            space_probe = None
            try:
                tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(dir=base_dir))
                fd = os.open(os.path.join(tmp_dir, "fd"), flags, 0o600)
                stack.callback(os.close, fd)
                if not peer_final_attempt and (
                    (self._on_probe_space_error is not None and not recovered)
                    or peer_retry
                ):
                    space_probe = stack.enter_context(
                        tempfile.NamedTemporaryFile(dir=tmp_dir)
                    )
            except OSError as e:
                if (
                    peer_retry
                    and peer_deadline is None
                    and e.errno in (errno.ENOSPC, errno.EDQUOT)
                ):
                    peer_deadline = time.monotonic() + self._space_retry_interval
                    first_space_error = e
                stack.close()
                if e.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                if peer_retry:
                    if peer_final_attempt:
                        raise first_space_error
                    remaining = peer_deadline - time.monotonic()
                    if remaining <= 0:
                        # Make one final probe with only the required
                        # scratch directory and fd at the deadline.
                        peer_final_attempt = True
                        continue
                    # Later distributed sync groups are created after this
                    # initializer; waiting for them here would not work.
                    time.sleep(min(0.1, remaining))
                    continue
                if recovered or self._on_probe_space_error is None:
                    raise
                self._on_probe_space_error()
                recovered = True
                continue
            except BaseException:
                stack.close()
                raise
            break

        with stack:
            if space_probe is not None:
                space_probe.close()
            path = os.path.join(tmp_dir, "path")
            spec = "rw,create,direct" if direct else "rw,create"
            reg_descs = self.agent.get_reg_descs(
                [(0, 4096, fd, f"{spec}:{path}")], "FILE"
            )
            if reg_descs is None:
                raise RuntimeError("NIXL returned no FILE registration descriptors")
            reg = self.agent.register_memory(reg_descs)
            if reg is None:
                raise RuntimeError("NIXL returned no FILE registration result")
            try:
                created = os.path.basename(path) in os.listdir(tmp_dir)
            finally:
                self.agent.deregister_memory(reg)
            return created

    def _allocate_file_dev_ids(self, count: int) -> range:
        with self._file_devid_lock:
            base = self._file_devid_next
            self._file_devid_next += count
        return range(base, base + count)

    @contextmanager
    def storage(self, buffers, keys, direction):
        """Open + register the storage side; deregister and close fds on exit.

        Yields the storage xfer_descs, or None on failure.  For the FILE
        backend, files are created (O_CREAT) when ``direction == "WRITE"``.
        """
        sizes = _buffer_sizes(buffers)
        if sizes is None:
            yield None
            return

        if self.mem_type == "FILE":
            if self.path_mode:
                parts = ["rw", "create"] if direction == "WRITE" else ["ro"]
                if self.file_manager.use_direct_io:
                    parts.append("direct")
                spec = ",".join(parts)
                dev_ids = self._allocate_file_dev_ids(len(keys))
                tuples = [
                    (0, sizes[i], dev_id, f"{spec}:{keys[i]}")
                    for i, dev_id in enumerate(dev_ids)
                ]
                with self._registered(tuples, "FILE") as reg:
                    if reg is None:
                        yield None
                        return
                    yield reg.trim()
            else:
                with self._open_files(keys, create=(direction == "WRITE")) as fds:
                    if fds is None:
                        yield None
                        return
                    tuples = [(0, sizes[i], fds[i], keys[i]) for i in range(len(keys))]
                    with self._registered(tuples, "FILE") as reg:
                        if reg is None:
                            yield None
                            return
                        yield self.agent.get_xfer_descs(
                            [(0, sizes[i], fds[i]) for i in range(len(fds))], "FILE"
                        )
        else:  # OBJ
            # Reg tuple: (addr=0, size, devId, metaInfo=key).
            # Xfer tuple: (addr=0, size, devId). devId links each xfer desc
            # back to its registered object's metaInfo, so devIds must be
            # unique within the list AND globally unique across concurrent
            # storage() calls (the OBJ plugin's devIdToObjKey_ map is shared
            # and unlocked). NIXL's pybind layer requires position 3 to be
            # int, hence the key goes in metaInfo (position 4).
            n = len(keys)
            with self._obj_devid_lock:
                base = self._obj_devid_next
                self._obj_devid_next += n
            dev_ids = list(range(base, base + n))
            tuples = [(0, sizes[i], dev_ids[i], keys[i]) for i in range(n)]
            with self._registered(tuples, "OBJ") as reg:
                if reg is None:
                    yield None
                    return
                yield self.agent.get_xfer_descs(
                    [(0, sizes[i], dev_ids[i]) for i in range(n)],
                    self.mem_type,
                )
