"""Physical host pages shared by the attention-TP ranks of one node.

Adapted from NVShreyas, sgl-project/sglang PR #60324, head
67e2ec19d31276699999c612db7b5ec3ba3b0089 (``pool_host/shared.py``).  This
release uses its own ``alloc_shm`` and attention-TP CPU group; it does not add
the donor's command-line switches or alternate backends.  Placement follows the
process memory policy rather than introducing a NUMA option.

Rank zero creates each memfd with :func:`alloc_shm`.  Every rank maps the same
buffer before rank zero closes its descriptor.  Mapping and ``cudaHostRegister``
failures are gathered so every rank sees the same startup error.  Device-to-host
writes are split by complete host page: ``host_page % world_size == rank``.
The recurrent/GDP host pools deliberately do not use this allocator.

Assumptions are the shipped single-node, replicated-KV attention-TP layout with
aligned host-slot allocation, ``page_first``/kernel write-through, and the
existing attention-TP MIN of ready write ACKs: a rank may read a shared page only
after its owner's write completion has been published.  There is no per-token
collective or CUDA readback.
"""

from __future__ import annotations

import logging
import math
import mmap
import os
import sys
import time

import torch

from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    _cuda_host_register,
    _cuda_host_unregister,
    _cuda_last_error,
)
from sglang.srt.mem_cache.storage.mmap import alloc_shm

logger = logging.getLogger(__name__)

# Python 3.13+ can map without keeping a private duplicate of the descriptor.
_MMAP_NO_FD = {"trackfd": False} if sys.version_info >= (3, 13) else {}


def _share_group():
    """The existing attention-TP group whose CPU group carries collectives."""
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_tp_group


def gather_setup_errors(error: Exception | None, group=None) -> list[tuple[int, str]]:
    """Gather a local setup failure without escaping before peer ranks arrive."""
    group = _share_group() if group is None else group
    ranks = getattr(group, "ranks", None) or list(range(group.world_size))
    if group.world_size == 1:
        if error is not None:
            return [(ranks[0], repr(error))]
        return []
    reports = [None] * group.world_size
    torch.distributed.all_gather_object(
        reports,
        repr(error) if error is not None else None,
        group=getattr(group, "cpu_group", group),
    )
    return [
        (ranks[index], report)
        for index, report in enumerate(reports)
        if report is not None
    ]


def _page_aligned_bytes(dims: tuple, dtype: torch.dtype) -> int:
    nbytes = math.prod(dims) * dtype.itemsize
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


def create_shared_memfd(
    dims: tuple, dtype: torch.dtype
) -> tuple[torch.Tensor, int, mmap.mmap]:
    """Create a prefaulted memfd without a Python 3.13 duplicate fd."""
    return alloc_shm(dims, dtype, trackfd=False)


def attach_shared_memfd(
    pid: int, fd: int, dims: tuple, dtype: torch.dtype
) -> tuple[torch.Tensor, mmap.mmap]:
    """Map another process's memfd through its still-open descriptor."""
    local_fd = os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR)
    try:
        expected_bytes = _page_aligned_bytes(dims, dtype)
        actual_bytes = os.fstat(local_fd).st_size
        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"shared memfd size mismatch: creator has {actual_bytes}, "
                f"local layout needs {expected_bytes}"
            )
        mm = mmap.mmap(
            local_fd,
            expected_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            **_MMAP_NO_FD,
        )
    finally:
        # The mapping, not this temporary descriptor, owns the attachment.
        os.close(local_fd)
    tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    return tensor, mm


class SharedHostTensorAllocator(HostTensorAllocator):
    """One memfd mapping per allocation, attached by every attention-TP rank."""

    shared_across_ranks = True

    def __init__(self):
        super().__init__()
        self.mms = []
        self._registered = []

    @classmethod
    def supports_hugetlb(cls) -> bool:
        # alloc_shm deliberately falls back to ordinary OS pages.
        return False

    @property
    def fd(self):
        # The creator descriptor is closed after the attach gather.  No fd is
        # exposed to storage backends after that point.
        return None

    @property
    def mm(self):
        return self.mms[-1] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", f"shared host pools are CPU memory; got {device!r}"
        self.dtype, self.dims = dtype, dims
        group = _share_group()
        rank, size = group.rank_in_group, group.world_size
        nbytes = _page_aligned_bytes(dims, dtype)

        if size == 1:
            tensor, fd, mm = create_shared_memfd(dims, dtype)
            os.close(fd)
            self.mms.append(mm)
            return tensor

        fd = None
        tensor = mm = None
        if rank == 0:
            try:
                tensor, fd, mm = create_shared_memfd(dims, dtype)
                offer = (
                    os.getpid(),
                    fd,
                    nbytes,
                    dims,
                    dtype,
                    None,
                )
            except Exception as exc:
                offer = (None, None, None, dims, dtype, repr(exc))
        else:
            offer = None

        box = [offer]
        try:
            torch.distributed.broadcast_object_list(
                box, src=group.ranks[0], group=group.cpu_group
            )
        except BaseException:
            if rank == 0 and fd is not None:
                os.close(fd)
            tensor = mm = None
            raise

        pid, root_fd, root_bytes, root_dims, root_dtype, creator_error = box[0]
        failure = None
        if creator_error is not None:
            if rank == 0 and fd is not None:
                os.close(fd)
                fd = None
            tensor = mm = None
            if rank == 0:
                failure = (
                    f"rank {rank}: rank 0 could not create the buffer: "
                    f"{creator_error}"
                )
        elif rank != 0:
            try:
                if (root_dims, root_dtype, root_bytes) != (dims, dtype, nbytes):
                    raise RuntimeError(
                        "rank 0 made a different buffer layout: "
                        "creator dims/dtype/bytes="
                        f"{(root_dims, root_dtype, root_bytes)!r}, "
                        f"local={(dims, dtype, nbytes)!r}"
                    )
                tensor, mm = attach_shared_memfd(pid, root_fd, dims, dtype)
            except Exception as exc:
                failure = f"rank {rank}: {exc!r}"

        # This gather is also the barrier keeping the creator fd open until all
        # attachments (or failures) have been observed by every rank.
        outcomes = [None] * size
        try:
            torch.distributed.all_gather_object(
                outcomes, failure, group=group.cpu_group
            )
        except BaseException:
            if rank == 0 and fd is not None:
                os.close(fd)
            tensor = mm = None
            raise
        failures = [outcome for outcome in outcomes if outcome is not None]
        if rank == 0 and fd is not None:
            os.close(fd)
        if failures:
            tensor = mm = None
            raise RuntimeError(
                "Shared host pool: buffer setup failed (" + "; ".join(failures) + ")"
            )

        self.mms.append(mm)
        logger.info(
            "Shared host buffer %.2f GB mapped by rank %d/%d (creator pid %d)",
            nbytes / 1e9,
            rank,
            size,
            pid,
        )
        return tensor

    def register(self, buffer: torch.Tensor) -> None:
        """Register locally on every rank and make any failure collective."""
        group = _share_group()
        rank, size = group.rank_in_group, group.world_size
        failure = None
        registered = False
        attempted = False
        first_rc = None
        try:
            if size == 2:
                previous_error = _cuda_last_error()
                if previous_error != 0:
                    failure = f"rank {rank}: preexisting CUDA error rc={previous_error}"
                else:
                    attempted = True
                    _cuda_host_register(buffer)
                    registered = True
            else:
                attempted = True
                _cuda_host_register(buffer)
                registered = True
        except Exception as exc:
            if not attempted and size == 2:
                failure = f"rank {rank}: CUDA status lookup failed: {exc!r}"
            else:
                if size == 2 and getattr(exc, "rc", None) == 1:
                    first_rc = 1
                failure = f"rank {rank}: {exc!r}"

        if size == 1:
            if failure is not None:
                self.release()
                buffer = None
                raise RuntimeError(f"Shared host pool: {failure}")
            self._registered.append(buffer)
            return

        outcomes = [None] * size
        try:
            torch.distributed.all_gather_object(
                outcomes, failure, group=group.cpu_group
            )
        except BaseException:
            if registered:
                _cuda_host_unregister(buffer)
            self.release()
            buffer = None
            raise
        failures = [outcome for outcome in outcomes if outcome is not None]
        if size == 2 and len(failures) == 1:
            if failure is not None and attempted:
                initial_failure = failure
                # Keep the peer's pin alive while this rank retries the same buffer.
                time.sleep(1)
                try:
                    _cuda_host_register(buffer)
                except Exception as exc:
                    registered = False
                    failure = f"{initial_failure}; retry rank {rank}: {exc!r}"
                else:
                    registered = True
                    failure = None
                    status_failure = None
                    try:
                        pending = _cuda_last_error()
                        if first_rc == 1 and pending == 1:
                            consumed = _cuda_last_error(consume=True)
                            if consumed != 1:
                                status_failure = (
                                    "CUDA status mismatch: expected rc=1, "
                                    f"got rc={consumed}"
                                )
                        elif pending != 0:
                            status_failure = f"distinct CUDA error rc={pending}"
                    except Exception as exc:
                        status_failure = f"CUDA status failure: {exc!r}"
                    if status_failure is not None:
                        failure = (
                            f"{initial_failure}; retry rank {rank} succeeded; "
                            f"{status_failure}"
                        )
            outcomes = [None] * size
            try:
                torch.distributed.all_gather_object(
                    outcomes, failure, group=group.cpu_group
                )
            except BaseException:
                if registered:
                    _cuda_host_unregister(buffer)
                self.release()
                buffer = None
                raise
            failures = [outcome for outcome in outcomes if outcome is not None]
        if failures:
            # A successful local registration must not survive a peer failure.
            if registered:
                _cuda_host_unregister(buffer)
            self.release()
            buffer = None
            raise RuntimeError(
                "Shared host pool: cudaHostRegister failed on " + "; ".join(failures)
            )
        self._registered.append(buffer)

    def rank_share_of(self, mapping_lengths: list[int]) -> list[int]:
        """Book one page-rounded physical share of each mapping to this rank."""
        size = _share_group().world_size
        shares = []
        for nbytes in mapping_lengths:
            mapping_bytes = -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE
            shares.append(-(-mapping_bytes // size))
        return shares

    def release(self) -> None:
        """Drop registrations and allocator-held mappings; idempotent."""
        for buffer in getattr(self, "_registered", []):
            try:
                _cuda_host_unregister(buffer)
            except Exception as exc:
                logger.warning("Shared host pool unregister failed: %s", exc)
        self._registered = []
        self.mms = []

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


def owner_filter(
    host_pool, host_indices: torch.Tensor, device_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep complete pages written by this attention-TP rank."""
    if host_indices.numel() != device_indices.numel():
        raise ValueError("host and device index counts differ")
    if host_indices.numel() == 0:
        return host_indices, device_indices
    group = _share_group()
    return split_by_page_owner(
        host_indices,
        device_indices,
        page_size=host_pool.page_size,
        rank=group.rank_in_group,
        size=group.world_size,
    )


def split_by_page_owner(
    host_indices: torch.Tensor,
    device_indices: torch.Tensor,
    *,
    page_size: int,
    rank: int,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select complete owned pages with CPU integer positions.

    Host indices must remain on the CPU until this selection is complete.  The
    resulting token positions are fixed-size int64 tensors; only those positions
    move to the device, where ``index_select`` gathers whole pages asynchronously.
    No boolean mask is sent to a CUDA tensor and no CUDA index is read back.
    """
    if host_indices.device.type != "cpu":
        raise ValueError("shared page-owner selection requires CPU host indices")
    if page_size <= 0 or size <= 0 or not 0 <= rank < size:
        raise ValueError("invalid page-owner rank/size/page_size")
    if host_indices.numel() != device_indices.numel():
        raise ValueError("host and device index counts differ")
    if host_indices.numel() == 0:
        return host_indices, device_indices
    if host_indices.numel() % page_size:
        raise ValueError("shared page writes require complete host pages")

    pages = host_indices.reshape(-1, page_size)
    page_ids = pages[:, 0] // page_size
    if not bool((pages // page_size == page_ids[:, None]).all()):
        raise ValueError("shared page writes require contiguous whole pages")
    page_mask = (page_ids % size) == rank
    if size == 1 or bool(page_mask.all()):
        return host_indices, device_indices

    owned_pages = torch.nonzero(page_mask, as_tuple=False).flatten()
    token_positions = (
        owned_pages[:, None] * page_size + torch.arange(page_size, dtype=torch.int64)
    ).reshape(-1)
    host_result = host_indices.index_select(0, token_positions).reshape(-1)
    device_positions = token_positions.to(device_indices.device, non_blocking=True)
    device_result = device_indices.index_select(0, device_positions).reshape(-1)
    if device_positions.is_cuda:
        # Both the unfiltered source and the position tensor are inputs to the
        # asynchronous gather.  Keep their storage alive on its active stream.
        current_stream = torch.cuda.current_stream(device_indices.device)
        device_indices.record_stream(current_stream)
        device_positions.record_stream(current_stream)
    return host_result, device_result
