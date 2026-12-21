# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Direct E4M3 tile reader for Mistral 5 ("LeChonk") FP8 prefill on SM120.

What this replaces, and what it does not. ``mistral5_fp8_kv.sparse_mqa_attention_fp8``
reads the block-scaled E4M3 cache correctly, but it reads it by *materializing* it:
every EXTEND step gathers the selection's E4M3 rows, casts them to BF16 and
multiplies each 128-value block by its scale, and because the selection is per
*query* row that expansion happens once per query row — at 2048 rows x 2048 slots x
1024 B that is ~4 GiB of logical BF16 output per full layer, repeated across the
model's DSA layers (34 sub-calls for a long prefill; 280 sparse launches for a
2049-token prompt), before the attention kernel re-reads it. The measurement that
motivated this module: 54,465 input tokens at 17.29 s TTFT (E4M3) against 13.27 s
(BF16), with an SM120 trace showing the gather / mask / dequant trio repeated per
query row. This module fuses the dequantization into the attention tile: the kernel
loads the selection's raw E4M3 bytes and their four FP32 power-of-two scales from
the pool's own buffers, scales them in FP32, casts the product to BF16 — the same
values the workspace held, exactly — and runs the BF16 dot with FP32 accumulation
the current path runs. Nothing is expanded; the only device-side temporaries are
the cleaned int32 slot ids (one per selection entry) and the output.

Scope is EXTEND on this model, on this device, for this cache. Decode keeps the
existing reader (its workspace is one row per request, not per query, and the
captured decode graph is already priced against it), BF16 is untouched, and this
module's entry point *is* the fallback: any input the guard below rejects — CPU,
fp16 query, a KV layout without one contiguous row per slot, any geometry the pool
itself would not have written — runs ``mistral5_fp8_kv.sparse_mqa_attention_fp8``
unchanged, so the prior reader stays a real reference on every path this one does
not claim.

The tile is adapted from ``layers/attention/qsa/sparse_attn.py``'s
``_sparse_gqa_chunk_prefill`` (sgl-project/sglang#56491, Apache-2.0), which is what
the BF16 cache and the E4M3 workspace both attend through: same online softmax
(exp2-domain, FP32 max / normalizer / accumulator, BF16 probabilities into the PV
dot), same trust contract — columns the row must not attend arrive as ``-1`` slot
ids, and a row that ends up with no valid key emits zeros rather than NaNs. What
changed is the K/V load (raw E4M3 bytes gathered by slot id, times the slot's own
block scale, instead of a BF16 workspace row addressed by position) and the slot
validity (this module cleans the selection before launch: negatives, the
allocator's reserved padding page, anything past the pool, and every stale tail
column past the row's own live count — *including positive ones*, because the
kernel rounds its read up to a whole tile and trusts the index inside that tail —
all of it masked before the loads and the softmax, by device-tensor math with no
host sync). The single-row-group machinery (``cu_q`` bookkeeping, the ``visible``
derivation through it, and the ``.item()`` that sized it) is gone: this grid is one
program per query row, which is the same shape the old path's launcher already sent
it. The checkpoint's scales are never bypassed: a stored block is read against the
exponents stored beside it, which are powers of two, so the FP32 scale-times-code
product is exact and the BF16 cast of it is exact up to BF16's exponent range —
the same argument :mod:`mistral5_fp8_kv` makes for its workspace, moved into the
kernel.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention import mistral5_fp8_kv
from sglang.srt.layers.attention.mistral5_fp8_kv import (
    MISTRAL5_FP8_KV_SCALES_PER_SLOT,
    MISTRAL5_FP8_SCALE_GROUP,
    physical_slot_mask,
)

__all__ = [
    "clean_slot_list",
    "sparse_mqa_attention_fp8_extend",
    "supports_fp8_extend_tile",
]

# One program per query row; every query head of the row is its BLOCK_M tile (MQA:
# one KV head, so no grouping is left to do). One fixed tile shape for the released
# geometry: BLOCK_N keys per tile, double-buffered on four warps. A keyed config
# table (the qsa tile has one) belongs to the day a second head width or a second
# GPU ships this path.
_BLOCK_N = 64
_NUM_WARPS = 4
_NUM_STAGES = 2

# The oldest CUDA architecture with hardware E4M3 conversion: Ada. Ampere and
# older keep the prior reader rather than assume a bitcast the device may not
# accelerate correctly (consumer Blackwell's SM120 is (12, 0)).
_MIN_E4M3_COMPUTE = (8, 9)


def _device_claimed(device: torch.device) -> bool:
    """Whether ``device`` is CUDA with hardware E4M3 support, checked host-side."""
    if device.type != "cuda":
        return False
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return tuple(capability) >= _MIN_E4M3_COMPUTE


def clean_slot_list(
    slots: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    page_size: int,
    num_slots: int,
) -> torch.Tensor:
    """The kernel's trust contract, enforced on device: what a row may not attend.

    Drops — to ``-1``, which is what the tile masks on — every column that is not a
    physical row (:func:`physical_slot_mask`: negatives, the reserved padding page,
    anything at or past the pool) and every column at or past the row's own live
    count, *before* any load or softmax happens. The live-count drop is what makes a
    stale table tail — a positive slot id of a sequence that has not reached this
    row yet — read as nothing rather than as a key; the kernel rounds its bound up
    to a whole tile and trusts the index inside the tail, so the drop cannot be
    deferred to it. Pure device-tensor math: no host read of any value, no host
    scalar to copy over, and the result is returned contiguous so the tile's
    ``row * keys + col`` addressing cannot silently walk a transposed view's
    strides (a strided slot table is legal input; the cleaned one is not).
    """
    valid = physical_slot_mask(slots, page_size=page_size, num_slots=num_slots)
    live = kv_lens.to(device=slots.device, dtype=torch.long).clamp(min=0).reshape(-1, 1)
    columns = torch.arange(slots.shape[-1], device=slots.device, dtype=torch.long).view(
        1, -1
    )
    return (
        slots.masked_fill(~(valid & (columns < live)), -1).to(torch.int32).contiguous()
    )


def supports_fp8_extend_tile(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    slots: torch.Tensor,
    kv_lens: torch.Tensor,
) -> bool:
    """Whether :func:`sparse_mqa_attention_fp8_extend` will run its kernel, or delegate.

    The released shape and nothing else: an E4M3 MQA cache of one contiguous row per
    slot, exactly ``MISTRAL5_FP8_KV_SCALES_PER_SLOT`` FP32 exponents beside each row
    (which for the writer's own geometry prices ``head_dim == 2 *
    MISTRAL5_FP8_SCALE_GROUP``), a BF16 query of that head width, int slot rows of
    the query count, integer lengths, one device for all of it, and a CUDA device
    whose architecture has hardware E4M3 — everything else falls to the reference
    reader. Slot-row strides may be anything (the kernel takes them explicitly);
    the feature axis may not be an interleaved gather. Strided slot/length inputs
    are accepted because the cleaning normalizes them; same shapes the pool itself
    guarantees, checked here rather than trusted, because the answer for a cache
    that fails them is the old path, not a wrong number.
    """
    if q.ndim != 3 or slots.ndim != 2 or kv_lens.ndim != 1 or kv_scales.ndim != 2:
        return False
    rows, _, head_dim = q.shape
    num_slots = k_cache.shape[0] if k_cache.ndim >= 1 else -1
    checks = [q.stride(2) == 1]
    for cache in (k_cache, v_cache):
        # One contiguous feature row per slot: the row stride may be anything (the
        # kernel takes it explicitly), the feature stride may not.
        checks.append(
            cache.ndim == 3
            and cache.dtype is torch.float8_e4m3fn
            and cache.shape[1] == 1
            and cache.shape[2] == head_dim
            and cache.stride(2) == 1
        )
    return bool(
        all(checks)
        and q.dtype is torch.bfloat16
        and head_dim == 2 * MISTRAL5_FP8_SCALE_GROUP
        and kv_scales.dtype is torch.float32
        and kv_scales.shape[1] == MISTRAL5_FP8_KV_SCALES_PER_SLOT
        and kv_scales.stride(1) == 1
        and kv_scales.shape[0] == num_slots == v_cache.shape[0]
        and slots.shape[0] == rows
        and slots.dtype in (torch.int32, torch.int64)
        and kv_lens.shape[0] == rows
        and kv_lens.dtype in (torch.int32, torch.int64)
        and all(
            other.device == q.device
            for other in (k_cache, v_cache, kv_scales, slots, kv_lens)
        )
        and _device_claimed(q.device)
    )


# Adapted from layers/attention/qsa/sparse_attn.py's _sparse_gqa_chunk_prefill
# (sgl-project/sglang#56491, Apache-2.0): one query row per program, the same
# online-softmax recurrence, the same -inf-masked tile; the K/V loads are raw E4M3
# rows gathered by slot id and scaled by their own block exponents.
@triton.jit
def _fp8_extend_tile(
    q_ptr,
    out_ptr,
    k_ptr,
    v_ptr,
    s_ptr,
    slots_ptr,
    kv_lens_ptr,
    sm_scale,
    keys,
    q_row_stride,
    q_head_stride,
    out_row_stride,
    out_head_stride,
    k_row_stride,
    v_row_stride,
    s_row_stride,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_len = tl.load(kv_lens_ptr + row).to(tl.int64)
    visible = tl.minimum(tl.maximum(kv_len, 0), keys.to(tl.int64))
    row_limit = tl.minimum(
        keys.to(tl.int64), ((visible + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    )

    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, GROUP)
    offs_n = tl.arange(0, BLOCK_N)
    head_mask = (offs_h < HEADS)[:, None]
    q_row = q_ptr + row * q_row_stride
    # The softmax scale rides in on the query, in the exp2 domain, exactly as the
    # BF16 path's tile folds it: (q * scale * log2e), FP32, back to the compute dtype.
    q0 = (
        tl.load(
            q_row + offs_h[:, None] * q_head_stride + offs_d[None, :],
            mask=head_mask,
            other=0.0,
        )
        * sm_scale
        * 1.4426950408
    ).to(tl.bfloat16)
    q1 = (
        tl.load(
            q_row + offs_h[:, None] * q_head_stride + (GROUP + offs_d)[None, :],
            mask=head_mask,
            other=0.0,
        )
        * sm_scale
        * 1.4426950408
    ).to(tl.bfloat16)

    max_value = tl.full([BLOCK_M], -1.0e30, tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tl.zeros([BLOCK_M, GROUP], tl.float32)
    acc1 = tl.zeros([BLOCK_M, GROUP], tl.float32)
    slot_row = slots_ptr + row * keys
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(slot_row + current, mask=current < keys, other=-1)
        valid = token >= 0
        # Clamp before the addressing (the paged index tile's trick): masked lanes
        # read nothing, but the -1 must not steer a *computed* address off the map.
        slot = tl.maximum(token, 0).to(tl.int64)
        # Four FP32 exponents per slot row, K blocks then V blocks — the checkpoint's
        # own, multiplied in never bypassed. A masked lane loads no byte and no
        # scale, so reserved-page residue (including its NaN) cannot leak.
        sk0 = tl.load(s_ptr + slot * s_row_stride, mask=valid, other=0.0)
        sk1 = tl.load(s_ptr + slot * s_row_stride + 1, mask=valid, other=0.0)
        sv0 = tl.load(s_ptr + slot * s_row_stride + 2, mask=valid, other=0.0)
        sv1 = tl.load(s_ptr + slot * s_row_stride + 3, mask=valid, other=0.0)
        k_base = k_ptr + slot[None, :] * k_row_stride
        v_base = v_ptr + slot[:, None] * v_row_stride
        # Raw E4M3 bytes, bitcast, scaled in FP32 (an exact product: the exponents
        # are powers of two) and cast to the BF16 the dot computes in — the same
        # values the materialized workspace held.
        k0 = (
            tl.load(k_base + offs_d[:, None], mask=valid[None, :], other=0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
            * sk0[None, :]
        ).to(tl.bfloat16)
        k1 = (
            tl.load(k_base + (GROUP + offs_d)[:, None], mask=valid[None, :], other=0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
            * sk1[None, :]
        ).to(tl.bfloat16)
        scores = tl.dot(q1, k1, tl.dot(q0, k0))
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        p_bf16 = probabilities.to(tl.bfloat16)
        v0 = (
            tl.load(v_base + offs_d[None, :], mask=valid[:, None], other=0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
            * sv0[:, None]
        ).to(tl.bfloat16)
        v1 = (
            tl.load(v_base + (GROUP + offs_d)[None, :], mask=valid[:, None], other=0)
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
            * sv1[:, None]
        ).to(tl.bfloat16)
        acc0 = tl.dot(p_bf16, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(p_bf16, v1, acc1 * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max

    # A row with no valid key (empty selection, all-masked tile, -1 padding the
    # cleaning left) has no softmax to run: it answers zero. The guard is what the
    # paged-mode branch of the tile this one was adapted from does; here the row's
    # live count is a device value the guard cannot pre-read, so it is unconditional.
    normalizer = tl.where(normalizer == 0, 1.0, normalizer)
    out_row = out_ptr + row * out_row_stride
    tl.store(
        out_row + offs_h[:, None] * out_head_stride + offs_d[None, :],
        acc0 / normalizer[:, None],
        mask=head_mask,
    )
    tl.store(
        out_row + offs_h[:, None] * out_head_stride + (GROUP + offs_d)[None, :],
        acc1 / normalizer[:, None],
        mask=head_mask,
    )


def sparse_mqa_attention_fp8_extend(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    slots: torch.Tensor,
    *,
    sm_scale: float,
    kv_lens: torch.Tensor,
    page_size: int,
    kernel: Optional[object] = None,
) -> torch.Tensor:
    """Sparse MQA straight off the E4M3 cache, dequantized inside the tile.

    Takes exactly what ``mistral5_fp8_kv.sparse_mqa_attention_fp8`` takes — the
    selection and per-row valid counts as the DSA stage produced them, the pool's
    own buffers — and returns ``[rows, heads, head_dim]``. On CUDA with the released
    geometry the answer comes from :func:`_fp8_extend_tile` with no BF16 workspace
    materialized per query row; on anything else it comes from the existing reader,
    unchanged — this entry is a mode dispatch, not a replacement of the reference.

    ``kernel`` exists for tests that stand in for the Triton launch and record what
    the cleaned selection would have been; production leaves it None.
    """
    if not supports_fp8_extend_tile(q, k_cache, v_cache, kv_scales, slots, kv_lens):
        return mistral5_fp8_kv.sparse_mqa_attention_fp8(
            q,
            k_cache,
            v_cache,
            kv_scales,
            slots,
            sm_scale=sm_scale,
            kv_lens=kv_lens,
            page_size=page_size,
            kernel=kernel,
        )
    rows, heads, head_dim = q.shape
    out = q.new_empty((rows, heads, head_dim))
    if rows == 0:
        return out
    num_slots = min(k_cache.shape[0], v_cache.shape[0], kv_scales.shape[0])
    cleaned = clean_slot_list(slots, kv_lens, page_size=page_size, num_slots=num_slots)
    kv_lens = kv_lens.to(device=slots.device, dtype=torch.int64).contiguous()
    # Reinterpreted, never expanded: same storage, strides for the kernel, zero bytes
    # copied even for a cache whose rows are a slice of a wider buffer.
    k_bytes = k_cache.view(torch.uint8)
    v_bytes = v_cache.view(torch.uint8)
    block_m = max(16, triton.next_power_of_2(heads))
    _fp8_extend_tile[(rows,)](
        q,
        out,
        k_bytes,
        v_bytes,
        kv_scales,
        cleaned,
        kv_lens,
        float(sm_scale),
        cleaned.shape[1],
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        k_bytes.stride(0),
        v_bytes.stride(0),
        kv_scales.stride(0),
        GROUP=MISTRAL5_FP8_SCALE_GROUP,
        HEADS=heads,
        BLOCK_M=block_m,
        BLOCK_N=_BLOCK_N,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return out
