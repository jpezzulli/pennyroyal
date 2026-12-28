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
"""E4M3 attention K/V cache for Mistral 5 ("LeChonk") sparse MQA on SM120.

The released Nano checkpoints train with an FP8 KV cache
(``text_config.dsa_fp8_kv_cache``), and the reference writer and readers are the
pinned donor tree
https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia
— ``sparse_mqa_fp8_cache.py`` (writer), ``sparse_mqa.py`` (backend) and
``sparse_mqa_triton.py`` (kernels), Apache-2.0. Their native unit is a 528-byte row
per token::

    [K e4m3 (256) | V e4m3 (256) | sk0 sk1 sv0 sv1 : 4 x fp32]

one power-of-two scale per 128 values, scales ordered K-block-0, K-block-1,
V-block-0, V-block-1. This module reproduces that *format and arithmetic*; it does
not reproduce that *allocation*. Pennyroyal already stores the full-attention K/V
payload in the MHA pool's own per-slot row buffers (``MHATokenToKVPool`` with
``dtype=float8_e4m3fn``, hence ``store_dtype=uint8``) and the DSA pool already
allocates the block scales beside them
(``Mistral5DsaTokenToKVPool.kv_scales``, ``[layers, slots, 4]`` uint8), so the
payload and exponent bytes are split three ways here::

    k_buffer[layer][slot][:256]       row[0:256]
    v_buffer[layer][slot][:256]       row[256:512]
    kv_scales[layer][slot][:4]        row[512:516]

Three strided buffers instead of one contiguous row is the whole adaptation, and it
is not free: the payload costs what an FP8 KV cache costs anywhere else in the tree
and the exponents cost 4 more bytes per token per attention layer. The donor's
528-byte native row is therefore 516 bytes in this stored representation.

Why a BF16 workspace loses nothing: E4M3 carries 3 explicit mantissa bits and BF16
carries 7, both share FP32's exponent range, and every scale here is an exact power
of two, so ``fp8 -> bf16 -> * scale`` is exact. That is the donor's own argument for
its kernel ("whose power-of-two scales keep its bf16 matmuls exact"), and it is the
reason the read path below can dequantize the selected rows into BF16 and hand them
to the sparse-MQA kernel the BF16 cache already uses: the only difference a run sees
is the quantization, not the reader.

Reference sources, kept together because they must round the same way:
  * the pinned donor above, for the 528-byte row, the round-up UE8M0 scale
    (``amax / 448`` rounded up, ``0`` for an all-zero block) and the
    ``dsa_fp8_kv_cache_scale_floor`` that widens ``amax`` before it;
  * ``mistral5_dsa_kernels.quantize_fp8_pow2`` (in-tree) for the same bit trick on
    the index keys — this module does not call it because the KV cache takes the
    checkpoint's scale floor and stores scale 0 for a zero block, which the
    indexer's fixed 1e-10 amax floor does not.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.srt.layers.attention import mistral5_dsa_kernels as dsa_kernels
from sglang.srt.layers.attention.mistral5_dsa_kernels import SCORE_CHUNK_BYTES

# One FP32 power-of-two scale per this many K or V values (the donor's ``_GROUP``).
MISTRAL5_FP8_SCALE_GROUP = 128
# Scales per physical slot for the released shape: head_dim 256, one KV head, K and
# V -> [sk0, sk1, sv0, sv1]. ``kv_scales_per_slot`` is the general form.
MISTRAL5_FP8_KV_SCALES_PER_SLOT = 4
# One uint8 biased IEEE-754 exponent byte per scale.
MISTRAL5_FP8_KV_SCALE_BYTES = MISTRAL5_FP8_KV_SCALES_PER_SLOT
_FP8_E4M3_MAX = 448.0
# The smallest scale a block can carry once it is rounded up: 1.0 / 448 / 2**126,
# i.e. the reciprocal of E4M3's maximum times FP32's minimum normal exponent.
_MIN_SCALE_RECIPROCAL = 1e-38
_FP8_DTYPE = torch.float8_e4m3fn

__all__ = [
    "MISTRAL5_FP8_KV_SCALE_BYTES",
    "MISTRAL5_FP8_KV_SCALES_PER_SLOT",
    "MISTRAL5_FP8_SCALE_GROUP",
    "causal_window_slots",
    "dequantize_rows",
    "dequant_workspace_bytes",
    "kv_scales_per_slot",
    "physical_slot_mask",
    "quantize_kv",
    "sparse_mqa_attention_fp8",
]


# ------------------------------------------------------------------- the layout


def kv_scales_per_slot(
    *,
    head_num: int,
    head_dim: int,
    v_head_dim: Optional[int] = None,
    group: int = MISTRAL5_FP8_SCALE_GROUP,
) -> int:
    """Scales one physical slot needs: K blocks then V blocks, in that order.

    Raises on any geometry the scale buffer cannot hold, rather than storing a
    truncated set of exponents and dequantizing later rows against the wrong block.
    """
    v_head_dim = head_dim if v_head_dim is None else int(v_head_dim)
    head_num, head_dim, group = int(head_num), int(head_dim), int(group)
    if group <= 0 or head_dim % group or v_head_dim % group:
        raise ValueError(
            "the E4M3 Mistral 5 K/V cache quantizes in blocks of "
            f"{group} values; got head_dim={head_dim}, v_head_dim={v_head_dim}"
        )
    if v_head_dim != head_dim:
        raise ValueError(
            "the E4M3 Mistral 5 K/V cache stores K and V scale blocks in one row of "
            f"{MISTRAL5_FP8_KV_SCALES_PER_SLOT} exponent bytes sized for equal K/V; got "
            f"head_dim={head_dim}, v_head_dim={v_head_dim}"
        )
    blocks = head_num * (head_dim // group)
    if 2 * blocks != MISTRAL5_FP8_KV_SCALES_PER_SLOT:
        raise ValueError(
            "the E4M3 Mistral 5 K/V cache stores "
            f"{MISTRAL5_FP8_KV_SCALES_PER_SLOT} scales per slot, which prices "
            f"{head_num} KV heads of {head_dim} values as {2 * blocks}; run with "
            "head_num * head_dim / 128 == 2 or keep --kv-cache-dtype auto."
        )
    return MISTRAL5_FP8_KV_SCALES_PER_SLOT


def physical_slot_mask(
    slots: torch.Tensor, *, page_size: int, num_slots: int
) -> torch.Tensor:
    """Where a slot id names a row this cache actually wrote.

    ``PagedTokenToKVPoolAllocator.clear`` reserves page 0 and hands out pages 1..n,
    so the first ``page_size`` slots are the padding location — the residue of
    whatever a padded step last wrote there, not a token's K/V. The same rule the
    index cache applies in :func:`mistral5_dsa_kernels.scratch_addressing`, stated
    for flat slot rows instead of ``(page, offset)`` pairs, and with the pool's own
    ``page_size`` (64 or any multiple of it) rather than the index block.

    Anything outside ``[page_size, num_slots)`` — the selection's ``-1``, an id past
    the pool, a stale table column from a shorter sequence — is not a row either.
    """
    return (slots >= int(page_size)) & (slots < int(num_slots))


# ------------------------------------------------------------------ quantization


def _pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Round ``amax / 448`` up to the next power of two (0 stays 0).

    The donor's bit trick, and the tree's own ``quantize_fp8_pow2``: add the mantissa
    mask so any non-zero mantissa carries into the exponent field, then keep the
    exponent field alone. A zero block therefore comes back as scale 0.0, which is
    what the checkpoint's own writer stores for one.
    """
    raw = amax * (1.0 / _FP8_E4M3_MAX)
    bits = raw.to(torch.float32).view(torch.int32)
    return ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def _blocks(x: torch.Tensor, group: int) -> torch.Tensor:
    return x.reshape(x.shape[:-1] + (x.shape[-1] // group, group))


def _quantize_part(x: torch.Tensor, group: int, amax_floor: float):
    """E4M3 codes for ``[..., dim]`` plus the ``[..., dim // group]`` scales."""
    blocked = _blocks(x.float(), group)
    amax = blocked.abs().amax(dim=-1).clamp(min=amax_floor)
    scale = _pow2_scale(amax)
    # A scale of 0 is a zero block: quantize it with 0 rather than 1/0 == inf. The
    # clamp keeps the reciprocal finite for exactly those blocks.
    nonzero = scale > 0
    reciprocal = torch.where(
        nonzero, 1.0 / scale.clamp(min=_MIN_SCALE_RECIPROCAL), torch.zeros_like(scale)
    )
    codes = (
        (blocked * reciprocal.unsqueeze(-1))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(_FP8_DTYPE)
    )
    return codes.reshape(x.shape), scale


def quantize_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale_floor: float = 0.0,
    group: int = MISTRAL5_FP8_SCALE_GROUP,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize K and V to the donor's E4M3 + block-scale form.

    ``key``/``value`` are ``[tokens, head_num, head_dim]`` (the shape the model's K/V
    split gives, and a zero-row batch is fine — a padded step calls it with none);
    the returned payload has that shape and dtype ``torch.float8_e4m3fn``, and the
    scales are ``[tokens, 4]`` uint8 biased IEEE-754 exponent bytes in the donor's
    row order: K blocks (head-major) then V blocks.

    ``scale_floor`` is ``text_config.dsa_fp8_kv_cache_scale_floor`` widened by the
    E4M3 maximum, exactly as the donor's writer does it (``amax_floor = 448 *
    scale_floor``), so a checkpoint that pins a floor gets the exponents it trained
    with.
    """
    if key.shape != value.shape:
        raise ValueError(
            f"Mistral 5 stores K and V in one row; got {tuple(key.shape)} and "
            f"{tuple(value.shape)}"
        )
    if key.ndim != 3:
        raise ValueError(
            f"K/V must be [tokens, head_num, head_dim], got {tuple(key.shape)}"
        )
    if not 0.0 <= scale_floor < float("inf"):
        raise ValueError(f"scale_floor must be finite and >= 0, got {scale_floor!r}")
    kv_scales_per_slot(head_num=key.shape[1], head_dim=key.shape[2], group=group)
    amax_floor = _FP8_E4M3_MAX * float(scale_floor)
    k_fp8, k_scale = _quantize_part(key, group, amax_floor)
    v_fp8, v_scale = _quantize_part(value, group, amax_floor)
    # ``flatten`` rather than ``reshape(-1)`` on the trailing axes: a zero-row batch
    # has no size for ``-1`` to infer.
    scales = torch.cat([k_scale.flatten(1), v_scale.flatten(1)], dim=-1)
    # Keep the raw biased exponent field; zero and every power of two round-trip
    # exactly when the gathered bytes are widened and shifted back into FP32 bits.
    scales = (scales.view(torch.int32) >> 23).to(torch.uint8)
    return k_fp8, v_fp8, scales.contiguous()


# ------------------------------------------------------------------ dequantizing


def _dequantize_one_side(
    rows: torch.Tensor,
    safe_slots: torch.Tensor,
    scales: torch.Tensor,
    blocks: int,
    group: int,
    out_dtype: torch.dtype,
    invalid: torch.Tensor,
) -> torch.Tensor:
    """Gather and dequantize K or V for ``safe_slots``, one row per slot.

    The block exponents multiply by broadcast over their own 128 values — no
    expanded scale tensor, and the E4M3 gather is dropped before the next side
    allocates, because a power of two times a power of two is where all the exactness
    lives and it costs nothing to keep the working set at one row per side.
    """
    gathered = rows.index_select(0, safe_slots)
    out = gathered.view(-1, blocks, group).to(out_dtype)
    out.mul_(scales.unsqueeze(-1))
    out.masked_fill_(invalid, 0)
    return out.view(-1, rows.shape[-1])


def dequantize_rows(
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    scale_rows: torch.Tensor,
    slots: torch.Tensor,
    *,
    page_size: int,
    group: int = MISTRAL5_FP8_SCALE_GROUP,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather ``slots`` from a slot-row E4M3 cache and dequantize to ``out_dtype``.

    ``k_rows``/``v_rows`` are ``[num_slots, head_num * head_dim]`` E4M3 (the pool's
    own buffers viewed as rows) and ``scale_rows`` is ``[num_slots, 4]`` uint8
    biased IEEE-754 exponent bytes.
    ``slots`` is any int shape; the keys and values come back as
    ``(*slots.shape, dim)`` and ``valid`` as ``(*slots.shape)``.

    ``valid`` is :func:`physical_slot_mask` and the caller has to use it: a gathered
    row for a slot that is not a token is zeroed here so no stale NaN can ride into a
    dot product, but a zero row is still a row the softmax would attend at score 0.
    Only dropping the column — by keeping the ``-1`` through the workspace remap —
    makes an out-of-range, reserved or poisoned slot do nothing.
    """
    if slots.dtype is torch.bool or slots.ndim == 0:
        raise ValueError(f"slot ids must be a non-scalar int tensor, got {slots.dtype}")
    if scale_rows.shape[-1] != MISTRAL5_FP8_KV_SCALES_PER_SLOT:
        raise ValueError(
            f"expected {MISTRAL5_FP8_KV_SCALES_PER_SLOT} scales per slot, got "
            f"{tuple(scale_rows.shape)}"
        )
    if scale_rows.dtype is not torch.uint8:
        raise TypeError(f"expected uint8 exponent rows, got {scale_rows.dtype}")
    num_slots = min(k_rows.shape[0], v_rows.shape[0], scale_rows.shape[0])
    valid = physical_slot_mask(slots, page_size=page_size, num_slots=num_slots)
    safe = torch.where(valid, slots, torch.zeros_like(slots)).reshape(-1).long()
    invalid = (~valid).reshape(-1, 1, 1)
    # Unpack only the gathered rows. Widening before the shift reconstructs the
    # exact FP32 bit pattern (including zero) without a numerical scale conversion.
    scales = scale_rows.index_select(0, safe).to(torch.int32)
    # In-place keeps the widened row as the only int32 workspace.
    scales <<= 23
    scales = scales.view(torch.float32).to(out_dtype)
    blocks = scale_rows.shape[-1] // 2
    tail = (k_rows.shape[-1],)
    k = _dequantize_one_side(
        k_rows, safe, scales[:, :blocks], blocks, group, out_dtype, invalid
    )
    v = _dequantize_one_side(
        v_rows, safe, scales[:, blocks:], blocks, group, out_dtype, invalid
    )
    return k.view(tuple(slots.shape) + tail), v.view(tuple(slots.shape) + tail), valid


def causal_window_slots(
    window: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    page_size: int,
    num_slots: int,
) -> torch.Tensor:
    """The dense prefix as a slot list: every causal key, everything else ``-1``.

    ``window`` is a request's ``[keys]`` (or ``[rows, keys]``) slice of the
    request-to-token table; row ``r`` may read the leading ``context_lens[r]`` of it.
    Columns past that hold stale slot ids rather than sentinels — the table is reused
    storage, and the attention stage rounds its final read up to a whole tile — so
    they are masked here, alongside anything :func:`physical_slot_mask` rejects. This
    is what makes the at-or-below-top-k prefix *scale-aware* instead of
    dense-on-unquantized-bytes.
    """
    keys = window.shape[-1]
    cols = torch.arange(keys, device=window.device, dtype=torch.int64)
    limit = context_lens.to(torch.long).reshape(-1, 1)
    if limit.shape[0] == 1 and window.shape[0] != 1:
        limit = limit.expand(window.shape[0], 1)
    causal = cols[None, :] < limit
    if window.ndim == 1:
        causal = causal[0]
    real = physical_slot_mask(window, page_size=page_size, num_slots=num_slots)
    return torch.where(causal & real, window, window.new_tensor(-1)).to(torch.int32)


def dequant_workspace_bytes(
    rows: int, key_width: int, head_dim: int, head_num: int = 1
) -> int:
    """What one chunk of :func:`dequantize_rows` allocates, in bytes.

    Per selected value, K and V each: its E4M3 row (1 byte) and its BF16 workspace
    row (2 bytes) — 6 bytes for the pair. Per selected slot: the gathered uint8 row
    (4 bytes) is widened to int32 (16 bytes) and shifted in place, then cast to
    BF16 (8 bytes); the widened/cast peak is 24 bytes, as for the former FP32
    gather/cast. The two broadcast masks (1 + 1), the slot remap (4) and the int32
    indices it becomes (4) bring the bound to 34 bytes. The block exponents multiply
    by broadcast, so they do not scale with ``head_dim`` here.

    It counts this function's per-slot and per-value allocations and nothing else:
    the kernel's own score and accumulator tiles are priced by
    ``attention_row_chunk``, the [1, key_width] column counter is a per-chunk
    constant, and PyTorch's caching allocator keeps freed blocks reserved — so this
    is a bound on what is live at once, not on what the process has mapped.
    """
    values = int(rows) * int(key_width) * int(head_num) * int(head_dim)
    slots = int(rows) * int(key_width)
    return 2 * values * (1 + 2) + slots * (16 + 8 + 1 + 1 + 4 + 4)


# --------------------------------------------------------------------- attention


def sparse_mqa_attention_fp8(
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
    """Sparse MQA straight off the E4M3 K/V cache (no BF16 shadow cache).

    ``slots`` is the ``[rows, keys]`` selection (or the causal window of a dense
    prefix, from :func:`causal_window_slots`); ``kv_lens`` counts its leading valid
    entries per row; ``page_size`` is the KV pool's, so the reserved padding page is
    rejected rather than attended. Selected rows are dequantized into a chunk-sized
    BF16 workspace and handed to the tree's own sparse-MQA helper, so the E4M3 cache
    never expands to the whole context and the kernel that runs is the one the BF16
    control path runs.

    A slot that turns out not to name a row keeps its ``-1`` through the remap, so it
    is masked by the attention stage instead of attended as a zero row: the kernel
    reads whole tiles and rounds its bound up past the valid count, and an attended
    zero V dilutes exactly the rows whose sequence is shorter than the tile. The same
    is true of a column at or past the row's own ``kv_lens`` — inside the rounded
    tail the kernel believes the index, so those columns are dropped here too.

    Chunking is what keeps the workspace bounded: see :func:`dequant_workspace_bytes`
    for the shape, ``SCORE_CHUNK_BYTES`` for the budget, and the chunk is dropped
    before the next one is allocated.
    """
    if q.ndim != 3:
        raise ValueError(f"q must be [rows, heads, head_dim], got {tuple(q.shape)}")
    rows, heads, head_dim = q.shape
    if slots.ndim != 2:
        raise ValueError(f"slots must be [rows, keys], got {tuple(slots.shape)}")
    if slots.shape[0] != rows:
        raise ValueError(f"slots has {slots.shape[0]} rows for {rows} queries")
    if head_dim % MISTRAL5_FP8_SCALE_GROUP:
        raise ValueError(
            f"head_dim {head_dim} is not a whole number of "
            f"{MISTRAL5_FP8_SCALE_GROUP}-value scale blocks"
        )
    if k_cache.shape[1] != 1 or v_cache.shape[1] != 1:
        raise NotImplementedError(
            "the E4M3 Mistral 5 attention path is MQA (one KV head per rank), like "
            f"the sparse-MQA helper it reuses; got {k_cache.shape[1]} KV heads"
        )
    out = q.new_empty((rows, heads, head_dim))
    if rows == 0:
        return out
    k_rows = k_cache.reshape(k_cache.shape[0], -1)
    v_rows = v_cache.reshape(v_cache.shape[0], -1)
    key_width = slots.shape[1]
    # The existing per-row price covers one fp32 K/V gather; this path also gathers
    # the E4M3 rows and the per-slot scales, so the same budget is halved.
    chunk = dsa_kernels.attention_row_chunk(
        rows, key_width, heads, head_dim, budget=SCORE_CHUNK_BYTES // 2
    )
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        selected = slots[start:end]
        k_ws, v_ws, valid = dequantize_rows(
            k_rows, v_rows, kv_scales, selected, page_size=page_size
        )
        # A workspace row is one selected key, so its id is its own position — and
        # position 0 of the workspace is a perfectly good key, which is why the
        # entries to drop are sent to -1 rather than left to point at it.
        positions = torch.arange(
            (end - start) * key_width, dtype=torch.int32, device=selected.device
        ).view(end - start, key_width)
        # What gets dropped is physical validity AND the row's own live count. The
        # kernel reads whole tiles and rounds its bound up past ``kv_lens``, and
        # inside that rounded tail it trusts the index rather than re-checking the
        # length — the selection's own -1 padding is what normally carries those
        # columns, and a caller that hands over real slot ids there (a stale table
        # column, say) must not have them attended. All of it is device tensor math,
        # because this runs inside a captured graph.
        live = (
            kv_lens[start:end]
            .to(device=selected.device, dtype=torch.long)
            .clamp(min=0)
            .view(-1, 1)
        )
        columns = torch.arange(key_width, device=selected.device).view(1, key_width)
        indices = torch.where(
            valid & (columns < live),
            positions,
            torch.full_like(positions, -1),
        )
        out[start:end] = dsa_kernels.sparse_mqa_attention(
            q[start:end],
            k_ws.reshape(-1, 1, head_dim),
            v_ws.reshape(-1, 1, head_dim),
            indices,
            sm_scale,
            kv_lens=kv_lens[start:end],
            kernel=kernel,
        )
        # Drop this chunk's workspace before the next one allocates, or the peak is
        # two chunks rather than one.
        del k_ws, v_ws, valid, positions, selected, live, columns, indices
    return out
