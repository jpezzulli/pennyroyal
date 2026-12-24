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
"""Mistral 5 DSA index-cache and sparse-selection math.

Everything here is plain PyTorch so the boundary behaviour the model depends on
is unit-testable on CPU (no triton, no flashinfer, no CUDA device). The CUDA
backends call the same functions; only the attention stage swaps in a Triton
kernel once the selection has been made.

Reference sources (kept together because the two must round the same way):
  * sgl-project/sglang PR 59465 (JustinTong0323/sglang@3ea0f99),
    ``python/sglang/srt/layers/attention/mistral5_dsa_backend.py`` and
    ``python/sglang/srt/layers/mistral5_kernels.py`` — Apache-2.0.
  * the vLLM Mistral 5 reference, ``vllm/models/mistral/mistral_large5/nvidia/
    indexer.py`` (shisa-ai/Mistral5-NemoChonk-Preview) for the UE8M0 power-of-two
    FP8 quantization the checkpoint was produced with.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

# The paged index cache is read in 64-token blocks (the width the paged
# MQA-logits kernels consume), independent of the KV pool's page size.
# The layout constants live with the pool that allocates the buffer (see
# ``mem_cache/mistral5_dsa_kv_pool``); the kernels import them rather than restating
# them, because the buffer's owner is the authority on its shape.
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (  # noqa: E402
    MISTRAL5_DSA_INDEX_PAGE,
    MISTRAL5_DSA_INDEX_SCALE_BYTES,
)

_FP8_E4M3_MAX = 448.0
# Reference amax floor of the indexer (vLLM DEFAULT_DSA_FP8_INDEXER_*_AMAX_FLOOR).
_FP8_AMAX_FLOOR = 1e-10
# Upper bound on the activations one scoring chunk materializes (dequantized
# keys + the FP32 score matrix).
SCORE_CHUNK_BYTES = 1 << 29


def index_k_page_bytes(
    *, index_head_dim: int, page: int = MISTRAL5_DSA_INDEX_PAGE
) -> int:
    """Bytes in one packed ``[page keys | page scales]`` index-cache page."""
    return page * (int(index_head_dim) + MISTRAL5_DSA_INDEX_SCALE_BYTES)


def index_k_bytes_per_token(*, index_head_dim: int, num_layers: int) -> int:
    """Index-cache bytes per token across ``num_layers`` DSA layers.

    Single definition of the price the KV pool charges and the memory profiler
    has to add to ``cell_size``, so the two can never disagree and reserve KV
    tokens the index cache then takes away.
    """
    return (int(index_head_dim) + MISTRAL5_DSA_INDEX_SCALE_BYTES) * int(num_layers)


# --------------------------------------------------------------------- quantize


def quantize_fp8_pow2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-``x.shape[-1]`` E4M3FN quantization with a round-up UE8M0 scale.

    Matches the official Mistral 5 ``indexer.py`` / ``sparse_mqa_fp8_cache.py``
    rounding (and upstream's ``_ue8m0_pow2_scale`` triton helper): the scale is
    ``amax / 448`` rounded *up* to the next power of two, so no value in the
    block can overflow E4M3, and the scale is an exact exponent, which keeps the
    dequant multiply lossless inside the kernel.
    """
    x_f = x.float()
    amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=_FP8_AMAX_FLOOR)
    raw_scale = amax / _FP8_E4M3_MAX
    bits = raw_scale.view(torch.int32)
    scale = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    x_fp8 = (x_f / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale


def weights_scale(*, n_heads: int, head_dim: int) -> float:
    """The fixed indexer weight scale: ``1 / sqrt(n_heads * head_dim)``."""
    return (n_heads**-0.5) * (head_dim**-0.5)


# -------------------------------------------------------------- index K cache


def index_key_views(
    packed: torch.Tensor,
    *,
    index_head_dim: int,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strided ``(keys, scales)`` views of a packed index-cache buffer.

    ``packed`` is ``[num_pages, page * (index_head_dim + 4)]`` uint8. Both views
    address the caller's storage — no copy — and are what every store/scatter in
    this module goes through, so the paged layout has exactly one definition.
    """
    if packed.ndim != 2 or packed.dtype is not torch.uint8:
        raise ValueError(
            "packed index-K buffer must be 2D uint8, got "
            f"{packed.dtype}{tuple(packed.shape)}"
        )
    page_bytes = index_k_page_bytes(index_head_dim=index_head_dim, page=page)
    if packed.shape[1] != page_bytes:
        raise ValueError(
            f"packed index-K row must be {page_bytes} bytes, got {packed.shape[1]}"
        )
    num_pages = packed.shape[0]
    keys = packed.as_strided(
        (num_pages, page, index_head_dim), (page_bytes, index_head_dim, 1)
    )
    scales = (
        packed.as_strided(
            (num_pages, page, MISTRAL5_DSA_INDEX_SCALE_BYTES),
            (page_bytes, MISTRAL5_DSA_INDEX_SCALE_BYTES, 1),
            # ``as_strided`` with no explicit offset inherits ``packed``'s own, which
            # is what makes a per-layer slice of a multi-layer buffer work at all.
            # The scale region starts ``page * index_head_dim`` bytes *into that
            # slice*, so the offset is the tensor's plus the region's: passing the
            # bare region offset reads every layer's scales out of layer 0.
            storage_offset=packed.storage_offset() + page * index_head_dim,
        )
        .view(torch.float32)
        .squeeze(-1)
    )
    return keys, scales


def store_index_k(
    packed: torch.Tensor,
    loc: torch.Tensor,
    index_k_fp8: torch.Tensor,
    index_k_scale: torch.Tensor,
    *,
    index_head_dim: int,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> None:
    """Scatter quantized keys + UE8M0 scales for the token slots in ``loc``.

    Slot addressing is the KV pool's own slot space: a token's index key lives at
    ``loc // page, loc % page`` inside the page, so an index key and its K/V row
    are the same token by construction.
    """
    keys, key_scales = index_key_views(packed, index_head_dim=index_head_dim, page=page)
    loc_long = loc.reshape(-1).to(torch.long)
    valid = (loc_long >= 0) & (loc_long < keys.shape[0] * page)
    keys_in = index_k_fp8.view(torch.uint8)
    if keys_in.ndim != 2 or keys_in.shape[1] != index_head_dim:
        raise ValueError(
            f"index keys must be [rows, {index_head_dim}] uint8/fp8, got "
            f"{tuple(index_k_fp8.shape)}"
        )
    scales_in = index_k_scale.to(torch.float32).reshape(-1)
    if not scales_in.shape[0] == keys_in.shape[0] == loc_long.shape[0]:
        raise ValueError(
            "index keys, scales and locations must agree on the row count, got "
            f"{keys_in.shape[0]} / {scales_in.shape[0]} / {loc_long.shape[0]}"
        )
    page_ids, offsets, _ = scratch_addressing(
        loc_long, keys.shape[0], page=page, device=packed.device
    )
    # An off-range or -1 location lands on the allocator's reserved page rather than
    # on a live row, and is written with the caller's own payload there.
    keys[page_ids, offsets] = keys_in
    key_scales[page_ids, offsets] = scales_in


def move_index_k(
    packed: torch.Tensor,
    tgt_loc: torch.Tensor,
    src_loc: torch.Tensor,
    *,
    index_head_dim: int,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> None:
    """Copy index keys between slots (prefix-cache page hand-off)."""
    keys, scales = index_key_views(packed, index_head_dim=index_head_dim, page=page)
    tgt_page, tgt_offset, _ = scratch_addressing(
        tgt_loc, keys.shape[0], page=page, device=packed.device
    )
    src_page, src_offset, src_valid = scratch_addressing(
        src_loc, keys.shape[0], page=page, device=packed.device
    )
    # A moved-away or padding source has no key to hand over: the destination gets a
    # zero key and scale rather than the residue of whatever row clamped to.
    moved_keys = keys[src_page, src_offset]
    moved_scales = scales[src_page, src_offset]
    keys[tgt_page, tgt_offset] = torch.where(
        src_valid.unsqueeze(-1), moved_keys, moved_keys.new_zeros(1)
    )
    scales[tgt_page, tgt_offset] = torch.where(
        src_valid, moved_scales, moved_scales.new_zeros(())
    )


def page_ids_and_offsets(
    loc: torch.Tensor, *, page: int = MISTRAL5_DSA_INDEX_PAGE
) -> tuple[torch.Tensor, torch.Tensor]:
    """The paged layout's own addressing: page id and row inside the page."""
    loc_long = loc.reshape(-1).to(torch.long)
    return torch.div(loc_long, page, rounding_mode="floor"), loc_long % page


def scratch_addressing(
    loc: torch.Tensor,
    num_pages: int,
    *,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Paged addressing that cannot touch a live row, even for an invalid location.

    ``PagedTokenToKVPoolAllocator.clear`` reserves page 0 ("the padded slot 0 is used
    for writing dummy outputs from padded tokens") and hands out pages 1..n: slots
    ``0..page-1`` are therefore never a token's index key, and the bytes there are the
    residue of whatever a padded step last wrote. So ``valid`` is ``page <= loc <
    num_pages * page`` -- a location inside the reserved page reads as an empty key and,
    as a move source, hands over zeros.

    An invalid location is steered to a row of *that* page -- one row per location,
    ``row % page``, so a batch of padding locations does not collide with itself --
    rather than to ``page_ids = -1`` (a row of the last page, which holds the highest
    allocated slots) or to one shared row. There are ``page`` scratch rows; more padding
    than that reuses them, which is fine because their contents are discarded.

    ``device`` is where the caller's cache buffer lives: the mask and the clamped
    addressing are built there, so a host slot list can address a device (or meta) pool
    without ``torch.where`` mixing a CPU condition with device data. It is a no-op when
    the caller already passed device-side locations.

    Returns ``(page_ids, offsets, valid)`` for flat ``loc``.
    """
    loc_long = loc.reshape(-1).to(torch.long)
    where = loc_long.device if device is None else torch.device(device)
    loc_long = loc_long.to(where)
    in_range = (loc_long >= page) & (loc_long < num_pages * page)
    page_ids, offsets = page_ids_and_offsets(loc_long, page=page)
    rows = torch.arange(loc_long.shape[0], device=where, dtype=torch.long) % page
    page_ids = torch.where(
        in_range, page_ids.clamp(max=num_pages - 1), page_ids.new_zeros(())
    )
    offsets = torch.where(in_range, offsets, rows)
    return page_ids, offsets, in_range


def gather_index_k(
    packed: torch.Tensor,
    slots: torch.Tensor,
    *,
    index_head_dim: int,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``(keys, scales)`` for ``slots`` and dequantize keys to FP32.

    ``slots`` is an int tensor of KV slot ids of *any* shape -- a ``[width]`` window for
    one request, a ``[rows, width]`` window for a batch -- and the result keeps that
    shape: ``(*slots.shape, index_head_dim)`` keys and ``(*slots.shape)`` scales.
    Locations that are not a token's key -- the ``-1`` mask, page padding, anything
    inside the allocator's reserved page 0, anything past the pool -- come back as a
    zero key with a zero scale, which scores 0 and is masked by the causal length
    anyway; see :func:`scratch_addressing` for where those reads land.
    """
    keys, scales = index_key_views(packed, index_head_dim=index_head_dim, page=page)
    page_ids, offsets, valid = scratch_addressing(
        slots, keys.shape[0], page=page, device=packed.device
    )
    # Flat addressing first, the caller's shape at the end: a [rows, width] slot
    # window must come back as [rows, width, dim] keys, or every row would be read as
    # a longer list of the same keys and a batch would score other requests' windows.
    flat_keys = keys[page_ids, offsets]
    flat_scales = scales[page_ids, offsets]
    # Page 0 is reserved, not zeroed: mask so a padding column is a genuinely empty
    # key (score 0, scale 0) rather than the residue of a padded-token write.
    flat_keys = torch.where(
        valid.unsqueeze(-1).expand_as(flat_keys), flat_keys, flat_keys.new_zeros(())
    )
    flat_scales = torch.where(valid, flat_scales, flat_scales.new_zeros(()))
    # The tuple form (not *args) so a 0-dimensional slot tensor is still a shape.
    gathered_keys = flat_keys.view(slots.shape + (index_head_dim,))
    gathered_scales = flat_scales.view(slots.shape)
    return (
        gathered_keys.view(torch.float8_e4m3fn).float(),
        gathered_scales,
    )


# --------------------------------------------------------------------- scoring


def index_key_scores(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
) -> torch.Tensor:
    """Weighted-ReLU FP8 index scores from requantized logits (the D-SRKV form).

    Upstream gets these from ``deep_gemm.fp8_paged_mqa_logits``; the identity is
    small enough to keep in torch so SM120 has a tested fallback and the CPU oracle
    is bit-identical.

    ``k_fp8`` is either ``[rows, keys, dim]`` (a key set per row) or ``[keys, dim]``
    with ``k_scale`` ``[keys]`` -- the shared form. A prefill chunk wants the shared
    form: every row of a request scores against the same window, and gathering the
    window once per row would duplicate it across the whole chunk.

    Returns ``[rows, keys]`` FP32, the values ``deep_gemm.fp8_mqa_logits`` produces
    for the same inputs -- the reference is the base tree's
    ``test/registered/kernels/ops/attention/test_deepgemm_paged_mqa_logits.py``.
    """
    if q_fp8.ndim != 3 or weights.ndim != 2:
        raise ValueError(
            f"expected q [rows,heads,dim] and weights [rows,heads], got "
            f"{tuple(q_fp8.shape)} / {tuple(weights.shape)}"
        )
    rows, heads, head_dim = q_fp8.shape
    if weights.shape != (rows, heads):
        raise ValueError(
            f"expected weights {tuple((rows, heads))}, got {tuple(weights.shape)}"
        )
    shared = k_fp8.ndim == 2
    if (
        k_fp8.ndim not in (2, 3)
        or k_fp8.shape[-1] != head_dim
        or (not shared and k_fp8.shape[0] != rows)
    ):
        raise ValueError(
            f"expected index keys [keys, {head_dim}] or [rows, keys, {head_dim}] "
            f"with rows={rows}, got {tuple(k_fp8.shape)}"
        )
    want = (k_fp8.shape[-2],) if shared else (rows, k_fp8.shape[-2])
    if tuple(k_scale.shape) != want:
        raise ValueError(
            f"expected one UE8M0 scale per {tuple(want)}, got {tuple(k_scale.shape)}"
        )
    # ``deep_gemm.fp8_mqa_logits`` / ``fp8_paged_mqa_logits``, in FP32: per (head,
    # key) the ReLU of the FP8 dot, weighted by that head's weight -- which already
    # carries the query's UE8M0 scale, so the query is NOT re-quantized and its
    # coordinates are NOT ReLU'd: an FP8 query coordinate is signed and a negative
    # one still contributes through a negative key coordinate -- summed over heads,
    # then multiplied by the key's own UE8M0 scale.
    q_f = q_fp8.to(torch.float32)
    k_f = k_fp8.to(torch.float32)
    w_f = weights.to(torch.float32).view(rows, heads, 1)
    if shared:
        dots = torch.einsum("rhd,kd->rhk", q_f, k_f)
    else:
        dots = torch.einsum("rhd,rkd->rhk", q_f, k_f)
    scores = (F.relu(dots) * w_f).sum(1)
    return scores * k_scale.to(torch.float32)


def causal_topk(
    scores: torch.Tensor, context_lens: torch.Tensor, topk: int
) -> torch.Tensor:
    """Top-``topk`` causal *positions* per row, int32, -1 padded.

    Position ``c`` is a candidate for row ``r`` only when ``c < context_lens[r]``:
    that is the whole causal/valid-key bound, so a future key with the largest
    score in the row still cannot be selected, and a row whose context is shorter
    than ``topk`` keeps exactly ``context_lens[r]`` keys and pads the rest with -1.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be [rows, width], got {tuple(scores.shape)}")
    rows, width = scores.shape
    if context_lens.shape[0] != rows:
        raise ValueError(
            f"context_lens must have {rows} entries, got {tuple(context_lens.shape)}"
        )
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    cols = torch.arange(width, device=scores.device, dtype=torch.int64)
    limit = context_lens.to(torch.long).reshape(-1, 1)
    if limit.numel() == 1 and rows != 1:
        limit = limit.expand(rows, 1)
    masked = scores.masked_fill(cols[None, :] >= limit.clamp(min=0), -float("inf"))
    k = min(topk, width)
    values, positions = masked.topk(k, dim=-1)
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=scores.device)
    # Anything still -inf past the causal bound (or a tie broken onto it) is
    # dropped here rather than trusted from the sort order.
    selected = values > -float("inf")
    out[:, :k] = torch.where(selected, positions, torch.full_like(positions, -1)).to(
        torch.int32
    )
    return out


def causal_topk_from_causal_scores(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Top-``topk`` causal positions of a score row whose causal bound is IN the scores.

    The selection tail of :func:`causal_topk` with the mask folded into the data:
    every column at or past the row's causal bound is already ``-inf``, so the
    full-width ``masked_fill`` copy would return an array equal to ``scores``
    column for column and the same ``torch.topk`` -- same width, same FP32
    values, same physical tie resolution -- runs on the scores themselves. The
    ``-inf`` filter, the ``-1`` padding and the returned shape are the same;
    nothing here trusts the sort order across the bound.

    The caller owns the bound: see
    ``Mistral5DsaAttnBackend._select_slots_paged``, which on the measured
    Nano native W4 launch resets the persistent
    score scratch to ``-inf`` once per replay before the first layer
    scores into it (every layer writes every live position of every row, past
    the live length the scratch holds the reset's ``-inf``). Scores must be a
    contiguous ``[rows, width]`` FP32 array -- what a masked copy would have
    materialized -- or the selector may resolve a boundary tie differently than
    it does on the mask's dense copy.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be [rows, width], got {tuple(scores.shape)}")
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    rows, width = scores.shape
    k = min(topk, width)
    values, positions = scores.topk(k, dim=-1)
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=scores.device)
    selected = values > -float("inf")
    out[:, :k] = torch.where(selected, positions, torch.full_like(positions, -1)).to(
        torch.int32
    )
    return out


def slots_from_positions(
    page_table: torch.Tensor,
    positions: torch.Tensor,
    *,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> torch.Tensor:
    """Map per-row logical positions to physical KV slots through the page table.

    ``page_table[r, p]`` is the physical index-cache *page* holding row ``r``'s
    position ``p * page``; a -1 position (causally invalid) stays -1 so the
    attention stage masks it instead of reading slot 0.
    """
    invalid = positions < 0
    safe = positions.clamp(min=0).to(torch.long)
    page_ids = torch.div(safe, page, rounding_mode="floor")
    offsets = safe % page
    rows = page_table.gather(1, page_ids.clamp(max=page_table.shape[1] - 1)).to(
        torch.long
    )
    slots = rows * page + offsets
    return torch.where(invalid, torch.full_like(slots, -1), slots).to(torch.int32)


def page_table_from_slots(
    slots: torch.Tensor, *, page: int = MISTRAL5_DSA_INDEX_PAGE
) -> torch.Tensor:
    """Inverse of :func:`slots_from_positions` for a flat slot window.

    A paged and a flat addressing of the same cache agree exactly when every
    ``page``-sized run of slots is contiguous, which is what the KV allocator's
    page granularity guarantees.
    """
    return (slots[..., ::page] // page).to(torch.int32)


# ------------------------------------------------------- dense/sparse boundary


def extend_is_sparse(max_context_len: int, index_topk: int) -> bool:
    """Whether an extend batch must run indexer scoring + top-k selection.

    At or below ``index_topk`` every causal key survives top-k, so the dense
    attention is *exact*, not an approximation — that is the only case allowed to
    skip selection. One token over the threshold and selection is mandatory:
    silently staying dense would attend to a key set the model never trained on.
    """
    if index_topk <= 0:
        raise ValueError(f"index_topk must be positive, got {index_topk}")
    return int(max_context_len) > int(index_topk)


def score_width(context_upper_bound: int, page: int = MISTRAL5_DSA_INDEX_PAGE) -> int:
    """Page-rounded scoring width for a batch whose longest row is known."""
    return -(-max(int(context_upper_bound), page) // page) * page


def score_row_chunk(
    rows: int,
    key_width: int,
    n_heads: int,
    topk: int,
    *,
    budget: int = SCORE_CHUNK_BYTES,
) -> int:
    """Rows per scoring chunk, bounded by the scores and the top-k they emit.

    ``key_width`` is how many tokens a request's causal set is scored against (its
    whole window -- causality is applied after the score, so that the selection does
    not depend on where the chunk boundaries land) and ``topk`` the indices, positions
    and valid counts each row produces. The gathered key tile is shared by the rows of
    a request rather than gathered per row, so it does not enter here.
    """
    per_row = 4 * key_width * (n_heads + 1) + 9 * topk
    return max(1, min(rows, budget // max(1, per_row)))


def attention_row_chunk(
    rows: int,
    topk: int,
    n_heads: int,
    head_dim: int,
    *,
    budget: int = SCORE_CHUNK_BYTES,
) -> int:
    """Rows per attention chunk: K/V gather + scores + accumulator per row."""
    per_row = 2 * topk * head_dim * 4 + n_heads * topk * 4 + n_heads * head_dim * 4
    return max(1, min(rows, budget // max(1, per_row)))


# ----------------------------------------------------------- sparse attention


def sparse_mqa_attention_torch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    sm_scale: float,
    kv_lens: torch.Tensor,
) -> torch.Tensor:
    """Reference causal sparse MQA over gathered slots (CPU/GPU, no kernels).

    The Triton twin in ``_chunk_prefill`` (``layers/attention/qsa/sparse_attn.py``,
    adapted from sgl-project/sglang#56491) computes the same thing with an online
    softmax; this is the oracle the kernel is checked against and the path CPU
    tests run.

    Args:
        q: ``[rows, heads, head_dim]``.
        k_cache, v_cache: pool buffers ``[num_slots, 1, head_dim]``.
        slots: ``[rows, topk]`` physical slot ids, -1 masked.
        kv_lens: ``[rows]`` count of leading valid entries of ``slots`` per row.
    """
    if q.ndim != 3:
        raise ValueError(f"q must be [rows, heads, head_dim], got {tuple(q.shape)}")
    rows, heads, head_dim = q.shape
    topk = slots.shape[-1]
    device = q.device
    if rows == 0:
        return q.new_empty((0, heads, head_dim))
    k_flat = k_cache.reshape(k_cache.shape[0], head_dim)
    v_flat = v_cache.reshape(v_cache.shape[0], head_dim)
    out = q.new_empty((rows, heads, head_dim))
    # Chunked so the gathered K/V (the whole point of selecting top-k first) does
    # not re-materialize the full context for every row of a long prefill.
    for start in range(0, rows, attention_row_chunk(rows, topk, heads, head_dim)):
        end = min(start + attention_row_chunk(rows, topk, heads, head_dim), rows)
        chunk_slots = slots[start:end]
        limit = kv_lens[start:end].to(torch.long).reshape(-1, 1)
        cols = torch.arange(topk, device=device, dtype=torch.long).unsqueeze(0)
        valid = (chunk_slots.to(torch.long) >= 0) & (cols < limit)
        safe = torch.where(
            valid, chunk_slots.to(torch.long), torch.zeros_like(chunk_slots)
        ).to(torch.long)
        keys = k_flat.index_select(0, safe.reshape(-1)).view(
            end - start, topk, head_dim
        )
        values = v_flat.index_select(0, safe.reshape(-1)).view(
            end - start, topk, head_dim
        )
        scores = (
            torch.einsum("rhd,rkd->rhk", q[start:end].float(), keys.float()) * sm_scale
        )
        scores = scores.masked_fill(~valid[:, None, :], -float("inf"))
        probabilities = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        out[start:end] = torch.einsum("rhk,rkd->rhd", probabilities, values.float()).to(
            q.dtype
        )
    return out


def sparse_mqa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    sm_scale: float,
    *,
    kv_lens: torch.Tensor,
    kernel: Optional[object] = None,
) -> torch.Tensor:
    """Sparse MQA over selected slots: the tree's Triton kernel on CUDA, the torch
    oracle elsewhere.

    ``kv_lens`` is the count of leading valid entries of each slot row. Every row is
    passed to the kernel as its own single-row group (see
    :func:`triton_sparse_mqa_args`), so the kernel's causal rule --
    ``visible = query_relative + kv_len - group_rows + 1``, here ``0 + kv_len - 1 +
    1`` -- reads exactly those entries and no others. Grouping a request's rows into
    one program is an optimization, not a semantic, and would need that request's
    sequence length alongside rather than the per-row counts.

    ``kernel`` exists for tests and for a caller that has already resolved the entry
    point; production leaves it None and this function imports ``_chunk_prefill``.
    """
    if not q.is_cuda and kernel is None:
        return sparse_mqa_attention_torch(
            q, k_cache, v_cache, slots, sm_scale=sm_scale, kv_lens=kv_lens
        )
    if kernel is None:
        from sglang.srt.layers.attention.qsa.sparse_attn import _chunk_prefill

        kernel = _chunk_prefill
    cu_q, group_lens, max_q = triton_sparse_mqa_args(slots, kv_lens, q.device)
    return kernel(
        q,
        k_cache.contiguous(),
        v_cache.contiguous(),
        slots.to(torch.int32).contiguous(),
        cu_q,
        None,
        group_lens,
        float(sm_scale),
        max_q,
    ).to(q.dtype)


def triton_sparse_mqa_args(
    slots: torch.Tensor, kv_lens: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(cu_q, kv_lens, max_q)`` for ``_chunk_prefill``: every row its own group.

    Kept separate from the call so the contract the kernel needs is testable without
    a GPU: single-row groups mean its causal rule reduces to exactly the per-row
    valid counts the selection emitted.
    """
    cu_q = torch.arange(slots.shape[0] + 1, dtype=torch.int32, device=device)
    return cu_q, kv_lens.to(device=device, dtype=torch.int32), 1
