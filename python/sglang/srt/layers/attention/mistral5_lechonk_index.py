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
"""LeChonk paged FP8 index scoring for a *captured* decode step (SM120).

A captured decode plan cannot price the step from the batch's sequence lengths:
the graph is captured against the runner's dummy ``seq_len_fill_value`` batch and
replay updates the lengths, the request rows and the cache slots *in place*, so
what the recorded scoring may reach has to be the whole configured request table
(:meth:`Mistral5DsaAttnBackend._init_dsa_metadata`). Scoring that table the plain
way costs the table, not the step: ``gather_index_k`` dequantizes every key of
every row into ``index_head_dim`` FP32 words per token and ``index_key_scores``
then reads them back -- per DSA layer, for a request that may hold one live
token. Nano configures 1,048,576 tokens of context and eight DSA layers, so a
64-token decode step priced ~1M keys per row per layer.

This module scores the same cache the way the paged indexers do it. Work is
indexed by (request row, index-page block); each program reads its row's *live*
length out of the runner's own ``seq_lens`` buffer and turns its block into the
smallest loop that length allows, so the loads -- and the dequantization -- of a
row it has nothing to score are never issued. Keys are read as the FP8 bytes the
cache stores (one 128-byte row and one UE8M0 scale per token) and are converted
to FP32 in registers: nothing per-token leaves the cache. The guard is the first
thing the program does, before any key or slot is read.

A score is the same expression ``mistral5_dsa_kernels.index_key_scores`` computes
and the same one the pinned reference quantizes to:

    score[token] = (sum_h relu(sum_d q_fp8[h, d] * k_fp8[token, d]) * w[h])
                   * ue8m0_scale[token]

Two things are deliberately not changed here:

* **Selection.** The caller ranks the resulting score row with the existing
  ``causal_topk``, so the *rule* -- causal bound, descending score, ``-1`` past
  ``min(length, topk)`` -- stays the oracle's, not a new one. What is *not*
  guaranteed is bit-identical scores: the kernel's FP32 dot is a lane-wise tree
  over the 128 dimensions and the heads in order, where the eager path's is
  ``torch.einsum``'s, so two keys whose scores sit within that drift of each
  other at the k-th boundary can rank either way. Exact agreement therefore
  holds where the scores are exact in FP32 in any summation order -- the crafted
  fixtures here and in ``test/manual/attention/test_mistral5_dsa_decode_replay``
  (an exact small odd integer times a power of two per key) are built for that --
  and for realistic indexer output the device check asserts the drift stays
  inside the margin that could move a selection, not that the selections match.
  How an exact tie at the boundary breaks is ``torch.topk``'s business in both
  paths, and is unresolved here pending measured GPU data on real weights.
* **Index precision.** Keys stay block-quantized E4M3FN with a round-up UE8M0
  scale and scores stay FP32; the kernel reads the cache's bytes and never
  requantizes.

What still scales with the configured context, all of it bounded by the cache
rather than by the model's context setting and reused or reallocated per layer as
the eager path already is: the FP32 score scratch (4 bytes per token of the
clamped table per row, written only up to each row's live length -- columns past
it are the caller's: the masking reference re-masks them per layer, and the
captured W4 uniform-verify selection of the measured Nano native launch
instead resets the whole slice to ``-inf`` once per replay, in the first
DSA layer's selection, so those columns are
already causal at every ranking of the step), the causal top-k over that scratch
(one FP32 read per column, because
``torch.topk`` takes a static width rather than a per-row device length) and --
on the masking reference only -- the
mask and index temporaries that ranking allocates over the same width. So the
scratch is not the only full-width allocation this step keeps; what it no longer
keeps is the key expansion, which was 132 bytes of gathered, dequantized key per
token per layer. A length-bounded selection (``qsa_fast_topk`` / ``fast_topk_v2``,
which take device ``lengths`` and ``row_starts``) would bound the reduction too,
at the cost of an order-within-row that is explicitly unspecified and a tie rule
of its own -- see the note on ``Mistral5DsaAttnBackend._select_slots_paged

Sources this file follows:
  * ``vllm/models/mistral/mistral_large5/nvidia/indexer.py`` and
    ``sparse_mqa_triton.py`` (mistral/Mistral5-NemoChonk-Preview @
    16916ca8d880553d3fa46e40715654c1b6d2f2c3, Apache-2.0) for the self-addressed
    FP8 index cache layout, the padded-head convention (a head past
    ``index_n_heads`` is a zero key with a zero weight, so it contributes
    exactly zero) and the ``topk_length`` early exit -- a loop bound read from
    device memory before the tile loads, with ``-1``/out-of-range rows never
    read.
  * ``sgl-project/sglang`` PR 59465 (JustinTong0323/sglang@3ea0f99) upstream
    DSA backend for the DeepGEMM paged-MQA-logits shape this replaces on SM120.
  * this tree's ``layers/attention/qsa/{mqa,kernel}.py`` and
    ``kernels/ops/elementwise/fast_topk.py`` for the paged decode logits +
    device-length selection contract already used for QSA decode, and
    ``layers/attention/qsa/sparse_attn.py`` for the Triton house style.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.srt.layers.attention.mistral5_dsa_kernels import (
    MISTRAL5_DSA_INDEX_PAGE,
    gather_index_k,
    index_key_scores,
    index_key_views,
)

# Index pages one program covers. 16 pages is 1024 tokens, so a megabyte-wide
# table costs one program per 1024 columns of every row: a row whose live length
# is one token runs a single page of loads and the rest of the grid exits after
# one int64 load and a compare. The cost of that fixed grid is one program that
# exits per 1024 columns of the *table* rather than of the request; a device-side
# schedule (DeepGEMM's ``schedule_meta``, QSA's ``_qsa_graph_layout_kernel``)
# would launch exactly the live work instead, and that is the change to make if
# the empty programs show up in a trace.
INDEX_SCORE_PAGES_PER_PROGRAM = 16

__all__ = [
    "INDEX_SCORE_PAGES_PER_PROGRAM",
    "index_score_scratch_bytes",
    "index_scores_from_dots",
    "live_slots_for_positions",
    "paged_index_key_scores",
    "paged_index_key_scores_torch",
]


def index_score_scratch_bytes(rows: int, width: int) -> int:
    """Bytes of the FP32 score scratch a ``[rows, width]`` step needs."""
    return int(rows) * int(width) * 4


@triton.jit
def _paged_index_key_scores_kernel(
    keys_ptr,
    scales_ptr,
    q_ptr,
    w_ptr,
    table_ptr,
    ctx_ptr,
    req_ptr,
    out_ptr,
    keys_stride_page,
    keys_stride_token,
    scales_stride_page,
    scales_stride_token,
    table_stride,
    q_stride_row,
    q_stride_head,
    w_stride_row,
    out_stride,
    num_pages,
    width,
    PAGE: tl.constexpr,
    PAGES_PER_PROGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Score one request row's live index-key prefix.

    ``req_ptr``/``ctx_ptr`` are the runner's own stable buffers, read here rather
    than on the host: the request row and the causal bound of a replayed graph
    are whatever they are at replay, and the loop bound below is derived from
    them, so the recorded work is bounded by the live request and a stale
    captured length cannot reach a key.
    """
    row = tl.program_id(0).to(tl.int64)
    program = tl.program_id(1)

    # The guard comes first: nothing is read until this program knows how many
    # columns of its row are live.
    live = tl.minimum(tl.load(ctx_ptr + row).to(tl.int32), width)
    start = program * (PAGES_PER_PROGRAM * PAGE)
    stop = tl.minimum(live, start + PAGES_PER_PROGRAM * PAGE)

    table_row = tl.load(req_ptr + row).to(tl.int64) * table_stride
    out_row = row * out_stride
    dims = tl.arange(0, HEAD_DIM)
    tokens = tl.arange(0, PAGE)
    # ``num_pages`` is the cache's own extent: a slot at or past it, a negative
    # (masked) slot and anything inside the allocator's reserved page 0 all read
    # back as an empty key, exactly as ``gather_index_k`` hands them back.
    last_slot = num_pages.to(tl.int64) * PAGE

    for page_start in range(start, stop, PAGE):
        cols = page_start + tokens
        in_row = cols < live
        slots = tl.load(table_ptr + table_row + cols, mask=in_row, other=-1).to(
            tl.int64
        )
        safe = tl.maximum(slots, 0)
        page_ids = safe // PAGE
        offsets = safe % PAGE
        keyed = in_row & (slots >= PAGE) & (slots < last_slot)

        # One 128-byte key row and one UE8M0 scale per token, read out of the
        # packed cache the pool allocated. Masked lanes read nothing, so a
        # padding column never fetches a foreign key.
        codes = tl.load(
            keys_ptr
            + page_ids[:, None] * keys_stride_page
            + offsets[:, None] * keys_stride_token
            + dims[None, :],
            mask=keyed[:, None],
            other=0,
        )
        key_scale = tl.load(
            scales_ptr + page_ids * scales_stride_page + offsets * scales_stride_token,
            mask=keyed,
            other=0.0,
        )
        k_fp8 = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)

        scores = tl.zeros([PAGE], dtype=tl.float32)
        for head in tl.static_range(HEADS):
            q_fp8 = tl.load(
                q_ptr + row * q_stride_row + head * q_stride_head + dims
            ).to(tl.float32)
            dot = tl.sum(k_fp8 * q_fp8[None, :], axis=1)
            weight = tl.load(w_ptr + row * w_stride_row + head).to(tl.float32)
            scores += tl.maximum(dot, 0.0) * weight

        # An empty key is a zero score, not a -inf one: it stays selectable in a
        # row whose causal set is smaller than top-k, which is the behaviour the
        # torch path has (the causal bound, not the score, decides that set).
        tl.store(
            out_ptr + out_row + cols,
            tl.where(keyed, scores * key_scale, 0.0),
            mask=in_row,
        )


def paged_index_key_scores(
    packed: torch.Tensor,
    req_to_token: torch.Tensor,
    table_rows: torch.Tensor,
    context_lens: torch.Tensor,
    index_q_fp8: torch.Tensor,
    index_weights: torch.Tensor,
    *,
    index_head_dim: int,
    out: torch.Tensor,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> torch.Tensor:
    """Fill each row's live prefix of ``out`` with its index-key scores.

    ``table_rows[b]`` is the ``req_to_token`` row of the request behind query row
    ``b`` and ``context_lens[b]`` its causal KV length -- both the live tensors of
    the step, so on CUDA no value is read back to the host. Row ``b`` scores
    ``min(context_lens[b], out.shape[1])`` keys and writes exactly that many
    scores; the rest of the row is left as it was, and the caller owns those
    columns: a masking caller re-applies the causal bound per call, and the
    captured W4 uniform-verify selection of the measured Nano native launch
    (see ``Mistral5DsaAttnBackend._dense_verify_prep_is_dead``) resets the
    scratch to ``-inf`` once per replay before its first layer scores into it
    and then ranks the same array without a mask -- every layer of such a step
    rewrites every live position of this same ``out``, so the reset's ``-inf``
    survives every ranking of the step it bounds.

    Off CUDA, the torch mirror below runs instead (the CPU oracle tests and the
    ``sparse_mqa_attention_torch`` convention this file follows).
    """
    rows = table_rows.shape[0]
    if rows == 0:
        return out
    if not packed.is_cuda:
        return paged_index_key_scores_torch(
            packed,
            req_to_token,
            table_rows,
            context_lens,
            index_q_fp8,
            index_weights,
            index_head_dim=index_head_dim,
            out=out,
            page=page,
        )
    keys, key_scales = index_key_views(packed, index_head_dim=index_head_dim, page=page)
    if keys.stride(2) != 1 or key_scales.stride(1) != 1:
        raise ValueError(
            "the packed index cache must be contiguous inside a key and a scale, "
            f"got key strides {keys.stride(2)} and scale strides "
            f"{key_scales.stride(1)}"
        )
    if index_q_fp8.shape[-1] != index_head_dim:
        raise ValueError(
            f"index query width {index_q_fp8.shape[-1]} does not match the cache's "
            f"{index_head_dim}"
        )
    width = out.shape[1]
    pages_per_program = max(1, min(INDEX_SCORE_PAGES_PER_PROGRAM, width // page))
    _paged_index_key_scores_kernel[
        (rows, triton.cdiv(width, pages_per_program * page))
    ](
        keys,
        key_scales,
        index_q_fp8,
        index_weights,
        req_to_token,
        context_lens,
        table_rows,
        out,
        keys.stride(0),
        keys.stride(1),
        key_scales.stride(0),
        key_scales.stride(1),
        req_to_token.stride(0),
        index_q_fp8.stride(0),
        index_q_fp8.stride(1),
        index_weights.stride(0),
        out.stride(0),
        keys.shape[0],
        width,
        PAGE=page,
        PAGES_PER_PROGRAM=pages_per_program,
        HEADS=index_q_fp8.shape[1],
        HEAD_DIM=index_head_dim,
    )
    return out


def paged_index_key_scores_torch(
    packed: torch.Tensor,
    req_to_token: torch.Tensor,
    table_rows: torch.Tensor,
    context_lens: torch.Tensor,
    index_q_fp8: torch.Tensor,
    index_weights: torch.Tensor,
    *,
    index_head_dim: int,
    out: torch.Tensor,
    page: int = MISTRAL5_DSA_INDEX_PAGE,
) -> torch.Tensor:
    """Torch mirror of the kernel above -- the oracle the kernel is checked against.

    One row at a time, and only that row's live prefix: the shared-window form of
    ``index_key_scores`` that the eager path uses would hand every row the whole
    table, which is the cost this path exists to avoid. Because it is the same
    ``gather_index_k`` / ``index_key_scores`` pair the eager selection runs, its
    scores are bit-identical to the eager path's, and it is what the CPU tests
    pin the kernel's semantics with.
    """
    width = out.shape[1]
    table_rows_cpu = table_rows.to(torch.long)
    context_cpu = context_lens.to(torch.long)
    for row in range(table_rows_cpu.shape[0]):
        limit = min(int(context_cpu[row]), width)
        if limit <= 0:
            continue
        slots = req_to_token[table_rows_cpu[row], :limit]
        keys, key_scales = gather_index_k(
            packed, slots, index_head_dim=index_head_dim, page=page
        )
        out[row, :limit] = index_key_scores(
            index_q_fp8[row : row + 1], index_weights[row : row + 1], keys, key_scales
        )[0]
    return out


def live_slots_for_positions(
    req_to_token: torch.Tensor,
    table_rows: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Physical KV slots of per-row logical ``positions``, ``-1`` kept as ``-1``.

    Reads the ``req_to_token`` rows of the step -- the same gather the eager path
    does through its window -- so a request whose pages moved (a radix hit, a
    retraction restore, a re-numbered batch) is mapped through the table that is
    live now, and a causally invalid position still maps to ``-1`` instead of
    fetching slot 0. A ``[rows, top-k]`` gather, so no window over the whole
    table is materialized to do it.
    """
    invalid = positions < 0
    columns = torch.where(invalid, torch.zeros_like(positions), positions).to(
        torch.long
    )
    # ``positions`` indexes the score row, whose width is clamped to the table's;
    # clamp again so a caller that scored wider than the table cannot wrap.
    columns = columns.clamp(max=req_to_token.shape[1] - 1)
    # Advanced indexing on both axes: it reads the ``rows x top-k`` elements it
    # returns and no others, which is the point -- ``req_to_token[row_index]``
    # alone would copy a whole table row per request to pick 2048 entries out of
    # it, and ``gather`` along dim 1 could not permute the rows at all.
    slots = req_to_token[table_rows.to(torch.long).unsqueeze(1), columns].to(
        torch.int32
    )
    return torch.where(invalid, torch.full_like(slots, -1), slots)


# ---------------------------------------------------------------- prefill tail
#
# The eager grouped selection scores a request's rows against one gathered key
# window, and what made that scoring expensive was not the dot product but what
# came after it: ``index_key_scores`` materializes the ReLU of the dots, the
# weighted dots, their head reduction and the scaled reduction, the caller then
# right-pads that to the ranking width and ``causal_topk`` masks it into another
# copy -- two heads-wide and three full-width FP32 arrays where the answer is one.
# Below is the same expression as a single pass over the dots the caller already
# made, which is the same arithmetic ``index_key_scores`` does and the same one the
# pinned reference quantizes to; only the temporaries are gone.
#
# What the pass may NOT change is the value of a surviving score, because the
# boundary a request keeps is decided by ranking these numbers: so the head
# reduction is a left fold from the FP32 +0.0 identity the torch reducer starts
# from -- ``(((0 + h0) + h1) + h2) + h3``, in head order, a paired/tree sum of four
# FP32 terms being a different FP32 number, and seeding the accumulator with the
# first term instead would leave -0.0 where four negative weights on zeroed dots
# leave +0.0; every multiply and every add is stated as its own round-to-nearest
# FP32 operation (``libdevice.mul_rn``/``add_rn``) launched with flush-to-zero off,
# because an FMA that folds a weight multiply into the running sum drops one
# rounding and FTZ turns a real tiny score into the zero of an absent key; the
# per-key scale is applied only after the reduction; and ReLU is a comparison
# rather than ``tl.maximum``, so a NaN dot stays NaN as ``torch.relu`` keeps it
# instead of collapsing to a selectable zero.

# Columns one program of the fused scoring pass covers. The row width is the
# request's own page-rounded length, so the pass is tiled along it rather than
# sized to it.
SCORE_COLUMNS_PER_PROGRAM = 512


@triton.jit
def _index_scores_from_dots_kernel(
    dots_ptr,
    w_ptr,
    scale_ptr,
    ctx_ptr,
    out_ptr,
    dots_stride_row,
    dots_stride_head,
    dots_stride_key,
    w_stride_row,
    w_stride_head,
    scale_stride,
    ctx_stride,
    out_stride_row,
    num_keys,
    num_cols,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fold one group's index dots into its causal score row.

    ``dots[r, h, c]`` are the FP32 head logits of query row ``r`` against key
    column ``c`` -- whatever layout the caller's dot product returned, every
    stride is read rather than assumed; ``w``/``scale``/``ctx`` are the same
    group's weights, the keys' own UE8M0 scales and the rows' causal lengths, all
    read on the device so a step that plans from host metadata still prices this
    from live data. Row ``r`` writes every column below ``num_cols``: its score
    for the columns that are both inside the scored key set (``num_keys`` wide) and
    inside its own causal bound, ``-inf`` for the rest, which is what lets the
    caller rank the array it gets back instead of masking a copy of it.
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    scored = cols < num_keys
    dots_row = dots_ptr + row * dots_stride_row
    w_row = w_ptr + row * w_stride_row
    # The FP32 +0.0 the torch head reduction starts from, with every head added
    # onto it: no term seeds the accumulator directly and no add is contracted.
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for head in tl.static_range(HEADS):
        dot = tl.load(
            dots_row + head * dots_stride_head + cols * dots_stride_key,
            mask=scored,
            other=0.0,
        )
        weight = tl.load(w_row + head * w_stride_head).to(tl.float32)
        # Not tl.maximum: a NaN dot has to stay NaN the way torch.relu keeps it,
        # rather than becoming a score of a key no row should be able to select.
        term = libdevice.mul_rn(tl.where(dot < 0.0, 0.0, dot), weight)
        total = libdevice.add_rn(total, term)
    key_scale = tl.load(scale_ptr + cols * scale_stride, mask=scored, other=0.0).to(
        tl.float32
    )
    # The key's own scale is applied only now, to the whole reduction, and the
    # bound is the row's live length widened rather than narrowed -- an int64
    # length stays int64 here, since narrowing it would be the one place this step
    # could lose a length the plan did not mean. A negative length is as empty as a
    # zero one, since no column index is below either.
    live = tl.load(ctx_ptr + row * ctx_stride).to(tl.int64)
    tl.store(
        out_ptr + row * out_stride_row + cols,
        tl.where(
            scored & (cols < live),
            libdevice.mul_rn(total, key_scale),
            float("-inf"),
        ),
        mask=cols < num_cols,
    )


def index_scores_from_dots(
    dots: torch.Tensor,
    weights: torch.Tensor,
    key_scale: torch.Tensor,
    context_lens: torch.Tensor,
    out: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Write ``out`` from the FP32 index dots a group of rows was scored at.

    ``dots`` is ``[rows, heads, keys]`` in the regular contiguous layout -- the
    ``rhd,kd->rhk`` form the grouped selection makes when it comes back row
    major, key stride 1 and row stride ``heads * keys`` -- with ``keys`` a
    positive multiple of ``MISTRAL5_DSA_INDEX_PAGE``; ``weights``
    ``[rows, heads]``, ``key_scale`` the ``[keys]`` UE8M0 scales of the gathered
    keys, ``context_lens`` the rows' causal lengths and ``out`` a contiguous
    FP32 ``[rows, width]`` score matrix with ``width >= keys``. Returns ``out``,
    every column of it written: the scores of the causal keys and ``-inf``
    everywhere else, so it can go straight to
    ``causal_topk_from_causal_scores`` at the width the ranking was always going
    to run at. Nothing is read back to the host and no operand is copied.

    Returns ``None`` for dots in any other layout (transposed or batched
    strides, a non-multiple key width, a host or non-FP32 tensor): the pass has
    no second implementation, and the caller falls back to the torch scoring
    that layout's einsum reduction order would not match bit for bit anyway.

    This is the CUDA path only: the torch scoring the grouped selection already
    runs is the CPU control and the one every unsupported shape falls back to.
    """
    if (
        dots.ndim != 3
        or dots.dtype is not torch.float32
        or not dots.is_cuda
        or not dots.is_contiguous()
        or dots.stride(2) != 1
        or dots.shape[2] <= 0
        or dots.shape[2] % MISTRAL5_DSA_INDEX_PAGE
    ):
        return None
    rows, heads, keys = dots.shape
    if (
        weights.ndim != 2
        or tuple(weights.shape) != (rows, heads)
        or key_scale.ndim != 1
        or key_scale.shape[0] != keys
        or context_lens.ndim != 1
        or context_lens.shape[0] != rows
    ):
        raise ValueError(
            f"a {rows}x{heads}x{keys} dot set needs weights of {tuple((rows, heads))}, "
            f"{keys} key scales and {rows} causal lengths, got {tuple(weights.shape)}"
            f" / {tuple(key_scale.shape)} / {tuple(context_lens.shape)}"
        )
    if (
        out.ndim != 2
        or out.dtype is not torch.float32
        or not out.is_contiguous()
        or out.shape[0] != rows
        or out.shape[1] < keys
    ):
        raise ValueError(
            f"a {rows}x{keys} dot set cannot score into a contiguous FP32 matrix "
            f"{out.dtype}{tuple(out.shape)}"
        )
    # FTZ off, and only here: the default makes libdevice round subnormals away,
    # which would score a real tiny key as an absent one. See the note above the
    # kernel for the head order and the contraction this launch has to keep out.
    _index_scores_from_dots_kernel[
        (rows, triton.cdiv(out.shape[1], SCORE_COLUMNS_PER_PROGRAM))
    ](
        dots,
        weights,
        key_scale,
        context_lens,
        out,
        dots.stride(0),
        dots.stride(1),
        dots.stride(2),
        weights.stride(0),
        weights.stride(1),
        key_scale.stride(0),
        context_lens.stride(0),
        out.stride(0),
        keys,
        out.shape[1],
        HEADS=heads,
        BLOCK=SCORE_COLUMNS_PER_PROGRAM,
        enable_reflect_ftz=False,
    )
    return out
