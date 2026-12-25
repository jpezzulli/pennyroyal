# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from the donor's radix-selection structure in
# flashinfer/experimental/b12x/attention/dsa_indexer/fp8_grouped_decode.py
# @ 733cdee5080de89f0d13d37553f0cbc5b24b4254 and
# fp8_prefill_fused.py @ b4ac8a4e121a5f024e8d817473a8315b0f656867
# (Apache-2.0).

"""Stable packed-pair selection for the FP8 indexer kernels.

The packed pair is ``(logical_position << 32) | fp32_score_bits``.  Stable
selection orders by the full FP32 score and then by the logical position.  The
radix digits are 10+10+6+6 score bits followed by two 10-bit position digits;
position digits are visited only when the score cutoff is oversubscribed.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .tiled_topk import (
    _convert_to_uint32,
    _smem_ld,
    _smem_red_add,
    _smem_st,
    _smem_xadd,
)


@dsl_user_op
def _raw_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@cute.jit
def _stable_pair_key(pair: Uint64) -> Uint64:
    """Return ``(canonical_score_key << 20) | logical_position``."""
    bits = Uint32(pair & Uint64(0xFFFFFFFF))
    score_key = _convert_to_uint32(_raw_bits_to_f32(bits))
    # IEEE equality treats -0 and +0 as equal.  Canonicalize both for radix
    # ordering while retaining the original pair for the output score.
    if (bits & Uint32(0x7FFFFFFF)) == Uint32(0):
        score_key = Uint32(0x80000000)
    position = Uint32(pair >> Uint64(32)) & Uint32(0x000FFFFF)
    return (Uint64(score_key) << Uint64(20)) | Uint64(position)


@cute.jit
def _stable_suffix_sum_1024(
    s_hist: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    tx: Int32,
    warp: Int32,
    lane: Int32,
):
    b = tx * Int32(2)
    v0 = Int32(s_hist[b])
    v1 = Int32(s_hist[b + Int32(1)])
    wsum = v0 + v1
    for delta in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_down(wsum, offset=1 << delta)
        if lane < Int32(32 - (1 << delta)):
            wsum = wsum + other
    if lane == Int32(0):
        s_warp_scratch[warp] = wsum
    cute.arch.sync_threads()

    ws = Int32(s_warp_scratch[lane]) if lane < Int32(16) else Int32(0)
    for delta in cutlass.range_constexpr(4):
        other = cute.arch.shuffle_sync_down(ws, offset=1 << delta)
        if lane < Int32(16 - (1 << delta)):
            ws = ws + other
    suffix_after_warp = Int32(0)
    if warp < Int32(15):
        suffix_after_warp = cute.arch.shuffle_sync(ws, warp + Int32(1))
    s_hist[b] = wsum + suffix_after_warp
    s_hist[b + Int32(1)] = (wsum - v0) + suffix_after_warp
    cute.arch.sync_threads()


@cute.jit
def _stable_hist_scan(
    carry_pairs: cute.Tensor,
    s_pairs: cute.Tensor,
    segment_base: Int64,
    segment_stride: Int64,
    counts: cute.Tensor,
    num_splits: Int32,
    n_total: Int32,
    prefix: Uint64,
    prefix_mask: Uint64,
    shift: Uint32,
    digit_mask: Uint32,
    h0_addr: Int32,
    tx: Int32,
    threads: cutlass.Constexpr[int],
    merged: cutlass.Constexpr[bool],
):
    s = Int32(0)
    while s < num_splits:
        cnt = n_total
        sb = segment_base
        if cutlass.const_expr(merged):
            cnt = Int32(counts[s])
            sb = segment_base + Int64(s) * segment_stride
        i = tx
        while i < cnt:
            if cutlass.const_expr(merged):
                pair = Uint64(carry_pairs[sb + Int64(i)])
            else:
                pair = Uint64(s_pairs[i])
            key = _stable_pair_key(pair)
            if (key & prefix_mask) == prefix:
                digit = Int32((key >> Uint64(shift)) & Uint64(digit_mask))
                _smem_red_add(h0_addr, digit, Int32(1))
            i += Int32(threads)
        s += Int32(1)


@cute.jit
def _stable_emit_scan(
    carry_pairs: cute.Tensor,
    s_pairs: cute.Tensor,
    segment_base: Int64,
    segment_stride: Int64,
    counts: cute.Tensor,
    num_splits: Int32,
    n_total: Int32,
    prefix: Uint64,
    prefix_mask: Uint64,
    shift: Uint32,
    digit_mask: Uint32,
    pivot: Int32,
    next_rem: Int32,
    bucket: Int32,
    ctr_addr: Int32,
    s_out: cute.Tensor,
    out_pairs: cute.Tensor,
    topk_static: cutlass.Constexpr[int],
    tx: Int32,
    threads: cutlass.Constexpr[int],
    merged: cutlass.Constexpr[bool],
):
    s = Int32(0)
    while s < num_splits:
        cnt = n_total
        sb = segment_base
        if cutlass.const_expr(merged):
            cnt = Int32(counts[s])
            sb = segment_base + Int64(s) * segment_stride
        i = tx
        while i < cnt:
            if cutlass.const_expr(merged):
                pair = Uint64(carry_pairs[sb + Int64(i)])
            else:
                pair = Uint64(s_pairs[i])
            key = _stable_pair_key(pair)
            if (key & prefix_mask) == prefix:
                digit = Int32((key >> Uint64(shift)) & Uint64(digit_mask))
                if digit > pivot:
                    pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                    if pos < Int32(topk_static):
                        if cutlass.const_expr(merged):
                            out_pairs[pos] = pair
                        else:
                            s_out[pos] = Uint16(i)
                elif digit == pivot:
                    if next_rem > Int32(0) and bucket == next_rem:
                        pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                        if pos < Int32(topk_static):
                            if cutlass.const_expr(merged):
                                out_pairs[pos] = pair
                            else:
                                s_out[pos] = Uint16(i)
            i += Int32(threads)
        s += Int32(1)


@cute.jit
def _stable_select(
    carry_pairs: cute.Tensor,
    segment_base: Int64,
    segment_stride: Int64,
    counts: cute.Tensor,
    num_splits: Int32,
    n_total: Int32,
    topk_static: cutlass.Constexpr[int],
    tx: Int32,
    warp: Int32,
    lane: Int32,
    s_pairs: cute.Tensor,
    s_hist0: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    s_out: cute.Tensor,
    out_pairs: cute.Tensor,
    h0_addr: Int32,
    s_ctrl_addr: Int32,
    threads: cutlass.Constexpr[int],
    merged: cutlass.Constexpr[bool],
):
    """Select top-k packed pairs, writing indices locally or pairs on merge."""
    ctr_addr = s_ctrl_addr
    thr_addr = s_ctrl_addr + Int32(4)
    rem_addr = s_ctrl_addr + Int32(8)

    # Local callers retain the original s_pairs/s_out epilogue contract.  The
    # merge caller uses out_pairs and never touches these two local tensors.
    if cutlass.const_expr(not merged):
        i = tx
        while i < n_total:
            s_pairs[i] = Uint64(carry_pairs[segment_base + Int64(i)])
            i += Int32(threads)
    if tx == Int32(0):
        _smem_st(ctr_addr, Int32(0), Int32(0))
        _smem_st(rem_addr, Int32(0), Int32(topk_static))
    cute.arch.sync_threads()

    prefix = Uint64(0)
    prefix_mask = Uint64(0)
    rem = Int32(topk_static)
    for round_idx in cutlass.range_constexpr(6):
        # All CTA threads take the same control branch from shared memory.
        rem = Int32(_smem_ld(rem_addr, Int32(0)))
        if rem > Int32(0):
            # Composite layout is score_key << 20 | position: the six
            # most-significant digit shifts are 42, 32, 26, 20, 10, 0.
            shift = Uint32(0)
            digit_mask = Uint32(0)
            if cutlass.const_expr(round_idx == 0):
                shift = Uint32(42)
                digit_mask = Uint32(1023)
            if cutlass.const_expr(round_idx == 1):
                shift = Uint32(32)
                digit_mask = Uint32(1023)
            if cutlass.const_expr(round_idx == 2):
                shift = Uint32(26)
                digit_mask = Uint32(63)
            if cutlass.const_expr(round_idx == 3):
                shift = Uint32(20)
                digit_mask = Uint32(63)
            if cutlass.const_expr(round_idx == 4):
                shift = Uint32(10)
                digit_mask = Uint32(1023)
            if cutlass.const_expr(round_idx == 5):
                shift = Uint32(0)
                digit_mask = Uint32(1023)

            if tx < Int32(512):
                s_hist0[tx] = Int32(0)
                s_hist0[tx + Int32(512)] = Int32(0)
            if tx == Int32(0):
                s_hist0[Int32(1024)] = Int32(0)
                _smem_st(thr_addr, Int32(0), Int32(0))
                _smem_st(rem_addr, Int32(0), rem)
            cute.arch.sync_threads()

            _stable_hist_scan(
                carry_pairs,
                s_pairs,
                segment_base,
                segment_stride,
                counts,
                num_splits,
                n_total,
                prefix,
                prefix_mask,
                shift,
                digit_mask,
                h0_addr,
                tx,
                threads,
                merged,
            )
            cute.arch.sync_threads()
            _stable_suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)

            # Visit every bin, including odd bins and the zero-filled bins of
            # the 6-bit digits.  Bin 1024 is the zero sentinel for b + 1.
            b = tx
            while b < Int32(1024):
                if Int32(s_hist0[b]) >= rem and Int32(s_hist0[b + Int32(1)]) < rem:
                    _smem_st(thr_addr, Int32(0), b)
                    _smem_st(
                        rem_addr,
                        Int32(0),
                        rem - Int32(s_hist0[b + Int32(1)]),
                    )
                b += Int32(threads)
            cute.arch.sync_threads()
            pivot = Int32(_smem_ld(thr_addr, Int32(0)))
            next_rem = Int32(_smem_ld(rem_addr, Int32(0)))
            greater = Int32(s_hist0[pivot + Int32(1)])
            bucket = Int32(s_hist0[pivot]) - greater

            _stable_emit_scan(
                carry_pairs,
                s_pairs,
                segment_base,
                segment_stride,
                counts,
                num_splits,
                n_total,
                prefix,
                prefix_mask,
                shift,
                digit_mask,
                pivot,
                next_rem,
                bucket,
                ctr_addr,
                s_out,
                out_pairs,
                topk_static,
                tx,
                threads,
                merged,
            )
            cute.arch.sync_threads()

            # An exact-fit bucket finishes without visiting position digits;
            # only an oversubscribed final score bucket needs those rounds.
            # Unique logical positions make the last digit an exact fit, so
            # no atomic last-digit tie lottery is needed.
            done = Int32((next_rem == Int32(0)) | (bucket == next_rem))
            if cutlass.const_expr(round_idx == 5):
                done = Int32(1)
            if done != Int32(0):
                if tx == Int32(0):
                    _smem_st(rem_addr, Int32(0), Int32(0))
            else:
                prefix = prefix | (Uint64(pivot) << Uint64(shift))
                prefix_mask = prefix_mask | (Uint64(digit_mask) << Uint64(shift))
                if tx == Int32(0):
                    _smem_st(rem_addr, Int32(0), next_rem)
            cute.arch.sync_threads()
            rem = Int32(_smem_ld(rem_addr, Int32(0)))
    cute.arch.sync_threads()


__all__ = ["_stable_select"]
