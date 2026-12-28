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
"""Fused wide-residual passes for verified Nano W2–W8 verify and prefill (SM120).

The shortcut-MoE block touches the FP32 wide residual six times per step: two
pre-mixer reads, a mixer write followed by the shared expert's read, and the
terminal write. Each read materializes a ``[rows, 3 * hidden]`` FP32 read and
each write allocates a new one, so the block pays for the streams again and
again on the measured steps. This file replaces those passes on exactly the
screened configurations -- a uniform W2–W8 chain target verify at physical rows
2..64, or ordinary target EXTEND prefill at physical rows 64..16384 (including
uneven row counts), with contiguous CUDA FP32 ``[M, 3 * 3072]`` streams, BF16
out_dtype, FP32 contiguous factor vectors on the streams' device and a BF16
row-major update. Every other step, and any operand this file declines on its
own metadata check, keeps the plain PyTorch ops in ``models/mistral5.py``,
which stay the reference and the unsupported path.
Nothing here raises on the dispatch path and nothing consults the ambient
default dtype: the model loader restores the FP32 default right after
construction, so the modules' own ``out_dtype``/``num_streams`` are the facts.

The fused ops reproduce the *installed* torch kernels' operation order, not a
PyTorch algebraic guarantee, and the checks are what bound that to the measured
geometries:

* Write (``Mistral5WideResidualConnection.write`` == ``addcmul`` of the
  retained streams with ``update.float() * write_weight``): one round-to-nearest
  FP32 multiply of retention and stream, then one FP32 FMA of the update and
  the write factor onto that product. This matches the donor kernel's
  ``tl.fma(u, ws, x * rt)`` write.
* Read (``torch.matmul`` of the FP32 ``[3]`` factor vector over the
  ``[rows, 3, hidden]`` stream view, cast to BF16): ``mul_rn(s0, f0)``, then
  ``fma(s1, f1, acc)``. The stream-2 term at the measured verify physical rows
  (``rows = batch * draft_token_num``) rounds as ``add_rn(acc, mul_rn(s2, f2))``
  for ``rows <= 36`` and as a single ``fma(s2, f2, acc)`` for ``rows >= 39``;
  the choice passes as a constexpr derived from the tensor's actual row count.
  The fused read was bit-identical to eager at the measured W2–W8 geometries;
  prefill measurements are bounded by the sampled grid below.
* Every launch runs with FTZ off (``enable_reflect_ftz=False``, same convention
  as ``mistral5_lechonk_index.py``), because FTZ would round a real tiny FP32
  residual term away; and the RMSNorm that consumes each read stays the exact
  torch module it is today -- the donor's read+RMSNorm fusion is deliberately
  not copied here, since it re-associates the normalization.

On the installed SM120 torch 2.13 with FMA tail enabled, all five residual
outputs were bit-identical to eager at 5888 rows across all 28 Heretic shortcut
layers, and on a sampled shape grid through 16384 rows including uneven lengths.
These are measured geometries, not a universal bitwise guarantee; unsupported
operands keep the conditional eager fallback described by each wrapper.

Adapted from upstream SGLang PR #59465 (Apache-2.0,
``sgl-project/sglang @ 3ea0f99cd82dbb57b98f2470368cc75175ec2aaf``,
``python/sglang/srt/layers/mistral5_kernels.py`` lines 94-253): the split
write-only / write+read kernels and the channel tiling are that donor's shape;
the all-FMA read and the fused RMSNorm are not, for the reasons above.

No host synchronization anywhere: every check is tensor metadata (shape,
strides, contiguity, dtype, device) that CUDA-graph capture can bake in, and
each output is a fresh allocation -- no persistent scratch, no input mutation,
no alias of a tensor the eager path did not already hand forward, and no
launch is attempted with an operand it did not validate.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

__all__ = [
    "verified_w4_stream_width",
    "wide_residual_double_read",
    "write_wide_residual",
    "write_wide_residual_read",
]

# The verified geometry. The row layout is the eager _split_streams contract
# (a row is [s0 | s1 | s2]); verify rows are batch * draft_token_num for W2..W8
# and batches 1..16, within physical rows 2..64 -- Nano's three 3072-wide
# streams. W4 remains the default for direct callers; the model supplies
# non-W4 widths. These are the measured geometries, not a search space; keep
# the eager torch ops as the unsupported path outside them.
_NUM_STREAMS = 3
_VERIFIED_HIDDEN = 3072
_DRAFT_WIDTH = 4
_MIN_DRAFT_WIDTH = 2
_MAX_DRAFT_WIDTH = 8
_MAX_VERIFY_BATCH = 16
_MAX_FUSED_ROWS = 64
# Stream-2 term boundary of the measured verify windows (rows <=36 mul+add,
# rows >=39 FMA); admitted rows skip 37 and 38.
_TAIL_FMA_MIN_ROWS = 39
# Channel tile: small so one narrow verify request still spreads over many
# blocks (hidden 3072 -> 24 tiles per row), and it divides the verified hidden width
# exactly, so no program needs a column mask. Fixed, per the no-autotune rule.
_TILE = 128


def verified_w4_stream_width(
    streams: torch.Tensor, draft_width: int = _DRAFT_WIDTH
) -> Optional[int]:
    """Hidden width of a wide-residual tensor the fused passes may serve, else None.

    Admits only the proven geometry, read from the tensor itself: a contiguous
    CUDA FP32 ``[M, 3 * 3072]`` whose actual ``M`` is a multiple of the supplied
    draft width, with 1..16 batches inside the measured W2..W8 window. Pure
    host-side metadata -- cheap to re-check at every dispatch, safe in graph
    capture, no device query.
    """
    if (
        streams.ndim != 2
        or streams.dtype is not torch.float32
        or not streams.is_cuda
        or not streams.is_contiguous()
    ):
        return None
    rows, width = streams.shape
    if (
        width != _NUM_STREAMS * _VERIFIED_HIDDEN
        or draft_width not in range(_MIN_DRAFT_WIDTH, _MAX_DRAFT_WIDTH + 1)
        or rows % draft_width
        or not 1 <= rows // draft_width <= _MAX_VERIFY_BATCH
        or not _MIN_DRAFT_WIDTH <= rows <= _MAX_FUSED_ROWS
    ):
        return None
    return width // _NUM_STREAMS


def _prefill_stream_width(streams: torch.Tensor) -> Optional[int]:
    """Hidden width of an ordinary-prefill tensor the fused passes may serve.

    Admits only a contiguous CUDA FP32 ``[M, 3 * 3072]`` with physical rows
    64..16384 inclusive. Unlike verify, ``M`` need not be a multiple of the
    draft width.
    """
    if (
        streams.ndim != 2
        or streams.dtype is not torch.float32
        or not streams.is_cuda
        or not streams.is_contiguous()
    ):
        return None
    rows, width = streams.shape
    if width != _NUM_STREAMS * _VERIFIED_HIDDEN or not 64 <= rows <= 16384:
        return None
    return width // _NUM_STREAMS


def _factors_ok(vector: torch.Tensor, device) -> bool:
    """A per-stream factor vector of the kind the eager ops read: contiguous
    CUDA FP32 ``[3]`` on the streams' own device (an FP32 ``[3]`` CPU vector
    equals a CUDA device nowhere). Unsupported factors keep the original ops --
    nothing here raises."""
    return (
        vector.dtype is torch.float32
        and vector.shape == (_NUM_STREAMS,)
        and vector.stride(0) == 1
        and vector.device == device
    )


def _update_ok(update: torch.Tensor, rows: int, hidden: int, device) -> bool:
    """The BF16 row-major update layout the write pass was verified against."""
    return (
        update.dtype is torch.bfloat16
        and update.ndim == 2
        and update.shape == (rows, hidden)
        and update.device == device
        and update.stride(1) == 1
    )


@triton.jit
def _read_mix(s0, s1, s2, f_ptr, FMA_TAIL: tl.constexpr):
    """sum_k f_k * s_k in the eager ``torch.matmul``'s operation order.

    ``s_k`` are the three stream tiles, ``f_ptr`` the FP32 factor vector. The
    first term is a bare multiply, the second folds in as an FMA, and the
    third is an FMA exactly where the installed reduction at these rows makes
    it one (``FMA_TAIL``); ``libdevice`` round-to-nearest ops so no compiler
    contraction can drop a rounding the eager read paid for.
    """
    acc = libdevice.mul_rn(s0, tl.load(f_ptr))
    acc = libdevice.fma(s1, tl.load(f_ptr + 1), acc)
    f2 = tl.load(f_ptr + 2)
    if FMA_TAIL:
        acc = libdevice.fma(s2, f2, acc)
    else:
        acc = libdevice.add_rn(acc, libdevice.mul_rn(s2, f2))
    return acc


@triton.jit
def _double_read_kernel(
    streams_ptr,
    factors_a_ptr,
    factors_b_ptr,
    out_a_ptr,
    out_b_ptr,
    streams_stride_row,
    out_a_stride_row,
    out_b_stride_row,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    FMA_TAIL: tl.constexpr,
):
    """Two wide-residual reads of the same streams, one pass over the FP32 data.

    The eager path runs each read's matmul over the whole ``[rows, 3 * hidden]``
    tensor on its own; here the streams tile is loaded once and mixed twice,
    each with its own factor vector and its own BF16 cast.
    """
    cols = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1).to(tl.int64)
    in_row = streams_ptr + row * streams_stride_row
    s0 = tl.load(in_row + cols)
    s1 = tl.load(in_row + HIDDEN_SIZE + cols)
    s2 = tl.load(in_row + 2 * HIDDEN_SIZE + cols)
    mix_a = _read_mix(s0, s1, s2, factors_a_ptr, FMA_TAIL).to(tl.bfloat16)
    mix_b = _read_mix(s0, s1, s2, factors_b_ptr, FMA_TAIL).to(tl.bfloat16)
    tl.store(out_a_ptr + row * out_a_stride_row + cols, mix_a)
    tl.store(out_b_ptr + row * out_b_stride_row + cols, mix_b)


@triton.jit
def _write_kernel(
    streams_ptr,
    out_ptr,
    update_ptr,
    write_ptr,
    retention_ptr,
    read_ptr,
    read_out_ptr,
    streams_stride_row,
    out_stride_row,
    update_stride_row,
    read_out_stride_row,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    FMA_TAIL: tl.constexpr,
    DO_READ: tl.constexpr,
):
    """Wide-residual write, and optionally the read of the just-written streams.

    One FP32 multiply (retention on the old stream) and one FP32 FMA (the
    BF16 update widened against the write factor, onto that product) per
    stream -- the eager ``addcmul``'s exact operations. With ``DO_READ`` the
    three written streams are still in registers, so the successor's read
    folds in over them in the eager read's order and lands BF16; the eager
    pair would have written and re-read the whole FP32 tensor in between.
    """
    cols = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1).to(tl.int64)
    in_row = streams_ptr + row * streams_stride_row
    out_row = out_ptr + row * out_stride_row
    u = tl.load(update_ptr + row * update_stride_row + cols).to(tl.float32)
    x0 = tl.load(in_row + cols)
    y0 = libdevice.fma(
        u, tl.load(write_ptr), libdevice.mul_rn(tl.load(retention_ptr), x0)
    )
    tl.store(out_row + cols, y0)
    x1 = tl.load(in_row + HIDDEN_SIZE + cols)
    y1 = libdevice.fma(
        u,
        tl.load(write_ptr + 1),
        libdevice.mul_rn(tl.load(retention_ptr + 1), x1),
    )
    tl.store(out_row + HIDDEN_SIZE + cols, y1)
    x2 = tl.load(in_row + 2 * HIDDEN_SIZE + cols)
    y2 = libdevice.fma(
        u,
        tl.load(write_ptr + 2),
        libdevice.mul_rn(tl.load(retention_ptr + 2), x2),
    )
    tl.store(out_row + 2 * HIDDEN_SIZE + cols, y2)
    if DO_READ:
        mix = _read_mix(y0, y1, y2, read_ptr, FMA_TAIL).to(tl.bfloat16)
        tl.store(read_out_ptr + row * read_out_stride_row + cols, mix)


def _launch_write(streams, update, write_weight, retention, read_weight, out_read):
    rows = streams.shape[0]
    hidden = streams.shape[1] // _NUM_STREAMS
    out = torch.empty_like(streams)
    _write_kernel[(hidden // _TILE, rows)](
        streams,
        out,
        update,
        write_weight,
        retention,
        read_weight if read_weight is not None else write_weight,
        out_read if out_read is not None else out,
        streams.stride(0),
        out.stride(0),
        update.stride(0),
        out_read.stride(0) if out_read is not None else 0,
        HIDDEN_SIZE=hidden,
        BLOCK=_TILE,
        FMA_TAIL=rows >= _TAIL_FMA_MIN_ROWS,
        DO_READ=read_weight is not None,
        enable_reflect_ftz=False,
    )
    return out


def wide_residual_double_read(
    streams: torch.Tensor,
    factors_a: torch.Tensor,
    factors_b: torch.Tensor,
    *,
    prefill: bool = False,
    draft_width: int = _DRAFT_WIDTH,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """The two wide reads of ``streams`` in one pass, as BF16 ``[rows, hidden]``.

    ``factors_a`` / ``factors_b`` are the precomputed FP32 read weights of two
    ``Mistral5WideResidualRead`` / ``Mistral5WideResidualConnection`` users --
    the shortcut read and the mixer-connection read of one block, in the block's
    order. The measured geometries are bit-identical to the two eager reads
    (same operation order, same BF16 round-to-nearest cast). ``prefill`` selects
    the ordinary-prefill row screen; its default keeps the W4 verify screen.
    Returns ``None``, before any launch, when the streams or either factor
    vector is outside that screen, so the caller runs the two eager reads.
    ``draft_width`` selects the uniform verify width; prefill ignores it.
    """
    hidden = (
        _prefill_stream_width(streams)
        if prefill
        else verified_w4_stream_width(streams, draft_width)
    )
    device = streams.device
    if (
        hidden is None
        or not _factors_ok(factors_a, device)
        or not _factors_ok(factors_b, device)
    ):
        return None
    rows = streams.shape[0]
    out_a = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    out_b = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    _double_read_kernel[(hidden // _TILE, rows)](
        streams,
        factors_a,
        factors_b,
        out_a,
        out_b,
        streams.stride(0),
        out_a.stride(0),
        out_b.stride(0),
        HIDDEN_SIZE=hidden,
        BLOCK=_TILE,
        FMA_TAIL=rows >= _TAIL_FMA_MIN_ROWS,
        enable_reflect_ftz=False,
    )
    return out_a, out_b


def write_wide_residual_read(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_connection,
    read_connection,
    *,
    prefill: bool = False,
    draft_width: int = _DRAFT_WIDTH,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """The residual write and its successor's read, in one pass.

    Returns ``(new_streams, shared_read)``: the FP32 ``[rows, 3 * hidden]``
    streams after ``write_connection.write(streams, update)``, and
    ``read_connection``'s BF16 read of those new streams -- the pair the eager
    block runs as a write (two full-tensor temporaries) and then a read (a
    third full-tensor pass), here in one allocation plus the BF16 read row.
    Returns ``None`` -- before any launch, so the caller runs the eager pair --
    when any operand is outside the selected verify/prefill screen: geometry,
    the BF16 row-major update layout on the streams' device, the reading
    connection's BF16 out_dtype, or any factor vector. ``prefill`` defaults to
    the original W4 verify screen; ``draft_width`` selects W2..W8 verify and is
    ignored for prefill.
    """
    hidden = (
        _prefill_stream_width(streams)
        if prefill
        else verified_w4_stream_width(streams, draft_width)
    )
    device = streams.device
    write_weight = write_connection.write_weight
    retention = write_connection.retention
    read_weight = read_connection.read_weight
    if (
        hidden is None
        or not _update_ok(update, streams.shape[0], hidden, device)
        or read_connection.out_dtype is not torch.bfloat16
        or not _factors_ok(write_weight, device)
        or not _factors_ok(retention, device)
        or not _factors_ok(read_weight, device)
    ):
        return None
    out_read = torch.empty(
        (streams.shape[0], hidden), dtype=torch.bfloat16, device=device
    )
    out = _launch_write(streams, update, write_weight, retention, read_weight, out_read)
    return out, out_read


def write_wide_residual(
    streams: torch.Tensor,
    update: torch.Tensor,
    connection,
    *,
    prefill: bool = False,
    draft_width: int = _DRAFT_WIDTH,
):
    """The terminal residual write alone, or ``connection.write``'s result.

    Uses the selected verify/prefill screen (W4 verify by default), without the
    retained-stream temporary. ``draft_width`` selects W2..W8 verify and is
    ignored for prefill. Any operand outside that geometry, update layout or
    factor set takes the connection's own write instead, so the original ops
    remain the unsupported path here too.
    """
    hidden = (
        _prefill_stream_width(streams)
        if prefill
        else verified_w4_stream_width(streams, draft_width)
    )
    device = streams.device
    write_weight = connection.write_weight
    retention = connection.retention
    if (
        hidden is None
        or not _update_ok(update, streams.shape[0], hidden, device)
        or not _factors_ok(write_weight, device)
        or not _factors_ok(retention, device)
    ):
        return connection.write(streams, update)
    return _launch_write(streams, update, write_weight, retention, None, None)
