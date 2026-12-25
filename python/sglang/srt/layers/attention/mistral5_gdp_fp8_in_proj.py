"""Experimental Mistral 5 Nano GDP input projection on SM120, TP1.

The caller selects decode or target verification and keeps the original BF16
linear for prefill and any call that returns None. This standalone candidate
covers 1 to 64 physical rows including graph padding. At verification width
four, 1, 6 and 16 requests occupy 4, 24 and 64 rows respectively.

Both launches read BF16 activations and write directly into one BF16 output
in Mistral5GDPMixer order [z, V, K, Q, b, a]. The first 18,432 columns use
rowwise FP8 weights, FP32 accumulation and one FP32 scale per output channel.
The final 96 columns use the original BF16 beta and decay weights in a
separate projection with no split-K reduction.

Warm each intended specialization before CUDA graph capture. Device parity,
graph replay and speed need to be checked before enabling a serving caller.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    # Only splitting and metadata checks work without Triton. The shared
    # quantizer and both projection paths import Triton.
    triton = tl = None

__all__ = [
    "GdpFp8InProj",
    "split_in_proj_weight",
    "prepare_in_proj",
    "supported",
    "in_proj_fp8",
]

#: Nano TP1 physical shapes, the same ``_GEMV_SHAPES["in_proj"]`` contract the
#: GDP mixer checks its own geometry against: hidden 3072, 24 heads, 3
#: householder reflections, value_dim 1536, key_dim 3072, conv_dim 16896. The
#: packed row order is [z (1536), V_0..V_2 (4608), K_0..K_2 (9216), Q (3072),
#: w_beta_0..w_beta_2 (72), w_decay (24)] -- ``gdp_in_proj_blocks``' first four
#: blocks against its last two, gates last, so the bulk is one prefix and the
#: gates one suffix and no row block is split between the two GEMMs.
HIDDEN = 3072
IN_PROJ_ROWS = 18528
BULK_ROWS = 18432
GATE_ROWS = IN_PROJ_ROWS - BULK_ROWS  # 96 = (num_householder + 1) * num_heads

# The narrow GEMV accepts up to 16 rows. The wide trial stops at 64.
NARROW_MAX_ROWS = 16
MAX_ROWS = 64

#: Single-launch tile plan for the gate GEMV -- (BLOCK_N, BLOCK_K, SPLITS,
#: USE_DOT, W_KN, num_warps, num_stages) -- i.e. the plan Flash-Next pins for the
#: GDN ``in_proj_ba`` gate projection, ``w8a16_gemv._BY_SHAPE``'s
#: ``(2, False, 96, 2560)`` entry. K is the only thing that differs here (3072
#: instead of 2560), and it only changes the trip count: 6 k-blocks of 512
#: instead of 5, same tile, same smem.
#:
#: Passed in rather than left to ``_plan`` because the fallback split-Ks this
#: shape: at N = 96 the launch is 3 CTAs, so the planner buys occupancy by
#: splitting K and pays a partial store, a counter atomic and a fixup pass
#: inside the widest CTA's latency -- the trade the donor measured and rejected
#: for 96x2560. Pinned to 1, the gates never touch the shared split-K scratch.
GATE_CFG = (32, 512, 1, True, None, 4, 3)

#: Tile for the >16-row gate kernel. 96 rows and K = 3072 are both multiples of
#: it, so that kernel needs no column mask and no k mask at all.
GATE_BLOCK_M = 16
GATE_BLOCK_N = 32
GATE_BLOCK_K = 128
assert GATE_ROWS % GATE_BLOCK_N == 0 and HIDDEN % GATE_BLOCK_K == 0


class GdpFp8InProj(NamedTuple):
    """The three resident tensors of one prepared ``in_proj``, source-independent.

    ``weight`` is the FP8 bulk (``quantize_rowwise_fp8``'s own fresh storage),
    ``scale`` its one FP32 row scale per output row, ``gates`` a compact detached
    BF16 copy of the last 96 rows. Neither the BF16 weight they came from nor a
    view of it is reachable from here, so holding one of these does not pin the
    114 MB of BF16 backing through the whole load path.
    """

    weight: torch.Tensor  # [18432, 3072] float8_e4m3fn, k-contiguous
    scale: torch.Tensor  # [18432] float32
    gates: torch.Tensor  # [96, 3072] bfloat16, bit-for-bit, k-contiguous


def _strided(t: object) -> bool:
    """Reject sparse and nested tensors before reading shape or strides."""
    return isinstance(t, torch.Tensor) and t.layout is torch.strided and not t.is_nested


def split_in_proj_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(bulk view, gate copy) of a fully assembled [18528, 3072] BF16 ``in_proj``.

    The detached bulk view keeps the original storage alive until released
    after quantization. The gate copy owns only its 96 rows.
    """
    if not _strided(weight):
        raise ValueError(
            "GDP in_proj preparation needs a dense strided BF16 tensor, got "
            f"{type(weight).__name__} with layout {getattr(weight, 'layout', None)}"
        )
    weight = weight.detach()
    if (
        weight.dim() != 2
        or tuple(weight.shape) != (IN_PROJ_ROWS, HIDDEN)
        or weight.dtype is not torch.bfloat16
        or weight.stride() != (HIDDEN, 1)
    ):
        raise ValueError(
            "GDP in_proj preparation needs the whole assembled weight, contiguous "
            f"and BF16 as [18528, 3072]; got {tuple(weight.shape)} {weight.dtype} "
            f"strides {tuple(weight.stride())}"
        )
    return weight[:BULK_ROWS], weight[BULK_ROWS:].clone()


def prepare_in_proj(weight: torch.Tensor) -> GdpFp8InProj:
    """Quantize the bulk rows of a loaded ``in_proj`` and hold the gates in BF16.

    Call once per layer after all six components are in place and outside any
    CUDA graph capture (the FP8 buffers it returns must not come from a graph's
    private pool), on the device that will run it: a CUDA weight has to be on
    this thread's current device already, so the capture check is about that
    device's stream rather than some other device's. Only rows 0..18431 are
    quantized; the gate rows keep the checkpoint bits, because a beta/decay gate
    goes through the FP32 gate math and the recurrence, where one e4m3 rounding
    is a different decay, not a slightly off logit.
    """
    if weight.device.type == "cuda":
        if weight.device.index != torch.cuda.current_device():
            raise ValueError(
                "GDP in_proj preparation quantizes on this thread's current CUDA "
                f"device, cuda:{torch.cuda.current_device()}, and the weight is on "
                f"{weight.device}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare the GDP in_proj weight before capture, not in it"
            )
    bulk, gates = split_in_proj_weight(weight)
    from sglang.kernels.ops.gemm.sm120_online_fp8 import quantize_rowwise_fp8

    fp8, scale = quantize_rowwise_fp8(bulk)
    return GdpFp8InProj(fp8, scale, gates)


# Cache architecture refusals and successful preallocation. Never cache a
# capture-time refusal. The scratch and unit scale must outlive graph replay.
_DEVICE_READY: dict = {}


def _device_ready(device: torch.device) -> bool:
    # Current device is thread-local and can change after warmup.
    index = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.current_device() != index:
        return False
    ready = _DEVICE_READY.get(device)
    if ready is not None:
        return ready
    if torch.cuda.get_device_capability(index) != (12, 0):
        _DEVICE_READY[device] = False  # an architecture refusal is permanent
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    from sglang.srt.layers.quantization.w8a16_gemv import prealloc

    prealloc(device)
    _DEVICE_READY[device] = True
    return True


def _contract_ok(x: torch.Tensor, prepared: GdpFp8InProj) -> bool:
    """Check input geometry, layout, dtypes and colocation using metadata."""
    if not all(_strided(t) for t in (x, *prepared)):
        return False
    weight, scale, gates = prepared
    device = x.device
    return (
        len(x.shape) == 2
        and x.dtype is torch.bfloat16
        and x.shape[1] == HIDDEN
        and x.stride(0) == HIDDEN
        and x.stride(1) == 1
        # Row-major [M, 3072] exactly, not merely "columns contiguous": the donor
        # kernel, the wide patch and the local gate kernel all offset rows with
        # int32 arithmetic on the row stride, so 64 rows of stride 36,000,000 wrap
        # instead of declining. A CUDA-graph buffer sliced along its rows still
        # reports (3072, 1), which is the padded case that matters; a slice of a
        # wider buffer is refused and keeps the caller's linear.
        and 1 <= x.shape[0] <= MAX_ROWS
        and weight.device == device
        and scale.device == device
        and gates.device == device
        and weight.dtype is torch.float8_e4m3fn
        and tuple(weight.shape) == (BULK_ROWS, HIDDEN)
        and weight.stride(0) == HIDDEN
        and weight.stride(1) == 1
        and scale.dtype is torch.float32
        and tuple(scale.shape) == (BULK_ROWS,)
        and scale.is_contiguous()
        and gates.dtype is torch.bfloat16
        and tuple(gates.shape) == (GATE_ROWS, HIDDEN)
        and gates.stride(0) == HIDDEN
        and gates.stride(1) == 1
    )


def supported(x: torch.Tensor, prepared: GdpFp8InProj) -> bool:
    """Whether :func:`in_proj_fp8` may take this step.

    Every check is host-side and runs before either launch: none of them reads
    the GPU, copies anything or touches ``x``, and the layout of all four inputs
    is settled before any of them is asked for its shape or strides. Model
    identity and forward mode are the caller's, as they are for the BF16 GEMV
    comparison this exists to feed; what is checked here is that the two launches
    have their documented row-major inputs on this thread's current SM120 device.
    """
    if x.device.type != "cuda" or not _contract_ok(x, prepared):
        return False
    return _device_ready(x.device)


def in_proj_fp8(x: torch.Tensor, prepared: GdpFp8InProj) -> Optional[torch.Tensor]:
    """``x @ in_proj^T`` as [M, 18528] BF16, or ``None`` and the linear runs.

    ``x`` is the [M, 3072] BF16 hidden state, M in 1..64; ``prepared`` is what
    :func:`prepare_in_proj` returned for this layer. The activations are never
    quantized and never modified: both kernels read ``x`` as it stands, the bulk
    with FP32 accumulation and its per-output-row FP32 scale applied before the
    BF16 store, the gates in plain BF16.
    """
    if not supported(x, prepared):
        return None
    rows = x.shape[0]
    out = torch.empty((rows, IN_PROJ_ROWS), dtype=torch.bfloat16, device=x.device)
    # Views, not buffers: each launch gets its own columns and the whole stride
    # of the real output, which is this module's own 18528 -- bounded by MAX_ROWS
    # rows, so the int32 row offsets the kernels compute cannot wrap -- and
    # neither one writes a staging tensor that a later concatenation has to move.
    bulk = out[:, :BULK_ROWS]
    gates = out[:, BULK_ROWS:]
    if rows <= NARROW_MAX_ROWS:
        from sglang.srt.layers.quantization.w8a16_gemv import bf16_gemv, w8a16_gemv

        w8a16_gemv(x, prepared.weight, prepared.scale, out=bulk)
        bf16_gemv(x, prepared.gates, cfg=GATE_CFG, out=gates)
    else:
        from sglang.kernels.ops.gemm.hillclimb_wide_gemm import w8a16_gemv_wide

        # No table entry for this shape, so the wide patch picks its scratch-free
        # tile family; the tag is what it logs that choice under, once per shape.
        w8a16_gemv_wide(
            x,
            prepared.weight,
            prepared.scale,
            out=bulk,
            tag="gdp_in_proj_fp8",
        )
        _launch_wide_gates(x, prepared.gates, gates)
    return out


if tl is not None:

    @triton.jit
    def _wide_gate_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        M,
        K,
        stride_xm,
        stride_wn,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One M tile x one block of 32 gate rows, whole K reduction, no split.

        The BF16 case of ``hillclimb_wide_gemm._w8a16_mtile_kernel`` (that file is
        this fork's wide W8A16 patch over the donor GEMV, Apache-2.0), with the FP8
        weight and its per-row scale gone: the gate rows were never quantized, so
        the accumulator goes straight to BF16. Rows past ``M`` are load-masked to
        zero and store-masked off.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        x_rows = x_ptr + offs_m[:, None] * stride_xm
        w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + offs_k
            w = tl.load(w_rows + kk[None, :])
            xv = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
            acc += tl.dot(xv, tl.trans(w), out_dtype=tl.float32)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=m_mask[:, None],
        )


def _launch_wide_gates(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> None:
    """Launch :data:`_wide_gate_kernel` into ``out``, one launch, no scratch."""
    if triton is None:
        raise RuntimeError("the wide GDP gate GEMV needs triton")
    grid = (triton.cdiv(x.shape[0], GATE_BLOCK_M), GATE_ROWS // GATE_BLOCK_N)
    _wide_gate_kernel[grid](
        x,
        weight,
        out,
        x.shape[0],
        HIDDEN,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_M=GATE_BLOCK_M,
        BLOCK_N=GATE_BLOCK_N,
        BLOCK_K=GATE_BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
