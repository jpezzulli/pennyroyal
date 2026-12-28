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
"""Online-FP8 target output head for LeChonk (Mistral 5 Nano), SM120, opt-in.

Heretic/Nano scores its whole vocabulary through an untied BF16
``output.weight`` of ``[262144, 3072]``, which every sampled row reads in full
(1.50 GiB). Flash-Next already carries the same projection in the rowwise
weight-only FP8 representation of ``kernels/ops/gemm/sm120_online_fp8.py`` --
one FP32 scale per output row, BF16 activations, no activation quantization --
and this module reuses that quantizer for the LeChonk target, with the two
differences the LeChonk launch needs.

* **The target checkpoint weight stays where it is.** Flash-Next replaces the resident
  ``lm_head`` Parameter with the FP8 one. The LeChonk target cannot replace its
  full BF16 Parameter because unmapped draft sharing and the control path use it.
  With FR-Spec, the worker first selects ordered BF16 hot rows and the MTP draft
  packs those into its own FP8 Parameter. The target's full-head FP8 values and
  scales remain a derived, model-local, non-persistent buffer next to that
  untouched Parameter, and the non-opted path is untouched.
* **The logits are FP32, written once.** The LeChonk recipe runs
  ``--enable-fp32-lm-head``, under which the shared ``_compute_lm_head`` refuses
  a rowwise-FP8 head rather than round to BF16 and cast. The target's derived
  head is never FP8 *on its Parameter*, so that refusal is not what selects it;
  the FP32 result is carried by this module's own FP32 output allocation (Triton
  casts implicitly, so nothing at the store enforces it) and by requiring the
  flag at prepare.

The kernel is ``hillclimb_wide_gemm._w8a16_mtile_kernel`` (this fork's wide
W8A16 tile patch over the donor GEMV, ``aiueo52/sglang-rtxpro6000``
@5105985116eb00dea8e6138aabeb5363387cb9de, Apache-2.0) with the epilogue
widened: FP32 accumulator times FP32 row scale, stored to FP32. Its row buckets
are the output-head tiles that work measured, restated here for this shape and
width -- candidates, not Nano measurements; the SM120 sweep is owed. Nothing is
calibrated and nothing else is quantized: the FP8 rows come from the resident
BF16 rows, packed once when the target or selected draft head is finalized.

Selection is one key of the launch's existing ``--json-model-override-args``
map (see :data:`OVERRIDE_KEY`), read once per model construction, and the
launch-level gate (approved full/TP2-local geometry and topology, FP32 logits,
the paired-MXFP8 configuration, exact SM120) is
``Mistral5ForCausalLM._fp8_lm_head_refusal`` in
the model file: an explicit request that cannot run raises at weight
finalization instead of serving the control. Per-call misses are individual and
quiet -- no buffer, a bias, a LoRA-wrapped head, more rows than
:data:`MAX_ROWS`, a non-row-major activation -- and the target caller keeps the
standard operator it uses today (the mapped MTP caller chunks instead). Device
parity, graph replay and
acceptance-rate quality remain to be measured on hardware; the CPU checks cover
the request parse, the screens and the launch plan.
"""

from __future__ import annotations

import json
import logging
from typing import Any, NamedTuple, Optional

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError:  # pragma: no cover
    # Only the request parse and the screens work without Triton; a launch of
    # the FP8 path needs it, and without it ``supported`` declines.
    triton = tl = None

logger = logging.getLogger(__name__)

__all__ = [
    "Mistral5Fp8Head",
    "OVERRIDE_KEY",
    "PREPARED_ATTR",
    "APPROVED_HEAD_SHAPE",
    "parse_fp8_lm_head_override",
    "fp8_lm_head_requested",
    "source_weight_ok",
    "prepare_lm_head",
    "refresh_lm_head",
    "supported",
    "lm_head_fp32_logits",
]

#: The one model-override key this path reads, in the same map that already
#: carries ``language_model_only``, ``pennyroyal_dsa_indexer`` and
#: ``pennyroyal_moe_prefill``. It is read off the *launch record*, never off a
#: checkpoint field, so a ``params.json`` that happens to mention the name
#: cannot turn on a kernel nobody priced for it.
OVERRIDE_KEY = "pennyroyal_fp8_lm_head"

#: Where :func:`prepare_lm_head`'s result lives on the ``lm_head`` module: a
#: plain attribute, so the derived buffer is neither a Parameter nor a buffer.
#: It is therefore absent from ``state_dict``, from ``named_parameters()`` (the
#: loader's coverage report stays honest about what the checkpoint filled) and
#: from the graph-visible storage manifest, which walks the two registries.
PREPARED_ATTR = "_mistral5_fp8_head"

#: Per-call row ceiling of the Nano FP8 kernel. The target falls back to its
#: standard operator above it; the mapped MTP processor chunks through this same
#: kernel so its normal FP32 path has no new batch-width restriction.
MAX_ROWS = 64

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) per row bucket, taken from
# the output-head entries the Flash-Next work measured (16/32 rows at BLOCK_N 32
# as ``sm120_online_fp8._rowwise_fp8_gemv_kernel`` pads them, 64 rows as
# hillclimb's ``("tile", 64, 128, 128, 8, 3)`` entry). Restated for this shape at
# this width, so they are candidates, not Nano measurements: the SM120 sweep is
# still owed. Each bucket covers its whole row range in one M tile, so the grid
# is one CTA per ``(M tile, N block)`` with no split-K, no scratch to prealloc
# and no stream hazard for the routed side stream.
_TILES = ((16, 32, 128, 4, 4), (32, 32, 128, 4, 4), (64, 128, 128, 8, 3))

#: The original untied Nano target output projection, ``[262144, 3072]``.
#: TP1 packs that full shape; matched TP2 packs each rank's ``[131072, 3072]``
#: half. This is a guard on what was priced, not a capacity of the kernel (which
#: takes any ``[N, K]``), enforced by the model file's
#: :meth:`Mistral5ForCausalLM._fp8_lm_head_refusal` together with the TP1/TP2
#: topology, the FP32-logit flag and the paired-MXFP8 configuration.
APPROVED_HEAD_SHAPE = (262144, 3072)


def _tile(rows: int) -> tuple[int, int, int, int, int]:
    return _TILES[0] if rows <= 16 else (_TILES[1] if rows <= 32 else _TILES[2])


class Mistral5Fp8Head(NamedTuple):
    """The two resident tensors of one derived head, source-independent.

    ``weight`` is ``quantize_rowwise_fp8``'s own fresh storage and ``scale`` its
    FP32 row scale; neither the BF16 Parameter they came from nor a view of it
    is reachable from here, so holding this does not pin 1.50 GiB of BF16
    backing through the whole serve path.
    """

    weight: torch.Tensor  # [N, K] float8_e4m3fn, k-contiguous
    scale: torch.Tensor  # [N] float32, contiguous


def parse_fp8_lm_head_override(raw: Any) -> bool:
    """The target-head request inside the launch record's model-override bag.

    Of the bag -- a JSON string on the record, or the object a bag override
    carries -- only :data:`OVERRIDE_KEY` is read, and only the two Boolean
    values are honoured: no key (or a null value, which is how this config
    layer spells "not supplied") is the BF16 control, and anything else the
    operator put there raises rather than silently becoming the control on a
    knob they named on purpose.
    """
    if raw is None:
        return False
    if isinstance(raw, str):
        try:
            bag = json.loads(raw)
        except ValueError as err:
            raise ValueError(
                f"json_model_override_args={raw!r} is not a JSON object ({err}), "
                f"so the {OVERRIDE_KEY} request cannot be read."
            ) from err
    else:
        bag = raw
    if not isinstance(bag, dict):
        raise ValueError(
            f"json_model_override_args={raw!r} is not a JSON object, so the "
            f"{OVERRIDE_KEY} request cannot be read."
        )
    value = bag.get(OVERRIDE_KEY)
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"json_model_override_args[{OVERRIDE_KEY}]={value!r} is not a Boolean; "
        "the only values are true (the SM120 FP8 target output head) and false "
        "(the BF16 control this launch runs today)."
    )


def fp8_lm_head_requested() -> bool:
    """Whether THIS launch asked for the FP8 target output head.

    ``resolution_result`` is the sanctioned read of a resolved launch field --
    it answers with a declaration when a resolver declared one and with what
    the caller supplied otherwise -- and the resolved bag is what
    ``ModelConfig.model_override_args`` holds, so the recipe, a resolver and a
    direct ``--json-model-override-args`` cannot disagree about the request. A
    record that was never published (a tool that builds the model without a
    server config) is the control, exactly as for the expert-prefill key.
    """
    from sglang.srt.arg_groups.overrides import resolution_result
    from sglang.srt.runtime_context import get_server_args

    try:
        server_args = get_server_args()
    except ValueError:  # "Global server args is not set yet!"
        return False
    return parse_fp8_lm_head_override(
        resolution_result(server_args, "json_model_override_args", "{}")
    )


def _strided(t: object) -> bool:
    """Reject sparse and nested tensors before reading shape or strides."""
    return isinstance(t, torch.Tensor) and t.layout is torch.strided and not t.is_nested


def source_weight_ok(weight: torch.Tensor) -> bool:
    """Whether :func:`prepare_lm_head` may take this source weight at all.

    The dense strided / non-nested / BF16 / 2-D / row-major / CUDA screen the
    quantizer and the launch need, run on the ACTUAL resident Parameter before
    any quantizing is attempted, so a run in another dtype (``--dtype
    float16``), a not-yet-materialized (meta) head and a transposed or sliced
    source all decline to the untouched BF16 path instead of hitting the
    quantizer's own TypeError at finalization. What passes this and then fails
    inside the quantizer is a real error and stays visible.
    """
    return (
        _strided(weight)
        and weight.dtype is torch.bfloat16
        and weight.dim() == 2
        and weight.device.type == "cuda"
        and weight.is_contiguous()
        and weight.shape[0] > 0
        and weight.shape[1] > 0
    )


def prepare_lm_head(weight: torch.Tensor) -> Mistral5Fp8Head:
    """Quantize the whole resident head; call once per load, outside any capture.

    The FP8 buffers must not come from a graph's private pool, and a CUDA weight
    has to be on this thread's current device already, so the capture check is
    about that device's stream rather than some other device's. The target call
    quantizes every resident row; the mapped MTP call quantizes its already-
    selected hot rows through this same routine.
    """
    if weight.device.type == "cuda":
        if weight.device.index is not None and (
            weight.device.index != torch.cuda.current_device()
        ):
            raise ValueError(
                "Mistral 5 FP8 head preparation quantizes on this thread's current "
                f"CUDA device, cuda:{torch.cuda.current_device()}, and the weight is "
                f"on {weight.device}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare the Mistral 5 FP8 head before capture, not in it"
            )
    from sglang.kernels.ops.gemm.sm120_online_fp8 import quantize_rowwise_fp8

    fp8, scale = quantize_rowwise_fp8(weight.detach())
    return Mistral5Fp8Head(fp8, scale)


def refresh_lm_head(
    existing: Optional[Mistral5Fp8Head], weight: torch.Tensor
) -> Mistral5Fp8Head:
    """Re-quantize into the resident buffers, keeping the addresses graphs hold.

    Weight finalization runs more than once per boot (the checkpoint load, an
    explicit post-load pass, and -- under the startup weight-load overlap --
    the capture-safe pass on sentinel values before the real commit), and CUDA
    graphs that replay an FP8 dispatch captured the addresses of the FIRST
    prepared buffers. A same-device re-finalize therefore quantizes fresh and
    ``copy__`` s into the existing cache rather than reallocating it; the
    transient duplicate is the quantizer's own allocation. A head that moved to
    another device gets new storage, which no captured graph can be holding.
    """
    fresh = prepare_lm_head(weight)
    if existing is None or existing.weight.device != fresh.weight.device:
        return fresh
    existing.weight.copy_(fresh.weight)
    existing.scale.copy_(fresh.scale)
    return existing


def supported(x: torch.Tensor, prepared: Mistral5Fp8Head) -> bool:
    """Whether :func:`lm_head_fp32_logits` may take this step.

    Every check is host-side and runs before the launch: none of them reads the
    GPU, copies anything or touches ``x``. Model identity, forward mode, the
    LoRA precedence and the absence of a bias are the caller's, as they are for
    every other route of this model; what is checked here is that the launch has
    its documented row-major BF16 activation, its k-contiguous FP8 weight and
    matching FP32 row scale on one device, within the row count the plan covers.
    """
    if triton is None or x.device.type != "cuda" or x.dim() != 2 or not _strided(x):
        return False
    weight, scale = prepared
    hidden = x.shape[1]
    return (
        1 <= x.shape[0] <= MAX_ROWS
        and x.dtype is torch.bfloat16
        # Row-major [M, K] exactly, not merely "columns contiguous": the kernel
        # offsets rows with int32 arithmetic on the row stride, so a slice of a
        # wider buffer is refused and keeps the caller's operator.
        and x.stride() == (hidden, 1)
        and weight.device == x.device
        and scale.device == x.device
        and weight.dtype is torch.float8_e4m3fn
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.shape[1] == hidden
        and scale.dtype is torch.float32
        and scale.dim() == 1
        and scale.is_contiguous()
        and scale.shape[0] == weight.shape[0]
    )


def lm_head_fp32_logits(
    x: torch.Tensor, prepared: Optional[Mistral5Fp8Head]
) -> Optional[torch.Tensor]:
    """``(x @ weight^T) * scale`` as FP32 [M, N], or ``None``: the linear runs.

    ``x`` is the [M, K] BF16 hidden state of the rows being scored, M in
    1..:data:`MAX_ROWS`; ``prepared`` is what :func:`prepare_lm_head` returned
    for this head. The activations are never quantized and never modified, the
    accumulator is FP32, the per-row FP32 scale is applied in FP32, and the
    store is FP32, so there is no BF16 rounding to cast back out of.
    """
    if prepared is None or not supported(x, prepared):
        return None
    weight, scale = prepared
    rows, hidden = x.shape
    vocab = weight.shape[0]
    out = torch.empty((rows, vocab), dtype=torch.float32, device=x.device)
    block_m, block_n, block_k, warps, stages = _tile(rows)
    _w8a16_fp32_kernel[(triton.cdiv(rows, block_m), triton.cdiv(vocab, block_n))](
        x,
        weight,
        scale,
        out,
        rows,
        vocab,
        hidden,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        EVEN_K=hidden % block_k == 0,
        num_warps=warps,
        num_stages=stages,
    )
    return out


if tl is not None:

    @triton.jit
    def _w8a16_fp32_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_wn,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """One M tile x one block of N rows, whole K reduction, FP32 store.

        ``hillclimb_wide_gemm._w8a16_mtile_kernel`` (Apache-2.0, see the module
        docstring for the donor chain) with the epilogue widened: FP8 e4m3
        weights convert to BF16 operands exactly (four mantissa bits fit), the
        accumulator and the row-scale multiply stay FP32, and the store is FP32
        because ``y_ptr`` is the FP32 output this module allocates -- Triton
        would silently cast a narrower pointer's dtype, so the FP32 logits are
        carried by that allocation and by ``supported``'s BF16 activation, not
        by a compile-time guarantee.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < N
        # int64: the head is 262,144 rows of K, and the last row starts at
        # 804,905,216 elements, where a wider vocabulary would wrap int32.
        rows = tl.minimum(offs_n, N - 1)
        w_rows = w_ptr + rows.to(tl.int64)[:, None] * stride_wn
        x_rows = x_ptr + offs_m[:, None] * stride_xm
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + offs_k
            if EVEN_K:
                w = tl.load(w_rows + kk[None, :])
                x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
            else:
                k_mask = kk < K
                w = tl.load(w_rows + kk[None, :], mask=k_mask[None, :], other=0.0)
                x = tl.load(
                    x_rows + kk[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
            acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)), out_dtype=tl.float32)
        scale = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc * scale[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
        )
