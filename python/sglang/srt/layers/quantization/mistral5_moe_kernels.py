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
"""Triton kernels for the Mistral 5 ("NemoChonk") packed-MXFP4 experts and
paired-MXFP8 dense linears.

Kept in its own module so that merely *discovering* the quantization
registry (every boot, including QFN) never imports triton or defines any
Nano kernel: ``mistral5_quant`` imports this file lazily, once, the first
time a Nano kernel actually runs.

Grouped-expert port pattern from 05yuki/sglang-pr@eb21c3d (PR 59277,
``modelopt_quant.Mxfp4NonGatedMoEMethod``) extended to m-blocked grouped
GEMMs (no M<=8 ceiling; full prefill and M=24,28 decode alike); the
per-tile E2M1/UE8M0 decode matches the OCP MX spec and the
mistralai/vllM ``mistral_large5`` reference math: FP32 accumulator ->
``c * tanh(pre / c)`` in FP32 -> BF16 round -> squared ReLU -> BF16 store.

Every MX value (E2M1 {0,+-0.5,+-1,+-1.5,+-2,+-3,+-4,+-6}, E4M3, UE8M0
powers of two) is exact in FP32/BF16, products are exact in FP32, and
accumulation is FP32, so these kernels compute the MX reference, not an
approximation of it.

The grouped prefill kernels take a ``BF16_DOT`` constexpr. ``False`` is the
FP32-operand control shipped before. ``True`` casts the dequantized weight
tile to BF16 -- no value scan needed: an E2M1 x UE8M0 product has a
significand of 1 or 1.5, so no finite FP32 weight lands in BF16's overflow
window and the cast is bit-exact, or inf for both paths, across the whole
UE8M0 byte domain (all 256 bytes x 16 payloads checked in
``test_mistral5_grouped_prefill``) -- and feeds the full-rate BF16 tensor
core with the same FP32 accumulator and the same epilogue. The one edge the
CPU proof cannot pin is the tensor core's BF16-subnormal handling at scale
bytes 0/1 (weights there are BF16 subnormals: kept exactly or flushed, never
rounded wrong -- the device probe measures which; the checkpoint's observed
range [61, 125] contains no such byte, and the FP32 control keeps those
operands in any case). Operand values are then bit-exact on both paths; only
the FP32 accumulation order inside
the dot can differ. No universal ulp bound is claimed for a reduction;
``test_mistral5_grouped_prefill`` measures the combined error against the
torch oracle and the FP32 control on its named shapes and row bands. The
launcher gate (``nano_gemv_decode_step`` proof of an ordinary EXTEND plus
Nano's exact geometry and BF16 activations) keeps every other shape on the
control. The unpack-to-BF16-operand pattern is the one the adapted Strata
SM120 decode kernels already use for the same reason
(``mistral5_nano_mxfp4_gemv.cuh``, ``dot8_e2m1_bf16``: "all E2M1 values are
exact there"); this is that pattern moved onto ``tl.dot``.
"""

import triton
import triton.language as tl


@triton.jit
def _e2m1_f32(nib):
    # Exact OCP E2M1 decode: bits are [sign | e e | m].
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    mag = nib & 7
    exp = mag >> 1
    mant = (mag & 1).to(tl.float32)
    base = tl.where(exp == 1, 1.0, tl.where(exp == 2, 2.0, 4.0))
    val = tl.where(exp == 0, mant * 0.5, (1.0 + mant * 0.5) * base)
    return val * sign


@triton.jit
def _ue8m0_f32(s_u8):
    # Dense paired-scale decode: byte 0 is the intentional zero-block
    # sentinel (payload is 0 too, so the product is 0 either way).
    return (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _ue8m0_expert_f32(s_u8):
    """OCP e8m0 decode for PACKED MXFP4 expert scales: byte 0 -> 2^-127
    (fp32 denormal, exact), bytes 1..254 -> 2^(b-127) exact, byte 255 ->
    NaN. The checkpoint scan (Heretic, 28,672 expert scale tensors) shows
    bytes only in [61, 125], so this costs nothing on real data and keeps
    the spec endpoints honest without a hot-path validation pass."""
    b = s_u8.to(tl.int32) & 0xFF
    val = (b << 23).to(tl.float32, bitcast=True)
    # 2^-127: bitcast gives +0 at byte 0; multiply the +0 by ldexp-style
    # constant instead.
    val = tl.where(b == 0, 5.877471754111438e-39, val)
    return tl.where(b == 255, float("nan"), val)


@triton.jit
def _m5_dequant_fp4_tile(
    W_ptr,
    S_ptr,
    expert,
    offs_n,
    offs_k,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
):
    """Load a [BLOCK_N, BLOCK_K] packed E2M1 tile, unpack both nibbles
    (low nibble = even element, OCP layout), scale by the exact UE8M0
    block-32 multiplier and return FP32 values exact to the last bit."""
    wb = tl.load(
        W_ptr
        + expert * stride_we
        + offs_n[:, None] * stride_wn
        + (offs_k[None, :] >> 1)
    )
    nib = tl.where((offs_k & 1)[None, :] == 0, wb & 0x0F, (wb >> 4) & 0x0F)
    return _e2m1_f32(nib.to(tl.int32)) * _ue8m0_expert_f32(
        tl.load(
            S_ptr
            + expert * stride_se
            + offs_n[:, None] * stride_sn
            + (offs_k[None, :] // 32)
        )
    )


@triton.jit
def _m5_fc1_kernel(
    X_ptr,
    W_ptr,
    S_ptr,
    OUT_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_pairs,
    num_experts,
    stride_xm,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_om,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BF16_DOT: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= num_padded:
        return
    offs_id = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_token = tl.load(sorted_ids_ptr + offs_id)
    row_ok = offs_token < num_pairs
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # moe_align_block_size buckets invalid (-1) routes into a reserved
    # expert id `num_experts`; they must never read the bank and must write
    # zeros so the FC2 intermediate is fully initialized.
    raw_expert = tl.load(expert_ids_ptr + pid_m)
    expert_ok = (raw_expert >= 0) & (raw_expert < num_experts)
    if not expert_ok:
        tl.store(
            OUT_ptr + offs_token[:, None].to(tl.int64) * stride_om + offs_n[None, :],
            tl.zeros((BLOCK_M, BLOCK_N), dtype=OUT_ptr.dtype.element_ty),
            mask=row_ok[:, None],
        )
        return
    expert = raw_expert
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for koff in tl.range(0, K, BLOCK_K):
        offs_k = koff + tl.arange(0, BLOCK_K)
        # X rows are indexed by token (each token feeds TOP_K experts).
        tok = tl.where(row_ok, offs_token // TOP_K, 0)
        x = tl.load(
            X_ptr + tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        w = _m5_dequant_fp4_tile(
            W_ptr,
            S_ptr,
            expert,
            offs_n,
            offs_k,
            stride_we,
            stride_wn,
            stride_se,
            stride_sn,
        )
        if BF16_DOT:
            # X is BF16 in memory (gate); the weight cast is exact on the
            # whole E2M1 x UE8M0 grid; FP32 accumulator, clamp/round/square
            # order and every store boundary are unchanged.
            acc = tl.dot(x, w.to(tl.bfloat16).T, acc)
        else:
            acc = tl.dot(x.to(tl.float32), w.T, acc)
    if CLAMP > 0.0:
        u = acc / CLAMP
        # Stable FP32 tanh: the exp quotient (e^{2u}-1)/(e^{2u}+1) cancels
        # catastrophically for |u| < ~1e-3 (e.g. acc=2^-22 clamps to 0.0
        # against the true 2^-22, losing the whole 2^-44 squared output),
        # so below |u| = 0.05 use the odd Taylor branch instead: the
        # dropped x^7 term is < 1e-9 relative at that radius, far below
        # fp32 rounding -- and both branches stay inside the interpreter
        # (tl.extra.libdevice.tanh is not available there; see the test's
        # documented interpreter caveats). +-20 guards the exp overflow
        # path (< 1e-17 distortion of tanh).
        au = tl.abs(u)
        u2 = u * u
        series = u - (u2 * u) * (1.0 / 3.0) + (u2 * u2 * u) * (2.0 / 15.0)
        e2t = tl.exp(2.0 * tl.minimum(tl.maximum(u, -20.0), 20.0))
        quot = (e2t - 1.0) / (e2t + 1.0)
        t = CLAMP * tl.where(au < 0.05, series, quot)
        # The pre-activation is NOT rounded to BF16 before the clamp: the
        # reference sequence is FP32 acc -> FP32 tanh -> BF16 round ->
        # squared ReLU -> BF16 store.
        t = t.to(OUT_ptr.dtype.element_ty).to(tl.float32)
        acc = tl.maximum(t, 0.0)
        acc = acc * acc
    tl.store(
        OUT_ptr + offs_token[:, None].to(tl.int64) * stride_om + offs_n[None, :],
        acc.to(OUT_ptr.dtype.element_ty),
        mask=row_ok[:, None],
    )


@triton.jit
def _m5_fc2_kernel(
    A_ptr,
    W_ptr,
    S_ptr,
    WTS_ptr,
    OUT_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_pairs,
    num_experts,
    stride_ae,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_om,
    K: tl.constexpr,
    SCALE_MUL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BF16_DOT: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_M >= num_padded:
        return
    offs_id = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_token = tl.load(sorted_ids_ptr + offs_id)
    row_ok = offs_token < num_pairs
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    raw_expert = tl.load(expert_ids_ptr + pid_m)
    expert_ok = (raw_expert >= 0) & (raw_expert < num_experts)
    if not expert_ok:
        # Zero the (possibly real) pair rows so the fp32 combine buffer is
        # initialized and invalid routes contribute nothing.
        tl.store(
            OUT_ptr + offs_token[:, None].to(tl.int64) * stride_om + offs_n[None, :],
            tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
            mask=row_ok[:, None],
        )
        return
    expert = raw_expert
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for koff in tl.range(0, K, BLOCK_K):
        offs_k = koff + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr
            + tl.where(row_ok, offs_token, 0)[:, None].to(tl.int64) * stride_ae
            + offs_k[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        w = _m5_dequant_fp4_tile(
            W_ptr,
            S_ptr,
            expert,
            offs_n,
            offs_k,
            stride_we,
            stride_wn,
            stride_se,
            stride_sn,
        )
        if BF16_DOT:
            # A is the FC1 output in x.dtype (BF16 under the gate); the
            # weight cast is exact; the FP32 combine and the router
            # weights stay exactly as shipped.
            acc = tl.dot(a, w.to(tl.bfloat16).T, acc)
        else:
            acc = tl.dot(a.to(tl.float32), w.T, acc)
    rw = tl.load(WTS_ptr + offs_token, mask=row_ok, other=0.0).to(tl.float32)
    acc = acc * (rw * SCALE_MUL)[:, None]
    tl.store(
        OUT_ptr + offs_token[:, None].to(tl.int64) * stride_om + offs_n[None, :],
        acc,
        mask=row_ok[:, None],
    )


@triton.jit
def _m5_act_quant_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    stride_xm,
    stride_qm,
    BG: tl.constexpr,
    SF_SWIZZLE: tl.constexpr = False,
):
    # Q is written into an explicitly row-major (K-contiguous) buffer; the
    # launcher must not hand us an empty_like of a transposed activation.
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_g = pid_g * BG + tl.arange(0, BG)
    g_ok = offs_g < GROUPS
    offs = pid_m * stride_xm + offs_g[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X_ptr + offs, mask=g_ok[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    s = amax / 448.0
    bits = s.to(tl.int32, bitcast=True)
    biased = (bits >> 23) & 0xFF
    exp = tl.where(((bits & 0x7FFFFF) != 0) & (biased > 0), biased + 1, biased)
    exp = tl.where(exp < 1, 1, tl.where(exp > 254, 254, exp))
    exp = tl.where(amax > 0, exp, 127)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    q = x / scale[:, None]
    tl.store(
        Q_ptr + pid_m * stride_qm + offs_g[:, None] * 32 + tl.arange(0, 32)[None, :],
        q.to(Q_ptr.dtype.element_ty),
        mask=g_ok[:, None],
    )
    if SF_SWIZZLE:
        # FlashInfer's 128x4 scale layout for mm_mxfp8(backend="b12x"): the
        # [R, GROUPS] grid re-laid by
        # ((r // 128) * (GROUPS // 4) + g // 4) * 512 + (r % 32) * 16
        # + ((r % 128) // 32) * 4 + g % 4, identical to
        # mxfp8_scale_swizzle_128x4 (which the unit tests check the kernel
        # against). Needs GROUPS % 4 == 0, i.e. K % 128 == 0 -- already a b12x
        # gate condition -- so no column padding happens here.
        tile = (pid_m // 128) * (GROUPS // 4) + offs_g // 4
        soff = tile * 512 + (pid_m % 32) * 16 + ((pid_m % 128) // 32) * 4 + offs_g % 4
        tl.store(S_ptr + soff, exp.to(tl.uint8), mask=g_ok)
    else:
        tl.store(S_ptr + pid_m * GROUPS + offs_g, exp.to(tl.uint8), mask=g_ok)


@triton.jit
def _m5_mxfp8_gemm_kernel(
    A_ptr,
    AS_ptr,
    B_ptr,
    BS_ptr,
    O_ptr,
    M,
    N,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    stride_am,
    stride_bn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for koff in tl.range(0, K, BLOCK_K):
        offs_k = koff + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=offs_m[:, None] < M,
            other=0.0,
        ).to(tl.float32)
        asx = tl.load(
            AS_ptr + offs_m[:, None] * GROUPS + (offs_k[None, :] // 32),
            mask=offs_m[:, None] < M,
            other=0,
        )
        # Exact MX emulation: e4m3 payload and UE8M0 power-of-two scales are
        # exact in FP32 and FP32 multiplication by a power of two is a
        # relabeling; the FP32 dot therefore equals the MXFP8 GEMM.
        a = a * _ue8m0_f32(asx)
        b = tl.load(
            B_ptr + offs_n[:, None] * stride_bn + offs_k[None, :],
            mask=offs_n[:, None] < N,
            other=0.0,
        ).to(tl.float32)
        bsx = tl.load(
            BS_ptr + offs_n[:, None] * GROUPS + (offs_k[None, :] // 32),
            mask=offs_n[:, None] < N,
            other=0,
        )
        b = b * _ue8m0_f32(bsx)
        acc = tl.dot(a, b.T, acc)
    tl.store(
        O_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(O_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )
