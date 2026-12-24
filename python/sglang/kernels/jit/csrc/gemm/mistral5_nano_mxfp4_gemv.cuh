// Mistral 5 Nano ("LeChonk") packed-MXFP4 routed-expert decode fast path for
// SM120: the M=1..128, top-10, TP1 case, run directly on the native resident
// expert banks (U8 E2M1 + U8 UE8M0 block-32 scales, non-gated). M is physical
// rows, not serving slots: rows past the 1/2 baseline arrive only with the
// caller's host-side proof of a live ordinary-decode or target-verify step, so
// this entry point never decides for itself which batch it was handed.
//
// Provenance: the register E2M1 decode, its 32-weight block dot, the
// evict-first weight load and the two expert kernels below are adapted from
// Strata and carry the donor's MIT notice verbatim (reproduced further down;
// it must travel with any copy of this file). Everything else in this file --
// the launcher and its validation, the resident-bank indexing, the invalid
// route handling, the UE8M0 endpoint decode, the ordered combine and the fixed
// Nano tiling -- is this tree's own code, Apache-2.0 like the rest of it. The
// modification list below names each change made to the donor code.
//
// ---------------------------------------------------------------------------
// Adapted from Strata (MIT):
//   https://github.com/RubenTorney/Strata/blob/d50d1cb290b4fb4a21dc987c75245852d7915d4f/engine/src/nemochonk/nc_kernels.cu
//   by Niko1221 and the Strata contributors; ported/adapted by RubenTorney.
// Donor pieces used: the register-only E2M1 decode and its 32-weight block dot
// (`dot8_mxfp4_2x_bf16x8` / `dot32_mxfp4_bf16` and the `nc_prmt_u32` /
// `nc_ld_cs_u4` / `nc_fadd_rn` / `nc_fmul_rn` helpers near line 136 and 4165),
// and the small-M batched W1/W2 kernels with ordered slot partials
// (`k_mxfp4_w1_act_batched`, `k_mxfp4_w2_accum_batched`,
// `k_moe_slot_reduce_add`, lines 4220-4351). Copyright + permission notice:
//
//   MIT License
//
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// Our modifications (all of them material, none of them optional):
//   * Resident banks, not pointer plans. The donor takes device arrays of
//     per-task W1/W2/scale base pointers (`w1_ptrs[task_i]`), which a host has
//     to build from the routing every step. We index the contiguous
//     [E, N, K/2] checkpoint banks with the device `topk_ids` tensor inside
//     the kernel, so there is no host plan, no per-token H2D copy, no CPU
//     routing and nothing to go stale on CUDA graph replay.
//   * Invalid routes. Any id outside [0, E) (e.g. the -1 of EP/DP padding)
//     must contribute exactly zero without ever addressing a bank; the donor
//     trusts its task list. Both kernels still fully overwrite their scratch
//     for invalid pairs (zero inter row, zero slot partial).
//   * UE8M0 endpoints. The donor decodes scale bytes 0 and 255 to 0.0; our
//     production contract (`ue8m0_packed_to_f32`, and the Triton kernels in
//     mistral5_moe_kernels.py) is the OCP one: byte 0 -> 2^-127, bytes 1..254
//     -> 2^(b-127), byte 255 -> NaN. See `ue8m0_expert_f32` below.
//   * Fixed shapes. The fast path exists only for Nano's exact 512 experts x
//     latent 768 x intermediate 4096 x top-10, so the tilings are static and
//     divide exactly: no `row < inter_dim` tails, no per-block bounds test,
//     strides fold into immediates.
//   * Combine. We keep SGLang's existing per-slot combine contract instead of
//     the donor's `latent_accum` + `k_moe_slot_reduce_add` (which adds into a
//     caller-owned accumulator and is reached through a task->slot indirection
//     we do not need, slot == task here). Still no atomics, still an ordered
//     FP32 sum over slots, still one BF16 round.
//   * Routing weights / clamp / routed scale arrive as launch arguments and
//     are applied exactly where the bundled Triton kernels apply them, so the
//     fast path and the grouped path stay the same function of the checkpoint.
// ---------------------------------------------------------------------------
#pragma once

#include <sgl_kernel/tensor.h>  // TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // RuntimeCheck

#include <sgl_kernel/utils.cuh>  // LaunchKernel, bf16_t

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace m5nano {

// One CTA tile is always 128 threads: W1 = 16 rows x 8 lanes (one exact
// 128B cache line per row-step), W2 = 4 rows x 32 lanes (512B coalesced).
constexpr uint32_t kThreads = 128;
constexpr uint32_t kLanesPerRowW1 = 8;
constexpr uint32_t kRowsPerBlockW1 = kThreads / kLanesPerRowW1;
constexpr uint32_t kLanesPerRowW2 = 32;
constexpr uint32_t kRowsPerBlockW2 = kThreads / kLanesPerRowW2;
constexpr uint32_t kCombineThreads = 256;

/// Branchless 3-instruction E2M1 -> 2*|E2M1| BF16 pair LUT (donor
/// `nc_prmt_u32`; no constant-memory load to serialize on).
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t v;
  asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
  return v;
}

__device__ __forceinline__ float fadd_rn(float a, float b) {
  return __fadd_rn(a, b);
}

__device__ __forceinline__ float fmul_rn(float a, float b) {
  return __fmul_rn(a, b);
}

/// Evict-first weight load (donor `nc_ld_cs_u4`, which spells the same thing
/// as `ld.global.cs.v4.u32`): the expert bank is streamed once per token, so
/// it must not push the activations and the other banks out of L2.
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* src) {
  return __ldcs(src);
}

/// OCP UE8M0 -> FP32 for PACKED MXFP4 expert scales: b in [1,254] -> 2^(b-127)
/// exactly, b == 0 -> 2^-127 (exact FP32 denormal), b == 255 -> NaN, matching
/// `ue8m0_packed_to_f32` and `_ue8m0_expert_f32`. The donor's `d_e8m0_to_f32`
/// decodes both endpoints to 0.0 instead, which silently mis-scales (and
/// silently zeroes) the spec endpoints. Real Nano scale bytes are in
/// [61, 125], so this costs nothing on the checkpoint.
__device__ __forceinline__ float ue8m0_expert_f32(uint32_t b) {
  const float pow2 = __uint_as_float(b << 23);
  const float denormal = (b == 0) ? __uint_as_float(0x00400000u) : pow2;  // 2^-127
  return (b == 255) ? __uint_as_float(0x7FC00000u) : denormal;            // quiet NaN
}

/// 8 packed E2M1 nibbles (one uint32) against 8 BF16 activations (one uint4),
/// FP32 accumulator, low nibble = even element. Donor
/// `dot8_mxfp4_2x_bf16x8`, unchanged except for the names: the LUT yields
/// 2*|value| in BF16 (all E2M1 values are exact there) and the caller folds
/// the 0.5 back into the block scale, so every product is exact in FP32.
__device__ __forceinline__ float dot8_e2m1_bf16(uint32_t packed, uint4 xv) {
  float s = 0.0f;
  const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t n = packed >> (16 * j);
    const uint32_t k = n & 0x7777u;
    const uint32_t lo = prmt_b32(0x40008000u, 0x4000c080u, k);
    uint32_t hi = prmt_b32(0x40403f00u, 0x41414040u, k);
    const uint32_t sign = prmt_b32(0x80808080u, 0x80808080u, n);
    hi |= (sign << 1) & 0x80808080u;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t p = __byte_perm(lo, hi, u ? 0x7362u : 0x5140u);
      const uint32_t b = xw[2 * j + u];
      s = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), s);
      s = fmaf(__uint_as_float(p & 0xffff0000u), __uint_as_float(b & 0xffff0000u), s);
    }
  }
  return s;
}

/// One UE8M0 block (32 weights = 16 packed bytes = 16B, 32 BF16 = 4x16B).
/// Donor `dot32_mxfp4_bf16`; `sc_half` is 0.5 * the block scale (see above),
/// applied once to the block sum, which is exact for a power-of-two scale.
__device__ __forceinline__ float dot32_block(uint4 wv, float sc_half, const uint4* xb4) {
  float b = dot8_e2m1_bf16(wv.x, __ldg(xb4 + 0));
  b = fadd_rn(b, dot8_e2m1_bf16(wv.y, __ldg(xb4 + 1)));
  b = fadd_rn(b, dot8_e2m1_bf16(wv.z, __ldg(xb4 + 2)));
  b = fadd_rn(b, dot8_e2m1_bf16(wv.w, __ldg(xb4 + 3)));
  return fmul_rn(b, sc_half);
}

/// The checkpoint activation: FP32 pre-activation (never pre-rounded), FP32
/// `c * tanh(pre / c)`, one round to BF16, then squared ReLU. Same function as
/// `_m5_fc1_kernel` / `clamped_relu2_from_fp32`; `tanhf` is libdevice's
/// accurate one (no --use_fast_math here), which needs none of the stability
/// branching the Triton kernel carries for its exp quotient.
///
/// Written as `c <= 0 -> 0` (not `c > 0 -> c*c`) so a NaN pre-activation -- a
/// UE8M0 scale byte of 255, which the checkpoint scan says never occurs but the
/// OCP endpoints require us to decode as NaN -- stays NaN through the epilogue,
/// exactly as `square(relu(clamped))` does in the torch reference and the
/// grouped kernel. Invalid routes are zeroed by the callers, never through
/// here, so a NaN can only come from a bank value.
__device__ __forceinline__ float clamped_relu2(float pre, float clamp_value) {
  const float c = __bfloat162float(__float2bfloat16_rn(clamp_value * tanhf(pre / clamp_value)));
  return (c <= 0.0f) ? 0.0f : (c * c);
}

/// FC1 + activation for every (token, slot) pair of this step: one CTA per
/// (16 intermediate rows, pair); pair == blockIdx.y == token * TOP_K + slot,
/// i.e. exactly the row index of the grouped path's `inter` scratch.
/// Donor `k_mxfp4_w1_act_batched`, with pointer arrays replaced by bank
/// indexing and the tail branches folded away by the fixed geometry.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>
__global__ void __launch_bounds__(kThreads) w1_act_kernel(
    const bf16_t* __restrict__ x,     // [M, kLatent] BF16 activations
    const uint8_t* __restrict__ w13,  // [kExperts, kInter, kLatent/2]
    const uint8_t* __restrict__ s13,  // [kExperts, kInter, kLatent/32]
    const int32_t* __restrict__ ids,  // [M, kTopK]
    bf16_t* __restrict__ inter,       // [M * kTopK, kInter]
    float clamp_value) {
  static_assert(kLatent % 32 == 0, "UE8M0 block-32 scales");
  static_assert((kLatent / 32) % kLanesPerRowW1 == 0, "W1 needs an exact lane tiling of the scale blocks");
  static_assert(kInter % kRowsPerBlockW1 == 0, "W1 needs an exact row tiling");
  static_assert(kLatent % 8 == 0, "activations are read as 16B uint4 vectors");
  static_assert((kLatent / 2) % 16 == 0, "packed W1 rows must be 16B aligned and vector sized");

  constexpr uint32_t kBlocksPerRow = kLatent / 32;
  constexpr uint32_t kIters = kBlocksPerRow / kLanesPerRowW1;

  const uint32_t pair = blockIdx.y;
  const uint32_t row = blockIdx.x * kRowsPerBlockW1 + (threadIdx.x / kLanesPerRowW1);
  const uint32_t lane = threadIdx.x % kLanesPerRowW1;

  // Block-uniform: every thread of this CTA shares the pair, so the invalid
  // route costs no divergence and the warp reductions below stay full-mask.
  const int32_t eid = ids[pair];
  const bool live = (eid >= 0) && (eid < static_cast<int32_t>(kExperts));

  float acc = 0.0f;
  if (live) {  // an invalid id must never address the bank at all
    const uint4* wp = reinterpret_cast<const uint4*>(
        w13 + static_cast<size_t>(eid) * (kInter * (kLatent / 2)) + static_cast<size_t>(row) * (kLatent / 2));
    const uint8_t* sp =
        s13 + static_cast<size_t>(eid) * (kInter * kBlocksPerRow) + static_cast<size_t>(row) * kBlocksPerRow;
    const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(pair / kTopK) * kLatent);
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) {
      const uint32_t blk = lane + it * kLanesPerRowW1;
      const float sc_half = 0.5f * ue8m0_expert_f32(sp[blk]);
      acc = fadd_rn(acc, dot32_block(ld_cs_u4(wp + blk), sc_half, xp + (blk << 2)));
    }
  }
#pragma unroll
  for (uint32_t off = kLanesPerRowW1 / 2; off > 0; off >>= 1) {
    acc = fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
  }
  if (lane == 0) {
    inter[static_cast<size_t>(pair) * kInter + row] =
        __float2bfloat16_rn(live ? clamped_relu2(acc, clamp_value) : 0.0f);
  }
}

/// FC2 + router weight + routed scale, writing one FP32 slot partial per pair
/// (no atomics). One CTA per (4 latent rows, pair); `part` is the grouped
/// path's [M, kTopK, kLatent] combine buffer, and pair == m * kTopK + slot is
/// its own flat row, so no task -> slot table is needed. Donor
/// `k_mxfp4_w2_accum_batched` in its slot-partitioned form.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>
__global__ void __launch_bounds__(kThreads) w2_slot_kernel(
    const bf16_t* __restrict__ inter,  // [M * kTopK, kInter]
    const uint8_t* __restrict__ w2,    // [kExperts, kLatent, kInter/2]
    const uint8_t* __restrict__ s2,    // [kExperts, kLatent, kInter/32]
    const int32_t* __restrict__ ids,   // [M, kTopK]
    const float* __restrict__ wts,     // [M, kTopK] FP32 router weights
    float* __restrict__ part,          // [M * kTopK, kLatent]
    float scaling) {
  static_assert(kInter % 32 == 0, "UE8M0 block-32 scales");
  static_assert((kInter / 32) % kLanesPerRowW2 == 0, "W2 needs an exact lane tiling of the scale blocks");
  static_assert(kLatent % kRowsPerBlockW2 == 0, "W2 needs an exact row tiling");
  static_assert((kInter / 2) % 16 == 0, "packed W2 rows must be 16B aligned and vector sized");

  constexpr uint32_t kBlocksPerRow = kInter / 32;
  constexpr uint32_t kIters = kBlocksPerRow / kLanesPerRowW2;

  const uint32_t pair = blockIdx.y;
  const uint32_t row = blockIdx.x * kRowsPerBlockW2 + (threadIdx.x / kLanesPerRowW2);
  const uint32_t lane = threadIdx.x % kLanesPerRowW2;

  const int32_t eid = ids[pair];
  const bool live = (eid >= 0) && (eid < static_cast<int32_t>(kExperts));

  float acc = 0.0f;
  if (live) {
    const uint4* wp = reinterpret_cast<const uint4*>(
        w2 + static_cast<size_t>(eid) * (kLatent * (kInter / 2)) + static_cast<size_t>(row) * (kInter / 2));
    const uint8_t* sp =
        s2 + static_cast<size_t>(eid) * (kLatent * kBlocksPerRow) + static_cast<size_t>(row) * kBlocksPerRow;
    const uint4* ap = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(pair) * kInter);
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) {
      const uint32_t blk = lane + it * kLanesPerRowW2;
      const float sc_half = 0.5f * ue8m0_expert_f32(sp[blk]);
      acc = fadd_rn(acc, dot32_block(ld_cs_u4(wp + blk), sc_half, ap + (blk << 2)));
    }
  }
#pragma unroll
  for (uint32_t off = kLanesPerRowW2 / 2; off > 0; off >>= 1) {
    acc = fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
  }
  if (lane == 0) {
    // Exactly the grouped kernel's epilogue: acc * (route_weight *
    // routed_scaling_factor), the configured scale applied once. An invalid
    // pair is a hard zero even against a NaN/Inf router weight.
    part[static_cast<size_t>(pair) * kLatent + row] = live ? fmul_rn(acc, fmul_rn(wts[pair], scaling)) : 0.0f;
  }
}

/// Ordered FP32 combine over the router slots -> BF16 (replaces the donor's
/// `k_moe_slot_reduce_add`; we write the MoE output directly instead of
/// accumulating into a caller-owned latent buffer).
template <uint32_t kLatent, uint32_t kTopK>
__global__ void __launch_bounds__(kCombineThreads) combine_kernel(
    const float* __restrict__ part,  // [M * kTopK, kLatent]
    bf16_t* __restrict__ out) {      // [M, kLatent]
  static_assert(kLatent % kCombineThreads == 0, "combine needs an exact column tiling");
  const uint32_t col = blockIdx.x * kCombineThreads + threadIdx.x;
  const uint32_t m = blockIdx.y;
  float acc = 0.0f;
#pragma unroll
  for (uint32_t slot = 0; slot < kTopK; ++slot) {
    acc = fadd_rn(acc, part[(static_cast<size_t>(m) * kTopK + slot) * kLatent + col]);
  }
  out[static_cast<size_t>(m) * kLatent + col] = __float2bfloat16_rn(acc);
}

}  // namespace m5nano

/// LeChonk-only M=1..128 decode entry point. One call = three launches on the
/// tensors' own device and the active FFI stream (CUDA-graph capturable):
/// W1+act, W2 into FP32 slot partials, ordered combine. The adapted kernels
/// use one grid row per token/expert pair, or per token for the combine.
/// The host guard below bounds the number of physical rows.
///
/// All shapes, dtypes, strides (hence contiguity) and devices are verified,
/// and the pointers that feed 16B vector loads are checked for 16B alignment;
/// the Python wrapper has already applied the same gate, so a failure here is
/// a programming error, not an unsupported batch.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>
struct NanoMxfp4DecodeKernel {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView wts,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView out,
      double clamp_value,
      double routed_scaling_factor) {
    using namespace host;
    using namespace m5nano;

    constexpr int64_t E = kExperts, L = kLatent, N = kInter, KT = kTopK;
    auto M_ = SymbolicSize{"m"};
    auto P_ = SymbolicSize{"pairs"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, L}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({E, N, L / 2}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({E, N, L / 32}).with_dtype<uint8_t>().with_device(device).verify(s13);
    TensorMatcher({E, L, N / 2}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({E, L, N / 32}).with_dtype<uint8_t>().with_device(device).verify(s2);
    TensorMatcher({M_, KT}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({M_, KT}).with_dtype<fp32_t>().with_device(device).verify(wts);

    const int64_t m = M_.unwrap();
    // One row-count ceiling for the whole path: mirrors NANO_MAX_M (Python
    // wrapper), _NANO_GEMV_MAX_M (quant eligibility gate) and
    // _ROUTED_OVERLAP_MAX_TOKENS (model-side fork gate); the CPU test
    // extracts this literal and pins all four together. It counts physical
    // rows of any eligible step, padded rows included, so a 16-request
    // verify batch fits at W4 (64) and at W8 (128). Rows past the 1/2
    // baseline reach here only with the caller's scoped proof of a live
    // ordinary-decode or target-verify step; wider than this, the caller was
    // supposed to route to the grouped Triton control -- a failure here is a
    // dispatch bug, not an unsupported batch.
    static constexpr int64_t kMaxDecodeRows = 128;
    RuntimeCheck(m >= 1 && m <= kMaxDecodeRows, "the Nano MXFP4 decode fast path is M=1..128 only, got M=", m);
    const int64_t pairs = m * KT;
    // The W1/W2 launches put the pairs in gridDim.y, which caps at 65535.
    // kMaxDecodeRows * kTopK is far below it today; the bound belongs to the
    // launcher, not to a comment, so a future raise cannot cross it silently.
    RuntimeCheck(pairs <= 65535, "the Nano MXFP4 decode fast path gridDim.y would overflow for M=", m);
    TensorMatcher({P_, N}).with_dtype<bf16_t>().with_device(device).verify(inter);
    RuntimeCheck(P_.unwrap() == pairs, "inter scratch must hold one row per (token, slot) pair");
    TensorMatcher({P_, L}).with_dtype<fp32_t>().with_device(device).verify(part);
    TensorMatcher({M_, L}).with_dtype<bf16_t>().with_device(device).verify(out);

    // Every vector load below is a uint4 (16B) load of a BF16 row or of a
    // packed row; all intra-tensor offsets are multiples of 16B by the shapes
    // above, so only the base pointers can be misaligned. The UE8M0 scale
    // banks are read byte-wise and need nothing.
    auto vec16 = [](const tvm::ffi::TensorView& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 0xFu) == 0u; };
    RuntimeCheck(
        vec16(x) && vec16(w13) && vec16(w2) && vec16(inter) && vec16(part) && vec16(out),
        "the Nano MXFP4 decode fast path needs 16B-aligned expert/activation buffers");

    const DLDevice dev = device.unwrap();
    const auto clamp = static_cast<float>(clamp_value);
    const auto scaling = static_cast<float>(routed_scaling_factor);

    LaunchKernel(
        dim3(static_cast<uint32_t>(N / m5nano::kRowsPerBlockW1), static_cast<uint32_t>(pairs)), m5nano::kThreads, dev)(
        m5nano::w1_act_kernel<kExperts, kLatent, kInter, kTopK>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const uint8_t*>(w13.data_ptr()),
        static_cast<const uint8_t*>(s13.data_ptr()),
        static_cast<const int32_t*>(ids.data_ptr()),
        static_cast<bf16_t*>(inter.data_ptr()),
        clamp);

    LaunchKernel(
        dim3(static_cast<uint32_t>(L / m5nano::kRowsPerBlockW2), static_cast<uint32_t>(pairs)), m5nano::kThreads, dev)(
        m5nano::w2_slot_kernel<kExperts, kLatent, kInter, kTopK>,
        static_cast<const bf16_t*>(inter.data_ptr()),
        static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const uint8_t*>(s2.data_ptr()),
        static_cast<const int32_t*>(ids.data_ptr()),
        static_cast<const float*>(wts.data_ptr()),
        static_cast<float*>(part.data_ptr()),
        scaling);

    LaunchKernel(
        dim3(static_cast<uint32_t>(L / m5nano::kCombineThreads), static_cast<uint32_t>(m)),
        m5nano::kCombineThreads,
        dev)(
        m5nano::combine_kernel<kLatent, kTopK>,
        static_cast<const float*>(part.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()));
  }
};

}  // namespace sglang
