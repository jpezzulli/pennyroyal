// Mistral 5 Nano ("LeChonk") packed-MXFP4 routed-expert decode fast path for
// SM120: the M=1..128, top-10, TP1 case, run directly on the native resident
// expert banks (U8 E2M1 + U8 UE8M0 block-32 scales, non-gated). M is physical
// rows including padding. The caller checks the forward mode and MTP scope
// for batches above two rows. See mistral5_quant.nano_gemv_decode_step.
// This entry point only needs the resulting physical dimensions.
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
// the small-M batched W1/W2 kernels with ordered slot partials
// (`k_mxfp4_w1_act_batched`, `k_mxfp4_w2_accum_batched`,
// `k_moe_slot_reduce_add`, lines 4220-4351), and the grouped-prefill W2 idea of
// reusing one loaded/decoded weight block across the routes that picked the
// same expert (`k_mxfp4_w2_accum_grouped`, read from a later donor revision:
// RubenTorney/Strata@2e053c3dcf1224de9e33f34135e08a9252e2a86d, engine/src/
// nemochonk/nc_kernels.cu:4616 -- the Nano-branch math there matches this
// pinned file), and the same grouped-prefill idea for FC1
// (`k_mxfp4_w1_act_grouped`, same pinned revision, engine/src/nemochonk/
// nc_kernels.cu:4511-4613). Copyright + permission notice:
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
//   * Same-expert W2 reuse (`w2_group_map_kernel` + `w2_slot_grouped_kernel`)
//     keeps the donor's *idea* and replaces its plan: the donor's groups are a
//     `GpuExpertGroup` array plus a token-id/weight list built by the host (or
//     by a preceding grouping pass) and read through `grp.w2_packed` pointers,
//     with `cnt` up to 8, a `latent_accum` atomicAdd fallback and a
//     `d_e8m0_to_f32` scale decode. Here the map is built on the device, on the
//     live stream, from the `topk_ids` tensor alone (no host plan, nothing to
//     go stale on graph replay), the group size is bounded at four, every group
//     addresses the resident bank by the shared expert id, every member keeps
//     its own slot partial (no atomics), and the block dot is this file's
//     `dot32_block`, so a one-member group costs exactly what
//     `w2_slot_kernel` costs for the same pair and a multi-member group is
//     bit-identical to the per-pair control apart from how often the same bytes
//     are read.
//   * Same-expert W1 reuse (`w1_slot_grouped_kernel`) keeps that idea for FC1:
//     the candidate path builds the one device map before FC1 and feeds it to
//     both grouped kernels, so a shared expert's W1 bank is loaded once per
//     group too. As in the W2 reuse the shared work is the load, not the math:
//     every member keeps its own FP32 accumulator through this file's
//     unchanged `dot32_block` and its own BF16 `inter` row through the
//     control's `clamped_relu2`, and the out-of-range bucket hard-zeros its
//     rows. The donor decodes each weight word once into registers and
//     multiplies across its routes; inlining that here would duplicate
//     `dot32_block`'s add order by hand to save one re-decode per member per
//     block of the 3-iteration W1 loop, so the decode stays inside the shared
//     dot and bit-identity with the control is structural, not reviewed.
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

// Routes of one expert that may share a single W2 weight load/decode, and the
// group-record stride in the device map (one count + that many pair ids). The
// Python wrapper sizes the map from the same two numbers.
constexpr uint32_t kGroupMaxRoutes = 4;
constexpr uint32_t kGroupRecord = 1 + kGroupMaxRoutes;

// Screened candidate grid height: 128 for the M24..128 target range.
// The W2-only control retains its original full pair grid.
constexpr uint32_t kLiveGroupGridY = 128;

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

/// FC1 + activation for the same-expert groups of one step: the W1 kernel
/// above with up to `kGroupMaxRoutes` routes of one expert folded into a
/// single weight+scale load per block, so `cnt` routes of one expert read the
/// W1 bank once instead of `cnt` times. It reads the exact map
/// `w2_group_map_kernel` builds (the candidate launches that map once, before
/// this kernel, and the grouped W2 below reads the same records), so the
/// bucketing, the four-route cap and the out-of-range bucket are shared with
/// W2 rather than rebuilt. Everything numerical stays the control's: one FP32
/// accumulator per member through the unchanged `dot32_block` in the control's
/// block order and lane reduction, the same `clamped_relu2` + one BF16 round
/// written into each member's own `inter` row, one hard zero per invalid pair,
/// no bank access for an out-of-range group, no atomics and no reordering.
/// A group with one member costs the control's work; a group the step no longer
/// needs has count 0 and does no work.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK, bool kLiveGroupGrid = false>
__global__ void __launch_bounds__(kThreads) w1_slot_grouped_kernel(
    const bf16_t* __restrict__ x,     // [M, kLatent] BF16 activations
    const uint8_t* __restrict__ w13,  // [kExperts, kInter, kLatent/2]
    const uint8_t* __restrict__ s13,  // [kExperts, kInter, kLatent/32]
    const int32_t* __restrict__ ids,  // [M, kTopK]
    const int32_t* __restrict__ grp,  // the map w2_group_map_kernel just wrote
    bf16_t* __restrict__ inter,       // [M * kTopK, kInter]
    float clamp_value) {
  static_assert(kLatent % 32 == 0, "UE8M0 block-32 scales");
  static_assert((kLatent / 32) % kLanesPerRowW1 == 0, "W1 needs an exact lane tiling of the scale blocks");
  static_assert(kInter % kRowsPerBlockW1 == 0, "W1 needs an exact row tiling");
  static_assert(kLatent % 8 == 0, "activations are read as 16B uint4 vectors");
  static_assert((kLatent / 2) % 16 == 0, "packed W1 rows must be 16B aligned and vector sized");
  static_assert(kGroupMaxRoutes == 4, "the member loops below are unrolled to four");

  constexpr uint32_t kBlocksPerRow = kLatent / 32;
  constexpr uint32_t kIters = kBlocksPerRow / kLanesPerRowW1;

  const uint32_t row = blockIdx.x * kRowsPerBlockW1 + (threadIdx.x / kLanesPerRowW1);
  const uint32_t lane = threadIdx.x % kLanesPerRowW1;

  // The default instantiation keeps the old full pair grid: with
  // gridDim.y == pairs this loop has exactly one iteration per CTA. The
  // candidate reads the final live count on device and strides over groups.
  uint32_t groups = gridDim.y;
  if constexpr (kLiveGroupGrid) {
    groups = static_cast<uint32_t>(grp[0]);
  }
  for (uint32_t group = blockIdx.y; group < groups; group += gridDim.y) {
    const int32_t cnt = grp[1 + kGroupRecord * group];
    if (cnt <= 0) {
      // An unused record must not stop later valid groups in a strided loop.
      continue;
    }
    int32_t member[kGroupMaxRoutes];
#pragma unroll
    for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
      member[m] = (m < static_cast<uint32_t>(cnt)) ? grp[2 + kGroupRecord * group + m] : 0;
    }
    // Block-uniform and homogeneous by construction, exactly as in the grouped
    // W2: the bucket says which expert the whole group routes to, so member[0]'s
    // id is the group's liveness and an out-of-range group never addresses a
    // bank.
    const int32_t eid = ids[member[0]];
    const bool live = (eid >= 0) && (eid < static_cast<int32_t>(kExperts));

    float acc[kGroupMaxRoutes] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live) {
      const uint4* wp = reinterpret_cast<const uint4*>(
          w13 + static_cast<size_t>(eid) * (kInter * (kLatent / 2)) + static_cast<size_t>(row) * (kLatent / 2));
      const uint8_t* sp =
          s13 + static_cast<size_t>(eid) * (kInter * kBlocksPerRow) + static_cast<size_t>(row) * kBlocksPerRow;
      const uint4* xp[kGroupMaxRoutes];
#pragma unroll
      for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
        // Each member contributes against its own token row, the control's
        // `pair / kTopK`; two routes of one token to this expert simply read
        // that row twice.
        xp[m] =
            reinterpret_cast<const uint4*>(x + static_cast<size_t>(member[m] / static_cast<int32_t>(kTopK)) * kLatent);
      }
#pragma unroll
      for (uint32_t it = 0; it < kIters; ++it) {
        const uint32_t blk = lane + it * kLanesPerRowW1;
        const uint4 wv = ld_cs_u4(wp + blk);  // one weight block for the whole group
        const float sc_half = 0.5f * ue8m0_expert_f32(sp[blk]);
#pragma unroll
        for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
          if (m >= static_cast<uint32_t>(cnt)) {
            break;  // warp-uniform: cnt is block-uniform
          }
          acc[m] = fadd_rn(acc[m], dot32_block(wv, sc_half, xp[m] + (blk << 2)));
        }
      }
    }
#pragma unroll
    for (uint32_t off = kLanesPerRowW1 / 2; off > 0; off >>= 1) {
#pragma unroll
      for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
        if (m >= static_cast<uint32_t>(cnt)) {
          break;  // warp-uniform, so the full-mask shuffle stays legal
        }
        acc[m] = fadd_rn(acc[m], __shfl_xor_sync(0xffffffffu, acc[m], off));
      }
    }
    if (lane == 0) {
#pragma unroll
      for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
        if (m >= static_cast<uint32_t>(cnt)) {
          break;
        }
        const int32_t pair = member[m];
        // The control's epilogue, per member, in the member's own inter row: an
        // invalid pair is a hard zero, and a NaN bank value stays NaN through
        // `clamped_relu2` exactly as the per-pair W1 leaves it.
        inter[static_cast<size_t>(pair) * kInter + row] =
            __float2bfloat16_rn(live ? clamped_relu2(acc[m], clamp_value) : 0.0f);
      }
    }
  }
}

/// The same-expert groups for one step, from the route ids alone: grid row
/// `bucket` is an expert id, plus one last bucket for every id outside
/// [0, kExperts) (EP/DP padding, which must reach a zero partial without ever
/// addressing a bank). Each bucket ranks its pairs in `ids` order modulo the
/// shared-atomic interleaving, packs them into groups of at most
/// `kGroupMaxRoutes`, and allocates those groups densely from `grp[0]` -- so
/// every pair lands in exactly one group, every group holds at most four pairs
/// of one bucket, the total is <= `pairs`, and the records past the last group
/// keep the zero count they were allocated with. `rank` is dynamic shared
/// memory (`pairs` int32s) so no second row ceiling constant enters the file.
///
/// One map serves the grouped W2 and, on the candidate path, the grouped W1 as
/// well: the records name pairs, not W2 slots, so both grouped kernels read
/// the same bytes.
///
/// Which pairs share a group depends on the atomic order and may vary between
/// replays; that is not a numerical property, because every pair keeps its own
/// accumulator and its own slot, and the per-pair math below does not read the
/// group at all.
template <uint32_t kExperts>
__global__ void __launch_bounds__(kThreads) w2_group_map_kernel(
    const int32_t* __restrict__ ids,  // [pairs] flat route ids
    int32_t* __restrict__ grp,        // [0] next group, then [grp{1+5g}..+5) records
    uint32_t pairs) {
  extern __shared__ int32_t rank[];  // [pairs]: this pair's rank in its bucket, -1 if not mine
  __shared__ int32_t count;
  __shared__ int32_t base;
  const int32_t bucket = static_cast<int32_t>(blockIdx.x);
  const bool invalid_bucket = (bucket == static_cast<int32_t>(kExperts));
  if (threadIdx.x == 0) {
    count = 0;
  }
  __syncthreads();
  for (uint32_t q = threadIdx.x; q < pairs; q += kThreads) {
    const int32_t id = ids[q];
    // (uint32_t)id >= kExperts is exactly "outside [0, kExperts)", negatives
    // included -- the same predicate the W2 kernels use for `live`.
    const bool mine = invalid_bucket ? (static_cast<uint32_t>(id) >= kExperts) : (id == bucket);
    rank[q] = mine ? atomicAdd(&count, 1) : -1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t groups = (count + static_cast<int32_t>(kGroupMaxRoutes) - 1) / static_cast<int32_t>(kGroupMaxRoutes);
    base = (groups == 0) ? 0 : atomicAdd(grp, groups);
  }
  __syncthreads();
  for (uint32_t q = threadIdx.x; q < pairs; q += kThreads) {
    const int32_t r = rank[q];
    if (r >= 0) {
      const int32_t g = base + r / static_cast<int32_t>(kGroupMaxRoutes);
      const int32_t slot = r % static_cast<int32_t>(kGroupMaxRoutes);
      if (slot == 0) {
        const int32_t left = count - r;  // >= 1: this rank exists
        grp[1 + kGroupRecord * g] =
            (left < static_cast<int32_t>(kGroupMaxRoutes)) ? left : static_cast<int32_t>(kGroupMaxRoutes);
      }
      grp[2 + kGroupRecord * g + slot] = static_cast<int32_t>(q);
    }
  }
}

/// FC2 + router weight + routed scale, one weight load/decode per (4 latent
/// rows, group) and one FP32 accumulator + one slot partial per member pair:
/// the W2 path above with the same expert's routes folded together, so `cnt`
/// routes of one expert read the bank once instead of `cnt` times. Every other
/// rule is the control's: block-uniform liveness with no bank access for an
/// invalid id, the same block order, `dot32_block` unchanged (hence a bit-
/// identical partial per pair), the same `acc * (route_weight * scaling)
/// epilogue, one hard zero per invalid pair, no atomics, no reordering of the
/// slots. A group with one member costs the control's work; a group the step no
/// longer needs has count 0 and does no work.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK, bool kLiveGroupGrid = false>
__global__ void __launch_bounds__(kThreads) w2_slot_grouped_kernel(
    const bf16_t* __restrict__ inter,  // [M * kTopK, kInter]
    const uint8_t* __restrict__ w2,    // [kExperts, kLatent, kInter/2]
    const uint8_t* __restrict__ s2,    // [kExperts, kLatent, kInter/32]
    const int32_t* __restrict__ ids,   // [M, kTopK]
    const float* __restrict__ wts,     // [M, kTopK] FP32 router weights
    const int32_t* __restrict__ grp,   // the map w2_group_map_kernel just wrote
    float* __restrict__ part,          // [M * kTopK, kLatent]
    float scaling) {
  static_assert(kInter % 32 == 0, "UE8M0 block-32 scales");
  static_assert((kInter / 32) % kLanesPerRowW2 == 0, "W2 needs an exact lane tiling of the scale blocks");
  static_assert(kLatent % kRowsPerBlockW2 == 0, "W2 needs an exact row tiling");
  static_assert((kInter / 2) % 16 == 0, "packed W2 rows must be 16B aligned and vector sized");
  static_assert(kGroupMaxRoutes == 4, "the member loops below are unrolled to four");

  constexpr uint32_t kBlocksPerRow = kInter / 32;
  constexpr uint32_t kIters = kBlocksPerRow / kLanesPerRowW2;

  const uint32_t row = blockIdx.x * kRowsPerBlockW2 + (threadIdx.x / kLanesPerRowW2);
  const uint32_t lane = threadIdx.x % kLanesPerRowW2;

  // The W2-only instantiation keeps the old full pair grid: with
  // gridDim.y == pairs this loop has exactly one iteration per CTA. The
  // candidate reads the final live count on device and strides over groups.
  uint32_t groups = gridDim.y;
  if constexpr (kLiveGroupGrid) {
    groups = static_cast<uint32_t>(grp[0]);
  }
  for (uint32_t group = blockIdx.y; group < groups; group += gridDim.y) {
    const int32_t cnt = grp[1 + kGroupRecord * group];
    if (cnt <= 0) {
      // An unused record must not stop later valid groups in a strided loop.
      continue;
    }
    int32_t member[kGroupMaxRoutes];
#pragma unroll
    for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
      member[m] = (m < static_cast<uint32_t>(cnt)) ? grp[2 + kGroupRecord * group + m] : 0;
    }
    // Block-uniform, as in the control, and homogeneous by construction: the map
    // only puts a pair in an expert's bucket when its id equals that bucket, and
    // the last bucket holds exactly the out-of-range ids. So the first member's
    // id is the group's expert, and when it is out of range the whole group is
    // and no thread may address a bank.
    const int32_t eid = ids[member[0]];
    const bool live = (eid >= 0) && (eid < static_cast<int32_t>(kExperts));

    float acc[kGroupMaxRoutes] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live) {
      const uint4* wp = reinterpret_cast<const uint4*>(
          w2 + static_cast<size_t>(eid) * (kLatent * (kInter / 2)) + static_cast<size_t>(row) * (kInter / 2));
      const uint8_t* sp =
          s2 + static_cast<size_t>(eid) * (kLatent * kBlocksPerRow) + static_cast<size_t>(row) * kBlocksPerRow;
      const uint4* ap[kGroupMaxRoutes];
#pragma unroll
      for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
        ap[m] = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(member[m]) * kInter);
      }
#pragma unroll
      for (uint32_t it = 0; it < kIters; ++it) {
        const uint32_t blk = lane + it * kLanesPerRowW2;
        const uint4 wv = ld_cs_u4(wp + blk);  // one weight block for the whole group
        const float sc_half = 0.5f * ue8m0_expert_f32(sp[blk]);
#pragma unroll
        for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
          if (m >= static_cast<uint32_t>(cnt)) {
            break;  // warp-uniform: cnt is block-uniform
          }
          acc[m] = fadd_rn(acc[m], dot32_block(wv, sc_half, ap[m] + (blk << 2)));
        }
      }
    }
#pragma unroll
    for (uint32_t off = kLanesPerRowW2 / 2; off > 0; off >>= 1) {
#pragma unroll
      for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
        if (m >= static_cast<uint32_t>(cnt)) {
          break;  // warp-uniform, so the full-mask shuffle stays legal
        }
        acc[m] = fadd_rn(acc[m], __shfl_xor_sync(0xffffffffu, acc[m], off));
      }
    }
    if (lane == 0) {
#pragma unroll
      for (uint32_t m = 0; m < kGroupMaxRoutes; ++m) {
        if (m >= static_cast<uint32_t>(cnt)) {
          break;
        }
        const int32_t pair = member[m];
        // The control's epilogue, per member, in the member's own slot: an
        // invalid pair is a hard zero even against a NaN/Inf router weight.
        part[static_cast<size_t>(pair) * kLatent + row] = live ? fmul_rn(acc[m], fmul_rn(wts[pair], scaling)) : 0.0f;
      }
    }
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
/// W1+act, W2 into FP32 slot partials, ordered combine. The controls use one
/// grid row per token/expert pair; the grouped W1/W2 candidate uses a fixed
/// compact group-row grid and strides over live records. Combine uses one row
/// per token. The host guard below bounds the number of physical rows.
///
/// ``run_grouped_w2`` is the same call with the donor's same-expert W2 reuse:
/// two more launches (a zero-filled record table from the wrapper and the
/// device-side map) and a W2 launch over group records. This control keeps
/// the old pair-ceiling grid. W1, the combine, the scratch and every other
/// launch argument are identical, so the two entry points differ only in how often the same W2
/// bytes are read and ``run`` stays the directly callable control for exactly
/// that comparison. ``run_grouped_w1w2`` is the candidate on top of that
/// reuse: the same single map launch moves BEFORE FC1, and both FC launches
/// stride over its live groups, so one expert's W1 and W2 banks are
/// each loaded once per group while the inter, the partials and the combine
/// stay the control's. Still four launches, no more mapping work.
/// All take every grid from the row count alone -- no host read of the
/// routing, no data-dependent launch, nothing to re-tune -- so a captured
/// graph replays the same launches when the ids change underneath it.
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
    // The control passes no map: `part` stands in for the unused argument, and
    // nothing verifies or reads it once both group flags are false (a default-
    // constructed TensorView would be the other option, and is more to reason
    // about than a tensor this call already owns).
    launch_all(x, w13, s13, w2, s2, ids, wts, inter, part, part, out, false, false, clamp_value, routed_scaling_factor);
  }

  /// Same step, same scratch, W2 with up to ``kGroupMaxRoutes`` routes of one
  /// expert sharing a weight load/decode. ``grp`` is the wrapper's zero-filled
  /// record table, filled by ``w2_group_map_kernel`` on this very stream.
  static void run_grouped_w2(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView wts,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView out,
      double clamp_value,
      double routed_scaling_factor) {
    launch_all(x, w13, s13, w2, s2, ids, wts, inter, part, grp, out, true, false, clamp_value, routed_scaling_factor);
  }

  /// Build the route map once before FC1 and reuse it for FC2. Each
  /// projection loads its own packed weights and scales once per group.
  /// W1 calls dot32_block for each member, so unpacking can repeat.
  /// Keep the same zero-filled group records and the separate W2-only
  /// (run_grouped_w2) and ungrouped (run) entry points.
  static void run_grouped_w1w2(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView wts,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView out,
      double clamp_value,
      double routed_scaling_factor) {
    launch_all(x, w13, s13, w2, s2, ids, wts, inter, part, grp, out, true, true, clamp_value, routed_scaling_factor);
  }

 private:
  static void launch_all(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView wts,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView grp,
      const tvm::ffi::TensorView out,
      bool group_w2,
      bool group_w1,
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
    // verify batch fits at W4 (64) and at W8 (128). The caller routes
    // larger batches to grouped Triton before this entry point.
    static constexpr int64_t kMaxDecodeRows = 128;
    RuntimeCheck(m >= 1 && m <= kMaxDecodeRows, "the Nano MXFP4 decode fast path is M=1..128 only, got M=", m);
    const int64_t pairs = m * KT;
    // The control launches put the pairs in gridDim.y, which caps at 65535.
    // The candidate instead uses the compact group grid below. Keep the bound
    // for the controls and for future grid changes; it belongs to the launcher,
    // not to a comment, so a future raise cannot cross it silently.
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
    if (group_w2 || group_w1) {
      // One allocation counter plus one record per group that could ever exist
      // (a group always has at least one member, so ``pairs`` records is the
      // ceiling). The wrapper zeroes it per call, which is what keeps an unused
      // record reading count 0 on a replay whose routing turned out less
      // repetitive than the routing this grid was sized for.
      TensorMatcher({1 + static_cast<int64_t>(m5nano::kGroupRecord) * pairs})
          .with_dtype<int32_t>()
          .with_device(device)
          .verify(grp);
      RuntimeCheck(vec16(grp), "the Nano MXFP4 grouped W2 map must be 16B-aligned like the rest of the scratch");
    }

    const DLDevice dev = device.unwrap();
    const auto clamp = static_cast<float>(clamp_value);
    const auto scaling = static_cast<float>(routed_scaling_factor);
    const uint32_t pair_grid_y = static_cast<uint32_t>(pairs);
    const uint32_t grouped_grid_y =
        group_w1 ? (pair_grid_y < kLiveGroupGridY ? pair_grid_y : kLiveGroupGridY) : pair_grid_y;

    // The same-expert group map, launched once per call wherever a grouped FC
    // reads it: before FC1 on the candidate (both FCs share that one map), and
    // after the per-pair FC1 in the incumbent W2-only comparison, exactly
    // where it was before FC1 grouping existed.
    const auto launch_map = [&]() {
      // One bucket per expert plus one for the out-of-range ids, one int32 of
      // rank scratch per pair: a fixed grid over the routing, not a plan built
      // from it.
      LaunchKernel(dim3(kExperts + 1), m5nano::kThreads, dev, static_cast<std::size_t>(pairs) * sizeof(int32_t))(
          m5nano::w2_group_map_kernel<kExperts>,
          static_cast<const int32_t*>(ids.data_ptr()),
          static_cast<int32_t*>(grp.data_ptr()),
          static_cast<uint32_t>(pairs));
    };

    if (group_w1) {
      launch_map();
      LaunchKernel(dim3(static_cast<uint32_t>(N / m5nano::kRowsPerBlockW1), grouped_grid_y), m5nano::kThreads, dev)(
          m5nano::w1_slot_grouped_kernel<kExperts, kLatent, kInter, kTopK, true>,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<const uint8_t*>(w13.data_ptr()),
          static_cast<const uint8_t*>(s13.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          static_cast<const int32_t*>(grp.data_ptr()),
          static_cast<bf16_t*>(inter.data_ptr()),
          clamp);
    } else {
      LaunchKernel(
          dim3(static_cast<uint32_t>(N / m5nano::kRowsPerBlockW1), static_cast<uint32_t>(pairs)),
          m5nano::kThreads,
          dev)(
          m5nano::w1_act_kernel<kExperts, kLatent, kInter, kTopK>,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<const uint8_t*>(w13.data_ptr()),
          static_cast<const uint8_t*>(s13.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          static_cast<bf16_t*>(inter.data_ptr()),
          clamp);
    }

    if (group_w2) {
      if (!group_w1) {
        launch_map();
      }
      const auto grouped_w2_kernel = group_w1 ? m5nano::w2_slot_grouped_kernel<kExperts, kLatent, kInter, kTopK, true>
                                              : m5nano::w2_slot_grouped_kernel<kExperts, kLatent, kInter, kTopK>;
      LaunchKernel(dim3(static_cast<uint32_t>(L / m5nano::kRowsPerBlockW2), grouped_grid_y), m5nano::kThreads, dev)(
          grouped_w2_kernel,
          static_cast<const bf16_t*>(inter.data_ptr()),
          static_cast<const uint8_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          static_cast<const float*>(wts.data_ptr()),
          static_cast<const int32_t*>(grp.data_ptr()),
          static_cast<float*>(part.data_ptr()),
          scaling);
    } else {
      LaunchKernel(
          dim3(static_cast<uint32_t>(L / m5nano::kRowsPerBlockW2), static_cast<uint32_t>(pairs)),
          m5nano::kThreads,
          dev)(
          m5nano::w2_slot_kernel<kExperts, kLatent, kInter, kTopK>,
          static_cast<const bf16_t*>(inter.data_ptr()),
          static_cast<const uint8_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          static_cast<const float*>(wts.data_ptr()),
          static_cast<float*>(part.data_ptr()),
          scaling);
    }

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
