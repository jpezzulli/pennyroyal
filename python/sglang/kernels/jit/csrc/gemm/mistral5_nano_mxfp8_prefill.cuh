// Mistral 5 Nano ("LeChonk") grouped W4A8 MX expert PREFILL kernels for SM120:
// runtime-quantized MXFP8 (E4M3 + UE8M0 block-32) activations against the
// checkpoint's resident packed-MXFP4 (E2M1 + UE8M0 block-32) expert banks, run
// on the native block-scaled tensor core for BOTH projections:
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
// (SASS `QMMA.SF.16832.F32.E4M3.E2M1.E8`; the instruction is architecture
// specific, so it assembles only for the a/f targets -- sm_120a, or sm_120f from
// PTX ISA 8.8 -- which is exactly what this repo's JIT picks on SM120). No BF16
// dequantization, no expert-bank expansion, no host sync.
//
// Three ordinary kernels in one stream, in this order:
//   * mxfp8_grouped_fc1 -- one CTA per (32 sorted pairs, 256 intermediate columns),
//     so every intermediate byte and every scale byte has exactly one writer, and
//     FC1's work is not repeated once per latent tile.
//   * mxfp8_grouped_fc2 -- one CTA per (32 pairs, 256 latent columns), K the whole
//     4096 intermediate. The kernel boundary is what orders these reads of FC1's
//     output: no cross-CTA flag, no cooperative launch, no host sync.
//   * combine_kernel -- an ordered FP32 sum over the top-k partials, one BF16 round.
//
// Each MMA CTA is 8 warps x 32 columns, and 32 columns is exactly ONE UE8M0 group of
// the FC1 output, so the epilogue clamps, squares the ReLU and requantizes from its
// own fragment plus a 4-lane butterfly over the max: no cross-warp reduction and no
// shared memory anywhere. The FC2 epilogue applies the router weight and the routed
// scaling factor once, in FP32, into per-slot partials, so the combine does not
// depend on CTA order. Same scratch layout and combine contract as the grouped
// Triton path in mistral5_moe_kernels.py, so the two are the same function of the
// checkpoint apart from the arithmetic path.
//
// Two counts, both from shapes or from the device, never from a host read: the
// (token, slot) count goes in as an argument (it is M * top_k, and it is how a
// padding slot -- which `_m5_align_block_size` fills with exactly that number -- is
// recognised, the same test `_m5_fc1_kernel` uses), while the padded count stays on
// the device as the per-tile bound. Nano's routed MLP is non-gated clamped squared
// ReLU, one matrix per expert, which is why w13 has I rows and not 2I: a gated
// layer has a different bank shape and the entry point's gate refuses it.
//
// ---------------------------------------------------------------------------
// Provenance. The block-scaled MMA fragment and scale-factor layouts, the E2M1
// nibble -> container shift and the bit-exact ceil-to-power-of-two UE8M0 encoder
// are adapted from FlashInfer's b12x (Apache-2.0):
//   * https://github.com/flashinfer-ai/flashinfer @61f84d72101563f78f51598dc4d9d82c24197055
//     (0.7.5.post1) flashinfer/experimental/b12x/_lib/intrinsics/mma.py
//     (`mxfp8_mma_m16n8k32_f32_e2m1`, `e2m1x8_to_qmma_e2m1x8`),
//     .../intrinsics/conversion.py (`cvt_f32x4_to_e4m3x4`, `pow2_ceil_ue8m0`).
//   * https://github.com/local-inference-lab/flashinfer @d0a19535268e2f1cc8f5485157a1c64eba53ba0a
//     flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_phase1.py and
//     .../kernels/dynamic/kernel.py (the W4A8 MX grouped FC1/FC2 phases, their
//     8-column-per-warp MMAs, their MXFP8 intermediate workspace and their
//     4-lane butterfly requantization epilogue), .../kernels/relu2.py plus
//     tests/experimental/b12x/test_moe_clamped_relu2.py (the CLAMPED_RELU2
//     specialization). That tree has no path that consumes an un-repacked
//     checkpoint bank, so the phases are re-expressed here in CUDA rather than
//     copied; the vendored CUTLASS SM120 block-scaled atoms
//     (cute/arch/mma_sm120.hpp, cute/atom/mma_traits_sm120.hpp, BSD-3-Clause)
//     encode the identical layouts and were used to cross-check them.
//   * https://github.com/local-inference-lab/flashinfer @84fa0d615efcf8432e3884a4983c3f2909bc15b6
//     flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_phase2.py
//     (source-half with adjacent output strips) inspired FC2's custom 3-slice
//     mapping; this scheduling experiment makes no speed claim.
//
// Our modifications (all of them material, none of them optional):
//   * Resident banks, not repacked tiles or device pointer plans. b12x consumes
//     a pre-packed weight layout plus a token queue the host built. We index the
//     checkpoint's own [E, N, K/2] U8 payload and [E, N, K/32] UE8M0 banks with
//     this tree's device-resident `_m5_align_block_size` output, so nothing is
//     requantized, there is no host plan, no per-token H2D copy, and nothing to
//     go stale on CUDA graph replay.
//   * The checkpoint activation. b12x's CLAMPED_RELU2 squares the FP32 clamp
//     result (`relu_g*relu_g` after `round_satfinite_bf16_f32`); Nano's contract
//     -- the vLLM `mistral_large5` reference, this tree's `_m5_fc1_kernel` and
//     `clamped_relu2_from_fp32` -- rounds the clamp to BF16, squares the ReLU of
//     *that*, rounds that to BF16 again because BF16 is what the intermediate
//     stores, and takes the MX group scale over those BF16 values.
//     `clamped_relu2_bf16` below is that function.
//   * Zero-block sentinel. The donor's UE8M0 encoder leaves a zero block at byte
//     0; this tree's activation contract (`pow2_ceil_scale_u8`,
//     `_m5_act_quant_kernel`) stores byte 127 so a dead block multiplies by
//     exactly 1.0. `mxfp8_group_scale` keeps this tree's rule, which is what
//     makes the input and the intermediate obey one quantization rule.
//   * Invalid routes. Any id outside [0, E) (EP/DP padding uses -1) goes to the
//     aligner's reserved bucket, which surfaces as expert id -1: it must
//     contribute exactly zero and must never address a bank. Operands are
//     neutralized instead of the control flow (the MMA needs all 32 lanes), and
//     the zero partial is stored rather than skipped, so the combine never reads
//     uninitialized memory.
//   * Fixed geometry, exact tiling. Everything divides: 768/128 and 4096/128
//     scale groups, 4096/256 and 768/256 column tiles, exactly one UE8M0 group
//     per warp, and both scale banks are word addressable (768/32 = 24 and
//     4096/32 = 128 are multiples of 4), so there is no tail branch anywhere in
//     the hot path.
//   * Each warp gathers its activation fragments from global memory. The
//     resulting traffic and throughput still need measurement on hardware.
// ---------------------------------------------------------------------------
#pragma once

#include <sgl_kernel/tensor.h>  // TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // RuntimeCheck

#include <sgl_kernel/utils.cuh>  // LaunchKernel, bf16_t

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace m5pf {

// Tiling. One CTA is kTileM = 32 sorted pairs == exactly ONE aligner block
// (called with block_m 32), so the whole tile shares that block's expert id and
// one set of weight fragments; the block splits into two kSubM = 16-row MMA
// subtiles. kTileN = 8 warps x one 32-column UE8M0 group.
constexpr uint32_t kTileM = 32;
constexpr uint32_t kSubM = 16;  // one MMA m16n8k32 subtile == half an aligner block
constexpr uint32_t kWarps = 8;
constexpr uint32_t kWarpN = 32;  // one MX scale group per warp
constexpr uint32_t kTileN = kWarps * kWarpN;
constexpr uint32_t kThreads = kWarps * 32;
constexpr uint32_t kSubtiles = kTileM / kSubM;  // 2
constexpr uint32_t kNtok = kWarpN / 8;          // 4 MMA n-tiles per warp
constexpr uint32_t kKGroup = 128;               // 4 MMA k-blocks per scale word
constexpr uint32_t kKtok = kKGroup / 32;        // 4
constexpr uint32_t kCThreads = 256;

/// D += A(e4m3, 16x32) * B(e2m1 in 8-bit containers, 32x8), UE8M0 block-32
/// scales, FP32 accumulate. Donor `mxfp8_mma_m16n8k32_f32_e2m1`, same string.
///
/// Operand layout (PTX ISA 8.7 "Matrix Fragments for mma.m16n8k32" for the
/// 8-bit container kinds, cross-checked against CUTLASS's SM120 block-scaled
/// traits; g = lane>>2, t = lane&3):
///   a0 = A[g][t*4 + 0..3]      a1 = A[g+8][t*4 + 0..3]
///   a2 = A[g][t*4 + 16..19]    a3 = A[g+8][t*4 + 16..19]
///   b0 = B[k = t*4 + 0..3][col = g]    b1 = same k + 16
///   c0/c1 = D[g][t*2 + 0/1]    c2/c3 = D[g+8][t*2 + 0/1]
/// and a 4-bit operand occupies one byte with its payload in bits 5:2.
///
/// Scale layout (PTX ISA "Block Scaling for mma.sync"; scale_vec::1X gives one
/// UE8M0 per 32-element block, so scale_A is 16x1 and scale_B is 1x8 here):
/// {byte-id, thread-id} selects which byte of which lane's 32-bit scale operand
/// is used. With thread-id 0 the suppliers are lane 4g+0 for A row g, lane 4g+1
/// for A row g+8, and lane 4n+0 for B column n; byte-id is the byte index, i.e.
/// the k-block index inside the four block-scaled MMAs of a 128-wide K group.
/// One 32-bit scale load per row therefore feeds all four MMAs of the group.
__device__ __forceinline__ void qmma_e4m3_e2m1(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb,
    uint32_t byte_id) {
  const uint16_t bid = static_cast<uint16_t>(byte_id);
  const uint16_t tid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0),
        "r"(a1),
        "r"(a2),
        "r"(a3),
        "r"(b0),
        "r"(b1),
        "r"(sfa),
        "h"(bid),
        "h"(tid),
        "r"(sfb),
        "h"(bid),
        "h"(tid));
}

/// Four E2M1 nibbles (one uint16: element 2i in byte i/2's low nibble, the
/// checkpoint's OCP packing) into one QMMA operand register: four 8-bit
/// containers with the payload in bits 5:2, so each nibble moves up two bits
/// inside its own byte -- donor `e2m1x8_to_qmma_e2m1x8` and CUTLASS
/// `fp4_shift_B` spell the same thing as a per-nibble `<< 2`. Written as masked
/// shifts of the whole word: one shift per nibble position, no extract.
__device__ __forceinline__ uint32_t spread_e2m1_x4(uint32_t packed) {
  return ((packed << 2) & 0x0000003Cu) | ((packed << 6) & 0x00003C00u) | ((packed << 10) & 0x003C0000u) |
         ((packed << 14) & 0x3C000000u);
}

/// UE8M0 encode of one activation block: ceil-to-power-of-two of `amax/448` as a
/// scale byte by integer exponent arithmetic (never `lg2.approx`, so it is
/// bit-exact with `pow2_ceil_scale_u8` and `_m5_act_quant_kernel`), with this
/// tree's zero-block sentinel: a block that is all zeros gets byte 127
/// (multiplier 1.0) and payload 0, not the donor's byte 0.
__device__ __forceinline__ uint32_t mxfp8_group_scale(float amax) {
  const uint32_t bits = __float_as_uint(amax / 448.0f);
  const uint32_t biased = (bits >> 23) & 0xFFu;
  const bool messy = (bits & 0x7FFFFFu) != 0u && biased > 0u;
  const uint32_t exp = biased + (messy ? 1u : 0u);
  const uint32_t clamped = min(max(exp, 1u), 254u);
  return amax > 0.0f ? clamped : 127u;
}

__device__ __forceinline__ float ue8m0_pow2(uint32_t byte) {
  return __uint_as_float(byte << 23);  // bytes [1,254] -> [2^-126, 2^127]
}

/// Four float32 -> four packed E4M3 bytes (v0 in the low byte), RN, saturating.
/// Donor `cvt_f32x4_to_e4m3x4`, the same two `cvt.rn.satfinite.e4m3x2.f32`.
__device__ __forceinline__ uint32_t cvt_e4m3x4(float v0, float v1, float v2, float v3) {
  uint32_t out;
  asm("{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\tmov.b32 %0, {lo, hi};\n\t}"
      : "=r"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return out;
}

/// The checkpoint activation: FP32 pre-activation (never pre-rounded), FP32
/// `c * tanh(pre / c)`, ONE round to BF16, then the squared ReLU of that BF16
/// value, rounded once more because BF16 is what the intermediate stores and the
/// group scale must see. Same function as `_m5_fc1_kernel` /
/// `clamped_relu2_from_fp32`; `tanhf` is libdevice's accurate one (the JIT adds
/// no `--use_fast_math`), so none of the stability branching the Triton kernel
/// needs for its exp quotient applies. Written as `c <= 0 -> 0` so a NaN
/// pre-activation (a UE8M0 byte 255 in a checkpoint scale) stays NaN, exactly as
/// `square(relu(clamped))` does in the torch reference and the grouped kernel.
__device__ __forceinline__ float clamped_relu2_bf16(float pre, float clamp_value) {
  const float c = __bfloat162float(__float2bfloat16_rn(clamp_value * tanhf(pre / clamp_value)));
  return c <= 0.0f ? 0.0f : __bfloat162float(__float2bfloat16_rn(c * c));
}

/// A resident expert bank: payload [E, N, K/2] U8 + UE8M0 [E, N, K/32] U8.
template <uint32_t kN, uint32_t kK>
struct BankView {
  const uint8_t* w;
  const uint8_t* s;

  static_assert((kK / 32) % 4 == 0, "scale rows must be 32-bit word addressable");

  /// The four UE8M0 bytes starting at block `kblk` (a multiple of 4) of weight
  /// row `n` of expert `e`: byte i scales the block at k + 32*i.
  __device__ __forceinline__ uint32_t sf_word(uint32_t e, uint32_t n, uint32_t kblk) const {
    return __ldg(reinterpret_cast<const uint32_t*>(s + size_t(e) * (kN * (kK / 32)) + size_t(n) * (kK / 32) + kblk));
  }

  /// Two packed bytes = four E2M1 elements starting at element `k` (a multiple
  /// of 4) of weight row `n` of expert `e`.
  __device__ __forceinline__ uint32_t packed4(uint32_t e, uint32_t n, uint32_t k) const {
    return __ldg(reinterpret_cast<const uint16_t*>(w + size_t(e) * (kN * (kK / 2)) + size_t(n) * (kK / 2) + (k >> 1)));
  }
};

__device__ __forceinline__ uint32_t load_e4m3(const uint8_t* q, uint32_t row, uint32_t K, uint32_t k) {
  return __ldg(reinterpret_cast<const uint32_t*>(q + size_t(row) * K + k));
}

/// One K group (four block-scaled MMAs, one UE8M0 scale word) of one projection
/// for both 16-row subtiles and this warp's four 8-column n-tiles. `Q`/`SF` are
/// the MXFP8 activation payload and its UE8M0 bank, `ROWS[subtile][row half]`
/// the payload rows (invalid and padding rows already replaced by the tile anchor),
/// `ACC[subtile][n tile]` the FP32 accumulators.
template <uint32_t kN, uint32_t kK>
__device__ __forceinline__ void kgroup(
    const BankView<kN, kK>& bank,
    const uint8_t* q,
    const uint8_t* sf,
    const int32_t (&rows)[kSubtiles][2],  // payload rows, never negative
    uint32_t expert,
    float (&acc)[kSubtiles][kNtok][4],
    uint32_t k0,
    uint32_t n0,
    uint32_t lane) {
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t kblk = k0 >> 5;  // one scale word covers this group's 4 blocks
#pragma unroll
  for (uint32_t nt = 0; nt < kNtok; ++nt) {
    const uint32_t col = n0 + nt * 8u + g;  // this lane's MMA column and scale word
    const uint32_t sfb = bank.sf_word(expert, col, kblk);
#pragma unroll
    for (uint32_t kb = 0; kb < kKtok; ++kb) {
      const uint32_t kk = k0 + kb * 32u + t * 4u;
      const uint32_t b0 = spread_e2m1_x4(bank.packed4(expert, col, kk));
      const uint32_t b1 = spread_e2m1_x4(bank.packed4(expert, col, kk + 16u));
#pragma unroll
      for (uint32_t mi = 0; mi < kSubtiles; ++mi) {
        // thread-id 0: lane 4g+0 supplies A row g, lane 4g+1 supplies A row g+8.
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(sf + size_t(rows[mi][lane & 1u]) * (kK / 32) + kblk);
        qmma_e4m3_e2m1(
            acc[mi][nt][0],
            acc[mi][nt][1],
            acc[mi][nt][2],
            acc[mi][nt][3],
            load_e4m3(q, rows[mi][0], kK, kk),
            load_e4m3(q, rows[mi][1], kK, kk),
            load_e4m3(q, rows[mi][0], kK, kk + 16u),
            load_e4m3(q, rows[mi][1], kK, kk + 16u),
            b0,
            b1,
            sfa,
            sfb,
            kb);
      }
    }
  }
}

/// Everything one CTA needs about its 32-pair tile, indexed by this lane's C
/// fragment: rows lane/4 and lane/4+8 of each 16-row subtile, so two rows per lane
/// and four lanes per row (the column group is the remaining lane bit).
template <uint32_t kExperts>
struct TileRows {
  int32_t expert;                 // bank row to use; never out of range
  uint32_t m0;                    // this tile's first sorted id
  uint32_t sg;                    // this lane's C column group: columns are sg*2 + {0,1}
  int32_t num_padded;             // device value: padded pair count, the tile bound
  bool proceed;                   // uniform: a real expert and at least one live row
  bool real[kSubtiles][2];        // a route of a token, not aligner padding
  int32_t operand[kSubtiles][2];  // A-fragment row: own pair, or the anchor if unusable
  int32_t slot[kSubtiles][2];     // this row's own pair id, which is where stores go
  float weight[kSubtiles][2];     // router weight * routed scaling; zero unless used
};

/// Load the tile's ids, expert, padded count and router weights: no shared memory,
/// no second pass, nothing divergent around the MMA.
///
/// Two kinds of row must neither address a bank nor read scratch nobody wrote:
/// aligner padding (this tree's sentinel is a pair id at or past the padded count,
/// the same test `_m5_fc1_kernel` uses) and invalid routes, which
/// `_m5_align_block_size` parks in the reserved expert id -1. Both take this tile's
/// ANCHOR -- its first slot, live whenever the tile proceeds -- rather than a fixed
/// row 0, so no CTA can read another CTA's uninitialized scratch; and both carry a
/// zero weight, which publishes an exact zero partial without a branch. Sorted ids
/// are pair indices and are only ever range-checked against the host pair count; the
/// expert is a per-tile fact checked against kExperts. `proceed`
/// is false for the reserved bucket and for tiles past the padded count, and it is
/// uniform across the CTA (expert id and padded count are both per-tile), so those
/// CTAs leave together instead of diverging around a collective instruction. Stores
/// always go to `slot` (the row's own pair id, in range for every real slot) and
/// only ever read `operand`, so a substituted operand can never redirect a store.
template <uint32_t kExperts>
__device__ __forceinline__ bool tile_prologue(
    TileRows<kExperts>& rows,  //
    uint32_t pair_tile,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    int32_t num_pairs,
    const float* __restrict__ wts,
    float scaling,
    uint32_t lane) {
  // C fragment rows are lane/4 and lane/4+8 of each 16-row subtile (the column
  // group is lane%4 and is only used by the stores below), so `row` walks the two
  // subtiles' two row halves and every lane of a row agrees on the columns it owns.
  const uint32_t row = lane >> 2, sg = lane & 3u;
  // Two different counts, and they are not interchangeable: `num_pairs` is this
  // call's (token, slot) count, known on the host and the test `_m5_fc1_kernel` uses
  // to recognise a padding slot (`_m5_align_block_size` fills those with exactly
  // `topk_ids.numel()`, which is < the padded count, so testing the padded count
  // here would call a padding slot real and store out of bounds). The padded count
  // is the device-side tile bound, and reading it here rather than passing it is
  // what keeps the launch free of a host sync.
  const uint32_t m0 = pair_tile * kTileM;
  const int32_t num_padded = __ldg(num_post_padded);
  const int32_t expert = __ldg(expert_ids + pair_tile);
  const int32_t anchor = __ldg(sorted_ids + m0);  // in range whenever the tile proceeds
  rows.m0 = m0;
  rows.sg = sg;
  rows.num_padded = num_padded;
  rows.proceed = expert >= 0 && expert < static_cast<int32_t>(kExperts) &&
                 m0 < static_cast<uint32_t>(num_padded);  // the tile's expert, not a pair id
  // No clamp: `expert` only ever reaches a bank address inside the branches that
  // require `proceed`, which already implies 0 <= expert < kExperts.
  rows.expert = expert;
#pragma unroll
  for (uint32_t mi = 0; mi < kSubtiles; ++mi) {
    const uint32_t g = mi * kSubM + row;  // c0/c1 row; c2/c3 is eight lower down
#pragma unroll
    for (uint32_t rh = 0; rh < 2; ++rh) {
      const int32_t id = __ldg(sorted_ids + m0 + g + rh * 8u);
      // `id` indexes (token, slot) pairs -- it is NOT an expert id, so it must
      // never be compared with kExperts: with M > 512 pairs, real routes would be
      // suppressed. Range is the host pair count; expert validity is per tile.
      const bool real = id >= 0 && id < num_pairs;
      const bool use = real && rows.proceed;
      rows.real[mi][rh] = real;
      rows.operand[mi][rh] = use ? id : anchor;
      rows.slot[mi][rh] = id;  // only ever a store target when `real`
      rows.weight[mi][rh] = use ? __ldg(wts + id) * scaling : 0.0f;
    }
  }
  return rows.proceed;
}

/// The FC1 projection tile: 32 pairs by one 256-column slice of the intermediate,
/// one CTA per (pair tile, intermediate column tile) so every intermediate byte and
/// every scale byte has exactly one writer and FC1's work is not repeated per latent
/// tile. The 256-column tile is 8 warps x the 32 columns of exactly one UE8M0 group,
/// which is what lets the epilogue below compute its block-32 scale from a 4-lane
/// butterfly instead of a cross-warp reduction or a second pass through shared.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>
__global__ void __launch_bounds__(kThreads) mxfp8_grouped_fc1(
    const uint8_t* __restrict__ xq,   //           [M, kLatent] E4M3 runtime activations
    const uint8_t* __restrict__ xs,   //           [M, kLatent/32] UE8M0, word addressable
    const uint8_t* __restrict__ w13,  //          [E, kInter, kLatent/2] packed gate|up
    const uint8_t* __restrict__ s13,  //          [E, kInter, kLatent/32]
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    int32_t num_pairs,              //                       M * kTopK, from the shapes: no host sync
    const float* __restrict__ wts,  //             [M, kTopK] contiguous; indexed by pair id
    float clamp_value,
    uint8_t* __restrict__ yq,    //                   [pairs, kInter] E4M3, one writer per byte
    uint8_t* __restrict__ ys) {  //                   [pairs, kInter/32] UE8M0, one writer per byte
  const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  // Each warp owns a different 32-column slice of the CTA's tile -- the same 32
  // pairs, one UE8M0 group each. Without this term all eight warps would compute
  // the same 32 columns and 7/8 of the tile would be left unset, which no numerics
  // test can see: every value it does write is correct.
  const uint32_t col0 = blockIdx.y * kTileN + warp * kWarpN;
  TileRows<kExperts> rows;
  const bool proceed =
      tile_prologue(rows, blockIdx.x, sorted_ids, expert_ids, num_post_padded, num_pairs, wts, 0.0f, lane);
  int32_t token[kSubtiles][2];
#pragma unroll
  for (uint32_t mi = 0; mi < kSubtiles; ++mi) {
#pragma unroll
    for (uint32_t rh = 0; rh < 2; ++rh) {
      token[mi][rh] = rows.operand[mi][rh] / static_cast<int32_t>(kTopK);  // one id, top_k rows
    }
  }
  const uint32_t group = col0 / kWarpN;  // the UE8M0 group this warp's columns belong to
  if (!proceed) {
    // The reserved invalid-route bucket and tiles past the padded count publish a
    // zero intermediate rather than leaving the region unset, which is what
    // `_m5_fc1_kernel` does for the same rows: the FC2 kernel reads its operands
    // without a validity branch, and compute-sanitizer's initcheck never sees a
    // read of uninitialized bytes. Payload zero, scale byte 127 (== 2^0).
#pragma unroll
    for (uint32_t mi = 0; mi < kSubtiles; ++mi) {
#pragma unroll
      for (uint32_t rh = 0; rh < 2; ++rh) {
        if (!rows.real[mi][rh]) {
          continue;
        }
        uint8_t* const dst = yq + size_t(rows.slot[mi][rh]) * kInter + col0;
#pragma unroll
        for (uint32_t nt = 0; nt < kNtok; ++nt) {
          *reinterpret_cast<uint16_t*>(dst + nt * 8u + rows.sg * 2u) = uint16_t(0);
        }
        if (rows.sg == 0u) {
          ys[size_t(rows.slot[mi][rh]) * (kInter / 32) + group] = uint8_t(127);
        }
      }
    }
    return;
  }
  // N is the projection's output rows and K the reduction width -- which is also
  // the A operand's row stride in bytes, so an FC1/FC2 swap here silently strides
  // activations, weight rows and scale rows by the wrong width.
  const BankView<kInter, kLatent> fc1{w13, s13};
  float acc[kSubtiles][kNtok][4] = {};
  // K is the whole latent: six 128-element scale groups, each with its own UE8M0
  // word, so the K loop is inside one MMA scale group exactly as in FC2.
#pragma unroll
  for (uint32_t k0 = 0; k0 < kLatent; k0 += kKGroup) {
    kgroup(fc1, xq, xs, token, rows.expert, acc, k0, col0, lane);
  }

#pragma unroll
  for (uint32_t mi = 0; mi < kSubtiles; ++mi) {
#pragma unroll
    for (uint32_t rh = 0; rh < 2; ++rh) {
      float amax = 0.0f;
#pragma unroll
      for (uint32_t nt = 0; nt < kNtok; ++nt) {
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
          // The activation replaces the pre-activation, once, in place: the group
          // scale below and the E4M3 payload store must both see the SAME activated
          // value, or the intermediate stores the raw pre-activation scaled by an
          // amax that came from something else.
          acc[mi][nt][rh * 2 + j] = clamped_relu2_bf16(acc[mi][nt][rh * 2 + j], clamp_value);
          if (rows.real[mi][rh]) {  // a dead row's operands are the anchor's: keep it out of the scale
            amax = fmaxf(amax, fabsf(acc[mi][nt][rh * 2 + j]));
          }
        }
      }
      // One row's 32 columns are held by lanes 4t, 4t+1, 4t+2, 4t+3 (same lane/4, one
      // MMA n-tile each), so the amax needs four lanes --
      // and it is a MAX, not a sum: the order does not matter and every lane of the
      // group has to finish with the same UE8M0 byte.
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t sb = mxfp8_group_scale(amax);
      const float inv = 1.0f / ue8m0_pow2(sb);
      if (rows.real[mi][rh]) {
        uint8_t* const dst = yq + size_t(rows.slot[mi][rh]) * kInter + col0;
#pragma unroll
        for (uint32_t nt = 0; nt < kNtok; ++nt) {
          // Two payload bytes per MMA n-tile, at the C fragment's column pair.
          *reinterpret_cast<uint16_t*>(dst + nt * 8u + rows.sg * 2u) = static_cast<uint16_t>(
              cvt_e4m3x4(acc[mi][nt][rh * 2] * inv, acc[mi][nt][rh * 2 + 1] * inv, 0.0f, 0.0f) & 0xFFFFu);
        }
        if (rows.sg == 0u) {  // one lane of the group owns the group's scale byte
          ys[size_t(rows.slot[mi][rh]) * (kInter / 32) + group] = static_cast<uint8_t>(sb);
        }
      }
    }
  }
}

/// The FC2 projection tile: 32 pairs by one 256-column slice of the latent, with K
/// the whole intermediate, launched after the FC1 kernel so every operand is
/// already published (a kernel boundary, not a __syncthreads, is what orders the
/// cross-tile reads). The router weight and the routed scaling factor are applied
/// here, once, in FP32; the partials are FP32 and get reduced in order by the
/// combine kernel, so the sum over slots is independent of CTA order.
// FC2-only launch bound: baseline 136 regs x 256 threads leaves too few of SM120's
// 65,536 for a second resident FC2 block; the second argument targets two. Recheck
// occupancy and timing on device.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>
__global__ void __launch_bounds__(kThreads, 2) mxfp8_grouped_fc2(
    const uint8_t* __restrict__ w2,  //            [E, kLatent, kInter/2] packed down
    const uint8_t* __restrict__ s2,  //            [E, kLatent, kInter/32]
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    int32_t num_pairs,              //                       M * kTopK, from the shapes: no host sync
    const float* __restrict__ wts,  //             [M, kTopK] contiguous; indexed by pair id
    float scaling,
    const uint8_t* __restrict__ yq,  //             [pairs, kInter] E4M3, written by mxfp8_grouped_fc1
    const uint8_t* __restrict__ ys,  //             [pairs, kInter/32]
    float* __restrict__ part) {      //                 [pairs, kLatent] one writer per element
  const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
  constexpr uint32_t kColumnTiles = kLatent / kTileN;
  static_assert(kColumnTiles != 0 && kLatent % kTileN == 0, "kLatent must be a nonzero multiple of kTileN");
  // Transpose the x-fastest physical index so each pair tile's three latent
  // slices are adjacent in launch order (not guaranteed execution order);
  // uint64_t keeps wide grids from wrapping.
  const uint64_t linear = uint64_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const uint32_t pair_tile = static_cast<uint32_t>(linear / kColumnTiles);
  const uint32_t column_tile = static_cast<uint32_t>(linear % kColumnTiles);
  TileRows<kExperts> rows;
  tile_prologue(rows, pair_tile, sorted_ids, expert_ids, num_post_padded, num_pairs, wts, scaling, lane);
  const uint32_t n0 = column_tile * kTileN + warp * kWarpN;  // this warp's 32 columns
  const BankView<kLatent, kInter> fc2{w2, s2};
  float acc[kSubtiles][kNtok][4] = {};  // zeros become the published partials if !proceed
  if (rows.proceed) {
#pragma unroll 1
    for (uint32_t k0 = 0; k0 < kInter; k0 += kKGroup) {
      kgroup(fc2, yq, ys, rows.operand, rows.expert, acc, k0, n0, lane);
    }
  }
#pragma unroll
  for (uint32_t mi = 0; mi < kSubtiles; ++mi) {
#pragma unroll
    for (uint32_t rh = 0; rh < 2; ++rh) {
      if (!rows.real[mi][rh]) {
        continue;  // a padding slot: this row belongs to no token
      }
      // Columns of an 8-wide n-tile are the C fragment's pair sg*2 + {0,1}, i.e. one
      // float2 at nt*4 + sg. Invalid route or out-of-tile row: operands are the
      // anchor's (finite) and the weight is zero, so this publishes an exact zero and
      // the combine never reads an unset partial. FP32 store, no atomics, no ordering
      // requirement beyond the kernel boundary after FC1.
      float2* const dst = reinterpret_cast<float2*>(part + size_t(rows.slot[mi][rh]) * kLatent + n0);
#pragma unroll
      for (uint32_t nt = 0; nt < kNtok; ++nt) {
        dst[nt * 4u + rows.sg] =
            float2{acc[mi][nt][rh * 2] * rows.weight[mi][rh], acc[mi][nt][rh * 2 + 1] * rows.weight[mi][rh]};
      }
    }
  }
}

/// Ordered FP32 slot combine: out[token] = sum_slot part[token*kTopK + slot], one
/// BF16 round, no atomics (the grouped Triton path's `part.sum(dim=1)`). Token rows
/// go in gridDim.x, so the batch is not capped by the 65535 that gridDim.y imposes.
template <uint32_t kLatent, uint32_t kTopK>
__global__ void __launch_bounds__(kCThreads) combine_kernel(const float* __restrict__ part, bf16_t* __restrict__ out) {
  const uint32_t row = blockIdx.x, col = blockIdx.y * kCThreads + threadIdx.x;
  float acc = 0.0f;
#pragma unroll
  for (uint32_t slot = 0; slot < kTopK; ++slot) {
    acc += part[(size_t(row) * kTopK + slot) * kLatent + col];
  }
  reinterpret_cast<__nv_bfloat16*>(out)[size_t(row) * kLatent + col] = __float2bfloat16_rn(acc);
}
}  // namespace m5pf

/// The grouped W4A8 MX expert prefill entry point: MXFP8 activations in (this
/// tree's Triton packer produced them from BF16), [M, kLatent] BF16 out, FP32
/// accumulation and weighting throughout.
template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>
struct Mxfp8ExpertPrefillKernel {
  static void
  run(const tvm::ffi::TensorView xq,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView wts,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post_padded,
      const tvm::ffi::TensorView yq,
      const tvm::ffi::TensorView ys,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView out,
      double clamp_value,
      double routed_scaling_factor) {
    using namespace host;
    using namespace m5pf;

    constexpr int64_t E = kExperts, L = kLatent, N = kInter, KT = kTopK;
    auto M_ = SymbolicSize{"m"};
    auto P_ = SymbolicSize{"pairs"};
    auto C_ = SymbolicSize{"capacity"};
    auto T_ = SymbolicSize{"tiles"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, L}).with_dtype<uint8_t>().with_device(device).verify(xq);
    TensorMatcher({M_, L / 32}).with_dtype<uint8_t>().with_device(device).verify(xs);
    TensorMatcher({E, N, L / 2}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({E, N, L / 32}).with_dtype<uint8_t>().with_device(device).verify(s13);
    TensorMatcher({E, L, N / 2}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({E, L, N / 32}).with_dtype<uint8_t>().with_device(device).verify(s2);
    TensorMatcher({M_, KT}).with_dtype<fp32_t>().with_device(device).verify(wts);
    TensorMatcher({C_}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({T_}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_post_padded);

    // Everything that binds a symbolic size has to run before any unwrap: the
    // scratch and output matchers are what give `pairs` a value.
    TensorMatcher({P_, N}).with_dtype<uint8_t>().with_device(device).verify(yq);
    TensorMatcher({P_, N / 32}).with_dtype<uint8_t>().with_device(device).verify(ys);
    TensorMatcher({P_, L}).with_dtype<fp32_t>().with_device(device).verify(part);
    TensorMatcher({M_, L}).with_dtype<bf16_t>().with_device(device).verify(out);

    const int64_t pairs = P_.unwrap();
    const int64_t m = M_.unwrap();
    const int64_t cap = C_.unwrap();
    // `wts` is indexed by pair id inside the kernels, so it needs exactly one row
    // per (token, slot). The grid bound is a host function of the shapes alone and
    // the padded pair count stays on the device, so there is no host sync: the
    // launches are CUDA-graph capturable and replay-safe when routes change.
    constexpr int64_t kMaxGrid = static_cast<int64_t>(0x7fffffffu);
    RuntimeCheck(
        m >= 1 && pairs == m * KT && m <= kMaxGrid,
        "Mistral 5 MXFP8 expert prefill: wts and the intermediate must hold exactly one row per "
        "(token, slot) pair, and the batch must fit the combine grid");
    RuntimeCheck(
        cap % kTileM == 0 && cap >= pairs && T_.unwrap() == cap / kTileM && cap / kTileM <= kMaxGrid,
        "Mistral 5 MXFP8 expert prefill: the aligner output does not match this kernel's tiling "
        "(capacity must be a whole number of 32-pair tiles, must hold every pair, and must carry "
        "one expert id per tile)");

    // 16B: E4M3 rows and packed weight rows are read as 4-byte fragments out of
    // 16B-aligned rows; 4B: both UE8M0 banks are read as scale words.
    auto aligned = [](const tvm::ffi::TensorView& t, uintptr_t bytes) {
      return (reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes) == 0u;
    };
    RuntimeCheck(
        aligned(xq, 16) && aligned(w13, 16) && aligned(w2, 16) && aligned(yq, 16) && aligned(part, 16) &&
            aligned(out, 16) && aligned(xs, 4) && aligned(s13, 4) && aligned(s2, 4) && aligned(ys, 4),
        "Mistral 5 MXFP8 expert prefill needs 16B-aligned activation/weight banks and 4B-aligned scale banks");

    const DLDevice dev = device.unwrap();
    const auto clamp = static_cast<float>(clamp_value);
    const auto scaling = static_cast<float>(routed_scaling_factor);
    const auto tiles = static_cast<uint32_t>(cap / kTileM);

    // Three ordinary kernels in this stream, in order: one writer per (pair tile,
    // intermediate column tile), then FC2 over its own tiles, then the slot reduce.
    // The boundaries are what order the cross-tile reads of the intermediate, which
    // is why no cross-CTA flag, cooperative launch or host sync appears anywhere.
    LaunchKernel(dim3(tiles, static_cast<uint32_t>(N / kTileN)), kThreads, dev)(
        m5pf::mxfp8_grouped_fc1<kExperts, kLatent, kInter, kTopK>,
        static_cast<const uint8_t*>(xq.data_ptr()),
        static_cast<const uint8_t*>(xs.data_ptr()),
        static_cast<const uint8_t*>(w13.data_ptr()),
        static_cast<const uint8_t*>(s13.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_post_padded.data_ptr()),
        static_cast<int32_t>(pairs),
        static_cast<const float*>(wts.data_ptr()),
        clamp,
        static_cast<uint8_t*>(yq.data_ptr()),
        static_cast<uint8_t*>(ys.data_ptr()));

    LaunchKernel(dim3(tiles, static_cast<uint32_t>(L / kTileN)), kThreads, dev)(
        m5pf::mxfp8_grouped_fc2<kExperts, kLatent, kInter, kTopK>,
        static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const uint8_t*>(s2.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_post_padded.data_ptr()),
        static_cast<int32_t>(pairs),
        static_cast<const float*>(wts.data_ptr()),
        scaling,
        static_cast<const uint8_t*>(yq.data_ptr()),
        static_cast<const uint8_t*>(ys.data_ptr()),
        static_cast<float*>(part.data_ptr()));

    LaunchKernel(dim3(static_cast<uint32_t>(m), static_cast<uint32_t>(L / kCThreads)), kCThreads, dev)(
        m5pf::combine_kernel<kLatent, kTopK>,
        static_cast<const float*>(part.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()));
  }
};

}  // namespace sglang
