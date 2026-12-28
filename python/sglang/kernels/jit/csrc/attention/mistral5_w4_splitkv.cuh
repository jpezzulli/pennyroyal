// SPDX-License-Identifier: Apache-2.0
// SM120 native split-KV reader for LeChonk Nano W4 (16 BF16 heads x 256).
//
// The math follows srt/layers/attention/mistral5_fp8_prefill.py: scale Q in
// FP32 and round it to BF16, dequantize each E4M3FN K/V block with that slot's
// own packed exponent bytes (reconstructed as FP32 multipliers) and round to
// BF16, then accumulate FP32.  The direct-slot
// bounds/NaN-safe staging idea comes from qsa_native_fp4.cuh (modified from
// ZenCompute/ZenQSA@bf89d02, Apache-2.0).  The unnormalized-partial LSE merge
// follows kernels/ops/attention/verify_splitkv.py (Apache-2.0 SGLang).
//
// One CTA is (query row, split), with 16 warps = 16 query heads.  A CTA stages
// only eight K and eight V rows in shared memory, so all 16 heads reuse each
// FP8 load.  Splits are contiguous position ranges, not a reordering or
// compaction of the selected slots.  Partials contain unnormalized FP32
// accumulators, max and normalizer; merge performs the stable FP32 LSE combine.
// No dense gathered K/V temporary is created.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang {
namespace mistral5_w4_splitkv {

constexpr int kHeads = 16;
constexpr int kDim = 256;
constexpr int kKeys = 8;
constexpr int kThreads = kHeads * 32;
constexpr int kRowPitch = kDim + 8;      // 16B-vector loads with bank skew
constexpr int kPartialWidth = kDim + 2;  // acc[256], max, normalizer
constexpr float kLog2e = 1.4426950408f;

struct Params {
  const uint16_t* q;  // BF16 bits, [row, head, dim] with real strides
  int64_t q_row_stride;
  int64_t q_head_stride;
  const uint8_t* k;  // E4M3FN bytes, [slot, 1, dim]
  int64_t k_row_stride;
  const uint8_t* v;
  int64_t v_row_stride;
  const uint8_t* scales;  // [slot, sk0, sk1, sv0, sv1] exponent bytes
  int64_t scale_row_stride;
  const void* slots;  // int32 or int64 [row, 2048]
  int64_t slot_row_stride;
  int64_t slot_col_stride;
  const void* lens;  // int32 or int64 [row]
  int64_t lens_stride;
  float* partial;  // [row, head, split, 258]
  int64_t num_slots;
  int64_t page_size;
  int num_splits;
  float sm_scale;
};

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
  return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ float scale_from_exponent_byte(uint8_t byte) {
  // Bitcast the biased exponent: byte 0 stays exact zero and every code,
  // including 255, is preserved without exp2/log, clamping or normalization.
  const int32_t bits = static_cast<int32_t>(byte) << 23;
  return __int_as_float(bits);
}

__device__ __forceinline__ uint16_t float_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

template <typename T>
__device__ __forceinline__ int64_t load_index(const void* base, int64_t offset) {
  return static_cast<int64_t>(reinterpret_cast<const T*>(base)[offset]);
}

// Eight BF16 values are one 16B shared-memory vector.  The padded row pitch
// keeps the key/output rows from all landing on the same bank phase.
__device__ __forceinline__ void load_bf16x8(const uint16_t* p, float (&x)[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[2 * j] = __uint_as_float((w[j] & 0xFFFFu) << 16);
    x[2 * j + 1] = __uint_as_float(((w[j] >> 16) & 0xFFFFu) << 16);
  }
}

__device__ __forceinline__ void store_bf16x8(uint16_t* p, const uint16_t (&x)[8]) {
  uint4 v;
  v.x = static_cast<uint32_t>(x[0]) | (static_cast<uint32_t>(x[1]) << 16);
  v.y = static_cast<uint32_t>(x[2]) | (static_cast<uint32_t>(x[3]) << 16);
  v.z = static_cast<uint32_t>(x[4]) | (static_cast<uint32_t>(x[5]) << 16);
  v.w = static_cast<uint32_t>(x[6]) | (static_cast<uint32_t>(x[7]) << 16);
  *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ uint64_t load_fp8x8(const uint8_t* p) {
  // Most pool rows are 8B aligned.  Keep a scalar fallback for legal strided
  // views whose row pitch is not, rather than rejecting those views.
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
    return *reinterpret_cast<const uint64_t*>(p);
  }
  uint64_t raw = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    raw |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return raw;
}

__device__ __forceinline__ uint32_t fp8x2_to_f16x2(uint16_t pair) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
  return out;
}

__device__ __forceinline__ void fp8x8_to_float(uint64_t raw, float (&x)[8]) {
  // Every E4M3FN value is exactly representable in FP16; the subsequent FP32
  // scale multiply therefore introduces no additional quantization.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t pair = static_cast<uint16_t>(raw >> (16 * j));
    const uint32_t h = fp8x2_to_f16x2(pair);
    const __half2 f = *reinterpret_cast<const __half2*>(&h);
    x[2 * j] = __half2float(f.x);
    x[2 * j + 1] = __half2float(f.y);
  }
}

__device__ __forceinline__ void store_partial(
    float* partial, int row, int head, int split, int splits, int lane, const float (&acc)[8], float m, float l) {
  const bool empty = !(l > 0.0f);
  const int64_t base = ((static_cast<int64_t>(row) * kHeads + head) * splits + split) * kPartialWidth;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    partial[base + lane * 8 + j] = empty ? 0.0f : acc[j];
  }
  if (lane == 0) {
    partial[base + kDim] = empty ? -CUDART_INF_F : m;
    partial[base + kDim + 1] = empty ? 0.0f : l;
  }
}

// Sixteen warps share the K/V tile.  Within a warp, four lanes own one key;
// each lane accumulates 64 K elements.  The other 28 lanes own the other keys.
// For PV, every lane owns eight output channels and walks the eight keys.
template <typename SlotT, typename LenT>
__global__ void __launch_bounds__(kThreads) attend(Params p) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int head = threadIdx.x >> 5;

  const int64_t length = load_index<LenT>(p.lens, static_cast<int64_t>(row) * p.lens_stride);
  const int visible = length <= 0 ? 0 : (length >= 2048 ? 2048 : static_cast<int>(length));
  const int begin = static_cast<int>((static_cast<int64_t>(visible) * split) / p.num_splits);
  const int end = static_cast<int>((static_cast<int64_t>(visible) * (split + 1)) / p.num_splits);

  if (begin >= end) {
    const float empty_acc[8] = {};
    store_partial(p.partial, row, head, split, p.num_splits, lane, empty_acc, -CUDART_INF_F, 0.0f);
    return;
  }

  __shared__ __align__(16) uint16_t q_s[kHeads][kRowPitch];
  __shared__ __align__(16) uint16_t k_s[kKeys][kRowPitch];
  __shared__ __align__(16) uint16_t v_s[kKeys][kRowPitch];
  __shared__ int64_t slot_s[kKeys];
  __shared__ uint8_t scale_s[kKeys][4];
  __shared__ uint8_t valid_s[kKeys];

  // Q is scaled exactly once, in FP32, before the same BF16 rounding as the
  // direct Triton reference.  Each CTA repeats this small load per split.
  for (int i = threadIdx.x; i < kHeads * kDim; i += kThreads) {
    const int h = i >> 8;
    const int d = i & 255;
    const int64_t offset = static_cast<int64_t>(row) * p.q_row_stride + static_cast<int64_t>(h) * p.q_head_stride + d;
    float x = bf16_to_float(p.q[offset]);
    x = __fmul_rn(x, p.sm_scale);
    x = __fmul_rn(x, kLog2e);
    q_s[h][d] = float_to_bf16(x);
  }
  __syncthreads();

  const int key = lane >> 2;
  const int part = lane & 3;
  float m = -1.0e30f;
  float l = 0.0f;
  float acc[8] = {};

  for (int tile_begin = begin; tile_begin < end; tile_begin += kKeys) {
    // Resolve metadata first.  A position beyond this row's visible range is
    // never read from the slot table.  For an invalid physical ID, neither K/V
    // nor any of its four scale bytes is loaded; reserved-page residue therefore
    // cannot enter a computed address or a dequantization.
    if (threadIdx.x < kKeys) {
      const int k = threadIdx.x;
      const int pos = tile_begin + k;
      bool ok = pos < end;
      int64_t slot = 0;
      if (ok) {
        const int64_t offset =
            static_cast<int64_t>(row) * p.slot_row_stride + static_cast<int64_t>(pos) * p.slot_col_stride;
        slot = load_index<SlotT>(p.slots, offset);
        ok = slot >= 0 && slot >= p.page_size && slot < p.num_slots;
      }
      slot_s[k] = ok ? slot : 0;
      valid_s[k] = ok ? 1 : 0;
      uint8_t scales[4] = {};
      if (ok) {
        const uint8_t* s = p.scales + slot * p.scale_row_stride;
        scales[0] = s[0];
        scales[1] = s[1];
        scales[2] = s[2];
        scales[3] = s[3];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        scale_s[k][j] = scales[j];
      }
    }
    __syncthreads();

    // 512 threads load 8 FP8 bytes each: 256 threads for K and 256 for V.
    // Invalid lanes write zero shared rows without issuing a global load.
    const int item = threadIdx.x;
    const bool is_v = item >= 256;
    const int local = item & 255;
    const int k = local >> 5;
    const int d = (local & 31) * 8;
    uint16_t values[8] = {};
    if (valid_s[k]) {
      const uint8_t* cache = is_v ? p.v : p.k;
      const int64_t stride = is_v ? p.v_row_stride : p.k_row_stride;
      const uint8_t* src = cache + slot_s[k] * stride + d;
      float x[8];
      fp8x8_to_float(load_fp8x8(src), x);
      const float scale = scale_from_exponent_byte(scale_s[k][(is_v ? 2 : 0) + (d >= 128 ? 1 : 0)]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        values[j] = float_to_bf16(__fmul_rn(x[j], scale));
      }
    }
    uint16_t* dst = is_v ? v_s[k] : k_s[k];
    store_bf16x8(dst + d, values);
    __syncthreads();

    // QK: lane groups of four reduce one key's 64-element partial dots.
    float dot = 0.0f;
    const uint16_t* qrow = q_s[head];
    const uint16_t* krow = k_s[key];
#pragma unroll
    for (int d0 = part * 64; d0 < part * 64 + 64; d0 += 8) {
      float qv[8], kv[8];
      load_bf16x8(qrow + d0, qv);
      load_bf16x8(krow + d0, kv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot = __fmaf_rn(qv[j], kv[j], dot);
      }
    }
#pragma unroll
    for (int offset = 1; offset < 4; offset <<= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, offset);
    }
    float score = dot;
    float scores[8];
    float tile_max = -CUDART_INF_F;
#pragma unroll
    for (int k0 = 0; k0 < kKeys; ++k0) {
      scores[k0] = __shfl_sync(0xffffffffu, score, k0 * 4);
      if (!valid_s[k0]) {
        scores[k0] = -CUDART_INF_F;
      }
      tile_max = fmaxf(tile_max, scores[k0]);
    }

    // Online softmax in the exp2 domain.  The initial -1e30 sentinel avoids
    // -inf - -inf on an all-invalid tile, matching the direct reference.
    const float next_max = fmaxf(m, tile_max);
    const float alpha = exp2f(m - next_max);
    float own_p = 0.0f;
    if ((lane & 3) == 0 && valid_s[key]) {
      own_p = exp2f(score - next_max);
    }
    float probabilities[8];
    float probabilities_bf16[8];
    float tile_sum = 0.0f;
#pragma unroll
    for (int k0 = 0; k0 < kKeys; ++k0) {
      probabilities[k0] = __shfl_sync(0xffffffffu, own_p, k0 * 4);
      tile_sum += probabilities[k0];
      // PV uses BF16 probabilities, while the normalizer above uses the
      // unrounded FP32 probabilities, just like the direct reference.
      probabilities_bf16[k0] = bf16_to_float(float_to_bf16(probabilities[k0]));
    }
    l = l * alpha + tile_sum;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = __fmul_rn(acc[j], alpha);
    }
    m = next_max;

#pragma unroll
    for (int k0 = 0; k0 < kKeys; ++k0) {
      float vv[8];
      load_bf16x8(v_s[k0] + lane * 8, vv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] = __fmaf_rn(probabilities_bf16[k0], vv[j], acc[j]);
      }
    }
    // Metadata for the next tile must not overwrite a tile still in use.
    __syncthreads();
  }

  store_partial(p.partial, row, head, split, p.num_splits, lane, acc, m, l);
}

// One thread per output channel.  Empty splits have l == 0 and are skipped,
// so their -inf max never forms -inf - -inf.  All-empty rows return exact zero.
__global__ void __launch_bounds__(kDim) merge(const float* partial, uint16_t* out, int splits) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  const float* base = partial + static_cast<int64_t>(h) * splits * kPartialWidth;
  float m = -CUDART_INF_F;
  bool any = false;
  for (int s = 0; s < splits; ++s) {
    const float* p = base + s * kPartialWidth;
    if (p[kDim + 1] > 0.0f) {
      m = fmaxf(m, p[kDim]);
      any = true;
    }
  }
  float value = 0.0f;
  if (any) {
    float sum = 0.0f;
    float numerator = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float* p = base + s * kPartialWidth;
      const float l = p[kDim + 1];
      if (l > 0.0f) {
        const float w = exp2f(p[kDim] - m);
        sum += w * l;
        numerator += w * p[d];
      }
    }
    if (sum > 0.0f) {
      value = numerator / sum;
    }
  }
  out[static_cast<int64_t>(h) * kDim + d] = float_to_bf16(value);
}

struct Mistral5W4SplitKVKernel {
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView scales,
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView lens,
      tvm::ffi::TensorView partial,
      tvm::ffi::TensorView out,
      int64_t splits,
      double sm_scale,
      int64_t page_size) {
    using namespace host;
    const int64_t rows = q.size(0);
    const int64_t num_slots = k.size(0);
    RuntimeCheck(splits > 0 && splits <= 64, "invalid W4 split count");
    RuntimeCheck(page_size > 0, "W4 page size must be positive");
    RuntimeCheck(v.size(0) == num_slots && scales.size(0) == num_slots, "W4 K/V/scale pool sizes differ");
    RuntimeCheck(is_type<uint8_t>(scales.dtype()), "W4 scale rows must be uint8 exponent bytes");
    RuntimeCheck(partial.numel() == rows * kHeads * splits * kPartialWidth, "W4 partial workspace has the wrong size");
    RuntimeCheck(out.numel() == rows * kHeads * kDim, "W4 output has the wrong size");
    if (rows == 0) {
      return;
    }
    RuntimeCheck(
        (slots.dtype().bits == 32 || slots.dtype().bits == 64) && (lens.dtype().bits == 32 || lens.dtype().bits == 64),
        "W4 slot and length tensors must be int32 or int64");

    Params p{};
    p.q = static_cast<const uint16_t*>(q.data_ptr());
    p.q_row_stride = q.stride(0);
    p.q_head_stride = q.stride(1);
    p.k = static_cast<const uint8_t*>(k.data_ptr());
    p.k_row_stride = k.stride(0);
    p.v = static_cast<const uint8_t*>(v.data_ptr());
    p.v_row_stride = v.stride(0);
    p.scales = static_cast<const uint8_t*>(scales.data_ptr());
    p.scale_row_stride = scales.stride(0);
    p.slots = slots.data_ptr();
    p.slot_row_stride = slots.stride(0);
    p.slot_col_stride = slots.stride(1);
    p.lens = lens.data_ptr();
    p.lens_stride = lens.stride(0);
    p.partial = static_cast<float*>(partial.data_ptr());
    p.num_slots = num_slots;
    p.page_size = page_size;
    p.num_splits = static_cast<int>(splits);
    p.sm_scale = static_cast<float>(sm_scale);

    const cudaStream_t stream = LaunchKernel::resolve_device(q.device());
    const dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(splits));
    const dim3 block(kThreads);
    auto launch = [&](auto slot_tag, auto length_tag) {
      using SlotT = decltype(slot_tag);
      using LenT = decltype(length_tag);
      LaunchKernel(grid, block, stream)(attend<SlotT, LenT>, p);
    };
    if (slots.dtype().bits == 64) {
      if (lens.dtype().bits == 64) {
        launch(int64_t{}, int64_t{});
      } else {
        launch(int64_t{}, int32_t{});
      }
    } else {
      if (lens.dtype().bits == 64) {
        launch(int32_t{}, int64_t{});
      } else {
        launch(int32_t{}, int32_t{});
      }
    }
    LaunchKernel(dim3(static_cast<uint32_t>(rows * kHeads)), dim3(kDim), stream)(
        merge, p.partial, static_cast<uint16_t*>(out.data_ptr()), p.num_splits);
  }
};

}  // namespace mistral5_w4_splitkv
}  // namespace sglang
