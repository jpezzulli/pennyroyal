// SPDX-License-Identifier: Apache-2.0
// SM120 Nano W4 fused K/V quantization, payload/exponent stores and index-K
// scatter.  One warp owns one input row; all offsets and row pitches are
// int64_t so long-context slot and byte addresses cannot wrap.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang {
namespace mistral5_w4_store {

constexpr int kDim = 256;
constexpr int kIndexDim = 128;
constexpr int kIndexPage = 64;
constexpr int kPackedPageBytes = kIndexPage * (kIndexDim + 4);
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

struct Params {
  const uint16_t* k;  // BF16 [row, 1, 256], real row pitch in elements
  int64_t k_row_stride;
  const uint16_t* v;
  int64_t v_row_stride;
  const void* loc;  // int32/int64 [row]
  int64_t loc_stride;
  const uint8_t* index_k;  // uint8 [row, 128], byte pitch
  int64_t index_k_row_stride;
  const uint8_t* index_scale;  // FP32 bits [row] or [row,1]
  int64_t index_scale_stride;  // elements
  uint8_t* k_out;              // uint8 [slot, 1, 256], byte pitch
  int64_t k_out_row_stride;
  uint8_t* v_out;
  int64_t v_out_row_stride;
  uint8_t* kv_scales;  // [slot, 4], byte pitch
  int64_t kv_scale_row_stride;
  uint8_t* index_packed;  // [page, 64*(128+4)], byte pitch
  int64_t index_page_stride;
  int64_t rows;
  int64_t num_slots;
  int64_t num_index_slots;
  float amax_floor;
};

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
  return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ float max_nan(float a, float b) {
  // torch.amax propagates NaN; fmaxf alone would discard it.
  return (a != a || b != b) ? CUDART_NAN_F : fmaxf(a, b);
}

template <typename T>
__device__ __forceinline__ int64_t load_index(const void* base, int64_t offset) {
  return static_cast<int64_t>(reinterpret_cast<const T*>(base)[offset]);
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float (&x)[4]) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const uint32_t w0 = raw.x;
    const uint32_t w1 = raw.y;
    x[0] = __uint_as_float((w0 & 0xFFFFu) << 16);
    x[1] = __uint_as_float((w0 >> 16) << 16);
    x[2] = __uint_as_float((w1 & 0xFFFFu) << 16);
    x[3] = __uint_as_float((w1 >> 16) << 16);
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = bf16_to_float(p[j]);
    }
  }
}

__device__ __forceinline__ uint32_t load_u32(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
    return *reinterpret_cast<const uint32_t*>(p);
  }
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ void store_u32(uint8_t* p, uint32_t value) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
    *reinterpret_cast<uint32_t*>(p) = value;
    return;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    p[j] = static_cast<uint8_t>(value >> (8 * j));
  }
}

// cvt.rn.satfinite is the E4M3FN round-to-nearest, clamp-to-448 conversion
// used by torch's float8_e4m3fn cast after the reference clamp.
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t value;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(value) : "f"(hi), "f"(lo));
  return value;
}

__device__ __forceinline__ uint32_t fp8x4(float x0, float x1, float x2, float x3) {
  const uint16_t lo = f32x2_to_e4m3x2(x0, x1);
  const uint16_t hi = f32x2_to_e4m3x2(x2, x3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <typename LocT>
__global__ void __launch_bounds__(kThreads) store(Params p) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (row >= p.rows) {
    return;
  }

  const int64_t loc = load_index<LocT>(p.loc, row * p.loc_stride);
  // MHA's store_cache is always-on about this bound, even when the optional
  // async probe is disabled.  Keep that error behavior in the fused writer.
  assert(loc >= 0 && loc < p.num_slots);
  const bool kv_valid = loc >= 0 && loc < p.num_slots;
  const bool index_valid = kv_valid && loc >= kIndexPage && loc < p.num_index_slots;
  const int64_t index_page = index_valid ? (loc >> 6) : 0;
  // scratch_addressing: invalid locations use one reserved-page row per input
  // row (row % 64), rather than colliding on row zero or the last live page.
  const int64_t index_offset = index_valid ? (loc & 63) : (row & 63);
  const int64_t kv_slot = kv_valid ? loc : (row & 63);

  uint8_t* index_page_base = p.index_packed + index_page * p.index_page_stride;
  const uint8_t* index_src = p.index_k + row * p.index_k_row_stride + lane * 4;
  uint8_t* index_dst = index_page_base + index_offset * kIndexDim + lane * 4;
  store_u32(index_dst, load_u32(index_src));
  if (lane == 0) {
    const uint8_t* scale_src = p.index_scale + row * p.index_scale_stride * 4;
    uint8_t* scale_dst = index_page_base + kIndexPage * kIndexDim + index_offset * 4;
    store_u32(scale_dst, load_u32(scale_src));
  }

  uint8_t* k_out = p.k_out + kv_slot * p.k_out_row_stride;
  uint8_t* v_out = p.v_out + kv_slot * p.v_out_row_stride;
  uint8_t* scales = p.kv_scales + kv_slot * p.kv_scale_row_stride;

#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const uint16_t* src = side == 0 ? p.k : p.v;
    const int64_t src_stride = side == 0 ? p.k_row_stride : p.v_row_stride;
    uint8_t* out = side == 0 ? k_out : v_out;
#pragma unroll
    for (int block = 0; block < 2; ++block) {
      const uint16_t* row_src = src + row * src_stride + block * 128 + lane * 4;
      float x[4];
      load_bf16x4(row_src, x);
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        amax = max_nan(amax, fabsf(x[j]));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
      }
      amax = max_nan(amax, p.amax_floor);
      // quantize_kv: amax/448, round the exponent up, and preserve zero.
      const float raw = __fmul_rn(amax, 0.002232142857142857f);
      const uint32_t raw_bits = __float_as_uint(raw);
      const uint32_t scale_bits = (raw_bits + 0x007fffffu) & 0x7f800000u;
      const float scale = __uint_as_float(scale_bits);
      const float reciprocal = scale > 0.0f ? __frcp_rn(scale) : 0.0f;
      if (lane == 0) {
        scales[side * 2 + block] = static_cast<uint8_t>(scale_bits >> 23);
      }
      const uint32_t packed = fp8x4(
          __fmul_rn(x[0], reciprocal),
          __fmul_rn(x[1], reciprocal),
          __fmul_rn(x[2], reciprocal),
          __fmul_rn(x[3], reciprocal));
      // store_cache reserves physical slot 0 for padded K/V payload writes;
      // exponent and index scratch rows still follow their own mappings.
      if (loc != 0) {
        store_u32(out + block * 128 + lane * 4, packed);
      }
    }
  }
}

struct Mistral5W4StoreKernel {
  static void
  run(tvm::ffi::TensorView k,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView loc,
      tvm::ffi::TensorView index_k,
      tvm::ffi::TensorView index_scale,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView kv_scales,
      tvm::ffi::TensorView index_packed,
      double scale_floor,
      int64_t size_limit) {
    using namespace host;
    const int64_t rows = k.size(0);
    const int64_t num_slots = k_cache.size(0);
    const int64_t num_pages = index_packed.size(0);
    RuntimeCheck(rows >= 0 && v.size(0) == rows && loc.size(0) == rows, "W4 K/V/location row counts differ");
    RuntimeCheck(index_k.size(0) == rows && index_scale.size(0) == rows, "W4 index row counts differ");
    RuntimeCheck(k.ndim() == 2 || (k.ndim() == 3 && k.size(1) == 1), "W4 K must be [rows,256] or [rows,1,256]");
    RuntimeCheck(v.ndim() == 2 || (v.ndim() == 3 && v.size(1) == 1), "W4 V must be [rows,256] or [rows,1,256]");
    RuntimeCheck(
        k.size(k.ndim() - 1) == kDim && v.size(v.ndim() - 1) == kDim && k.stride(k.ndim() - 1) == 1 &&
            v.stride(v.ndim() - 1) == 1,
        "W4 K/V feature axes must be contiguous 256-wide rows");
    RuntimeCheck(
        k.dtype().code == kDLBfloat && k.dtype().bits == 16 && v.dtype().code == kDLBfloat && v.dtype().bits == 16,
        "W4 K/V inputs must be BF16");
    RuntimeCheck(
        (loc.dtype().bits == 32 || loc.dtype().bits == 64) && index_k.dtype().bits == 8 &&
            index_k.size(1) == kIndexDim && index_k.stride(1) == 1 && is_type<float>(index_scale.dtype()),
        "W4 index inputs have unsupported dtypes or layout");
    RuntimeCheck(
        k_cache.ndim() == 3 && v_cache.ndim() == 3 && k_cache.size(0) == num_slots && v_cache.size(0) == num_slots &&
            k_cache.size(1) == 1 && v_cache.size(1) == 1 && k_cache.size(2) == kDim && v_cache.size(2) == kDim &&
            k_cache.stride(2) == 1 && v_cache.stride(2) == 1 && is_type<uint8_t>(k_cache.dtype()) &&
            is_type<uint8_t>(v_cache.dtype()),
        "W4 K/V caches must be uint8 [slots,1,256] rows");
    RuntimeCheck(
        kv_scales.size(0) >= num_slots && kv_scales.size(1) == 4 && kv_scales.stride(1) == 1 &&
            is_type<uint8_t>(kv_scales.dtype()),
        "W4 KV scales must be uint8 [slots,4]");
    RuntimeCheck(
        index_packed.ndim() == 2 && index_packed.size(1) == kPackedPageBytes && index_packed.stride(1) == 1 &&
            is_type<uint8_t>(index_packed.dtype()) && num_pages * kIndexPage >= num_slots,
        "W4 index cache must be packed 64-token pages");
    RuntimeCheck(scale_floor >= 0.0 && std::isfinite(scale_floor), "W4 scale floor must be finite and nonnegative");
    RuntimeCheck(size_limit > 0 && size_limit <= num_slots, "W4 size_limit must be within the MHA payload rows");
    if (rows == 0) {
      return;
    }

    Params p{};
    p.k = static_cast<const uint16_t*>(k.data_ptr());
    p.k_row_stride = k.stride(0);
    p.v = static_cast<const uint16_t*>(v.data_ptr());
    p.v_row_stride = v.stride(0);
    p.loc = loc.data_ptr();
    p.loc_stride = loc.stride(0);
    p.index_k = static_cast<const uint8_t*>(index_k.data_ptr());
    p.index_k_row_stride = index_k.stride(0);
    p.index_scale = static_cast<const uint8_t*>(index_scale.data_ptr());
    p.index_scale_stride = index_scale.stride(0);
    p.k_out = static_cast<uint8_t*>(k_cache.data_ptr());
    p.k_out_row_stride = k_cache.stride(0);
    p.v_out = static_cast<uint8_t*>(v_cache.data_ptr());
    p.v_out_row_stride = v_cache.stride(0);
    p.kv_scales = static_cast<uint8_t*>(kv_scales.data_ptr());
    p.kv_scale_row_stride = kv_scales.stride(0);
    p.index_packed = static_cast<uint8_t*>(index_packed.data_ptr());
    p.index_page_stride = index_packed.stride(0);
    p.rows = rows;
    p.num_slots = size_limit;
    p.num_index_slots = num_pages * kIndexPage;
    p.amax_floor = static_cast<float>(448.0 * scale_floor);

    const cudaStream_t stream = LaunchKernel::resolve_device(k.device());
    const int64_t grid = (rows + kWarps - 1) / kWarps;
    RuntimeCheck(grid <= 0xffffffffLL, "W4 store grid is too large");
    auto launch = [&](auto loc_tag) {
      using LocT = decltype(loc_tag);
      LaunchKernel(dim3(static_cast<uint32_t>(grid)), dim3(kThreads), stream)(store<LocT>, p);
    };
    if (loc.dtype().bits == 64) {
      launch(int64_t{});
    } else {
      launch(int32_t{});
    }
  }
};

}  // namespace mistral5_w4_store
}  // namespace sglang
