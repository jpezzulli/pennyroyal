// SPDX-License-Identifier: Apache-2.0
// Nano DSA Q/K: five independent 128-wide E4M3FN blocks per row in one
// launch. Warps 0..3 quantize the four index Q heads; warp 4 quantizes K.
// R is the verify W*B row product; the four index heads and five warps per
// CTA are independent of verify W.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang {
namespace mistral5_dsa_qk {

constexpr int kDim = 128;
constexpr int kHeads = 4;
constexpr int kThreads = 5 * 32;

struct Params {
  const uint16_t* q;
  const uint16_t* k;
  uint8_t* q_fp8;
  float* q_scale;
  uint8_t* k_fp8;
  float* k_scale;
};

__device__ __forceinline__ float bf16_to_float(uint16_t x) {
  return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ float max_nan(float a, float b) {
  return (a != a || b != b) ? CUDART_NAN_F : fmaxf(a, b);
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float (&x)[4]) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    x[0] = __uint_as_float((raw.x & 0xffffu) << 16);
    x[1] = __uint_as_float((raw.x >> 16) << 16);
    x[2] = __uint_as_float((raw.y & 0xffffu) << 16);
    x[3] = __uint_as_float((raw.y >> 16) << 16);
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = bf16_to_float(p[j]);
    }
  }
}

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

__device__ __forceinline__ float quantize_value(float x, float scale) {
  // Division (not a reciprocal multiply) is part of the reference contract.
  float y = __fdiv_rn(x, scale);
  // Comparisons preserve signed zero and NaN, like torch.clamp.
  y = y > 448.0f ? 448.0f : y;
  y = y < -448.0f ? -448.0f : y;
  return y;
}

__device__ __forceinline__ void quantize_block(const uint16_t* src, uint8_t* dst, float* scale_out, int lane) {
  float x[4];
  load_bf16x4(src + lane * 4, x);
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    amax = max_nan(amax, fabsf(x[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  }
  amax = max_nan(amax, 1.0e-10f);
  const float raw_scale = __fdiv_rn(amax, 448.0f);
  const uint32_t raw_bits = __float_as_uint(raw_scale);
  const uint32_t scale_bits = (raw_bits + 0x007fffffu) & 0x7f800000u;
  const float scale = __uint_as_float(scale_bits);
  if (lane == 0) {
    *scale_out = scale;
  }
  const uint32_t packed = fp8x4(
      quantize_value(x[0], scale),
      quantize_value(x[1], scale),
      quantize_value(x[2], scale),
      quantize_value(x[3], scale));
  *reinterpret_cast<uint32_t*>(dst + lane * 4) = packed;
}

__global__ void __launch_bounds__(kThreads) quantize(Params p) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x;
  if (warp < kHeads) {
    const int block = row * kHeads + warp;
    quantize_block(p.q + block * kDim, p.q_fp8 + block * kDim, p.q_scale + block, lane);
  } else {
    quantize_block(p.k + row * kDim, p.k_fp8 + row * kDim, p.k_scale + row, lane);
  }
}

struct Mistral5DsaQkKernel {
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView q_fp8,
      tvm::ffi::TensorView q_scale,
      tvm::ffi::TensorView k_fp8,
      tvm::ffi::TensorView k_scale) {
    using namespace host;
    const int64_t rows = k.size(0);
    const bool supported_rows = rows >= 2 && rows <= 128;
    RuntimeCheck(
        supported_rows && q.ndim() == 3 && k.ndim() == 2 && q.size(0) == rows && q.size(1) == kHeads &&
            q.size(2) == kDim && k.size(1) == kDim && q.is_contiguous() && k.is_contiguous(),
        "Nano Q/K must be contiguous BF16 [R,4,128]/[R,128], R=2..128");
    RuntimeCheck(
        q.dtype().code == kDLBfloat && q.dtype().bits == 16 && k.dtype().code == kDLBfloat && k.dtype().bits == 16,
        "Nano Q/K inputs must be BF16");
    RuntimeCheck(
        q_fp8.ndim() == 2 && q_fp8.size(0) == rows * kHeads && q_fp8.size(1) == kDim && q_fp8.is_contiguous() &&
            k_fp8.ndim() == 2 && k_fp8.size(0) == rows && k_fp8.size(1) == kDim && k_fp8.is_contiguous() &&
            is_type<fp8_e4m3_t>(q_fp8.dtype()) && is_type<fp8_e4m3_t>(k_fp8.dtype()),
        "Nano FP8 outputs have unsupported shapes or layout");
    RuntimeCheck(
        q_scale.ndim() == 2 && q_scale.size(0) == rows * kHeads && q_scale.size(1) == 1 && q_scale.is_contiguous() &&
            k_scale.ndim() == 2 && k_scale.size(0) == rows && k_scale.size(1) == 1 && k_scale.is_contiguous() &&
            is_type<float>(q_scale.dtype()) && is_type<float>(k_scale.dtype()),
        "Nano scales must be contiguous FP32 [4R,1]/[R,1]");

    Params p{};
    p.q = static_cast<const uint16_t*>(q.data_ptr());
    p.k = static_cast<const uint16_t*>(k.data_ptr());
    p.q_fp8 = static_cast<uint8_t*>(q_fp8.data_ptr());
    p.q_scale = static_cast<float*>(q_scale.data_ptr());
    p.k_fp8 = static_cast<uint8_t*>(k_fp8.data_ptr());
    p.k_scale = static_cast<float*>(k_scale.data_ptr());
    const cudaStream_t stream = LaunchKernel::resolve_device(q.device());
    LaunchKernel(dim3(static_cast<uint32_t>(rows)), dim3(kThreads), stream)(quantize, p);
  }
};

}  // namespace mistral5_dsa_qk
}  // namespace sglang
