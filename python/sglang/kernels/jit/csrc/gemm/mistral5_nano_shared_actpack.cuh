// Mistral 5 Nano shared-expert W4 activation + MXFP8 pack for SM120.
// One warp owns one 32-element UE8M0 group. It reads BF16 up-projection
// output, applies clamped_relu2_torch's FP32 -> BF16 -> squared-ReLU -> BF16
// sequence in registers, and writes the E4M3 payload plus the flat 128x4
// UE8M0 scale layout consumed by FlashInfer b12x. Row zero's CTAs also write
// every padded scale byte as zero, so the launcher needs no memset.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace m5shared {

constexpr uint32_t kThreads = 128;  // four 32-element groups per CTA
constexpr uint32_t kMaxRows = 64;   // W4 x C1..C16
constexpr uint32_t kPaddedRows = 128;

__device__ __forceinline__ float clamped_relu2_bf16(float pre, float clamp_value) {
  // Exact clamped_relu2_torch rounding: FP32 tanh/clamp, one BF16 round,
  // ReLU, BF16 square, then the exact BF16 value in FP32 for quantization.
  const float c = __bfloat162float(__float2bfloat16_rn(clamp_value * tanhf(pre / clamp_value)));
  return c <= 0.0f ? 0.0f : __bfloat162float(__float2bfloat16_rn(c * c));
}

__device__ __forceinline__ uint32_t mxfp8_group_scale(float amax) {
  // pow2_ceil_scale_u8: ceil(amax / 448) to a power of two, with zero -> 127.
  const uint32_t bits = __float_as_uint(amax / 448.0f);
  const uint32_t biased = (bits >> 23) & 0xFFu;
  const bool messy = (bits & 0x7FFFFFu) != 0u && biased > 0u;
  const uint32_t exp = biased + (messy ? 1u : 0u);
  const uint32_t clamped = min(max(exp, 1u), 254u);
  return amax > 0.0f ? clamped : 127u;
}

__device__ __forceinline__ float ue8m0_pow2(uint32_t byte) {
  return __uint_as_float(byte << 23);
}

template <uint32_t K>
__device__ __forceinline__ uint32_t scale_offset(uint32_t row, uint32_t group) {
  static_assert(K == 2048 || K == 4096);
  constexpr uint32_t kGroups = K / 32;
  const uint32_t tile = (row / 128) * (kGroups / 4) + group / 4;
  return tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + group % 4;
}

template <uint32_t K>
__global__ void __launch_bounds__(kThreads) shared_actpack_kernel(
    const bf16_t* __restrict__ x, fp8_e4m3_t* __restrict__ q, uint8_t* __restrict__ xs, int32_t m, float clamp_value) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t row = blockIdx.y;
  const uint32_t group = blockIdx.x * 4u + warp;
  const uint32_t col = group * 32u + lane;
  const float pre = __bfloat162float(x[size_t(row) * K + col]);
  const float activated = clamped_relu2_bf16(pre, clamp_value);

  float amax = fabsf(activated);
#pragma unroll
  for (uint32_t offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  }
  const uint32_t scale_u8 = mxfp8_group_scale(amax);
  if (lane == 0) {
    xs[scale_offset<K>(row, group)] = static_cast<uint8_t>(scale_u8);
  }

  const float scaled = activated * (1.0f / ue8m0_pow2(scale_u8));
  const float next = __shfl_down_sync(0xffffffffu, scaled, 1);
  if ((lane & 1u) == 0) {
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(next), "f"(scaled));
    *reinterpret_cast<uint16_t*>(q + size_t(row) * K + col) = packed;
  }

  // Only the first real-row CTA writes padding for its four scale groups.
  // Every byte is written exactly once and xs can remain torch.empty.
  if (row == 0) {
    const uint32_t padding_values = 4u * (kPaddedRows - static_cast<uint32_t>(m));
    for (uint32_t i = threadIdx.x; i < padding_values; i += kThreads) {
      const uint32_t padding_row = static_cast<uint32_t>(m) + (i >> 2);
      const uint32_t padding_group = blockIdx.x * 4u + (i & 3u);
      xs[scale_offset<K>(padding_row, padding_group)] = 0;
    }
  }
}

template <uint32_t K>
struct NanoSharedActpackKernel {
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView q, tvm::ffi::TensorView xs, double clamp_value) {
    using namespace host;
    static_assert(K == 2048 || K == 4096);
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_strides({K, 1}).with_device(device).verify(x);
    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_strides({K, 1}).with_device(device).verify(q);
    const int64_t m = M.unwrap();
    RuntimeCheck(
        m >= 4 && m <= kMaxRows && m % 4 == 0, "Nano shared activation packing requires W4 rows M=4..64, got ", m);
    RuntimeCheck(
        std::isfinite(clamp_value) && clamp_value > 0.0,
        "Nano shared activation packing requires a positive finite clamp");
    const int64_t padded_rows = ((m + 127) / 128) * 128;
    TensorMatcher({padded_rows * (K / 32)}).with_dtype<uint8_t>().with_strides({1}).with_device(device).verify(xs);

    const DLDevice dev = device.unwrap();
    LaunchKernel(dim3(K / 128, static_cast<uint32_t>(m)), kThreads, dev)(
        m5shared::shared_actpack_kernel<K>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<fp8_e4m3_t*>(q.data_ptr()),
        static_cast<uint8_t*>(xs.data_ptr()),
        static_cast<int32_t>(m),
        static_cast<float>(clamp_value));
  }
};

}  // namespace m5shared
}  // namespace sglang
