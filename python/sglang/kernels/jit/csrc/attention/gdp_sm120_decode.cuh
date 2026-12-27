// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX PRO 6000 / GB202) fused Gated Delta Product (GDP) decode step for
// Mistral 5 / LeChonk 95B TP1 and Nano TP2: replaces the FP32 gate math and the
// n*T expanded FLA recurrence of ``Mistral5GDPAttnBackend.forward_decode`` (``gdp_gates`` +
// ``gdp_expand_to_gdn`` + ``fused_recurrent_gated_delta_rule_update``) with one
// kernel that holds the FP32 state in registers.
//
// Adapted, with credit, from the published SM120 GDP decode kernel of the
// vLLM-Moet NemoChonk tooling:
//   https://github.com/kacper-daftcode/vLLM-Moet/blob/
//   6a0ab177934ef2ac3577a4ebe6f3d8c15473aa7f/tools/nemochonk_sm120/gdp/
//   nemochonk_gdp_sm120.cu
//   (``gdp_decode_fp32_kernel``, Apache-2.0), pinned at commit
//   6a0ab177934ef2ac3577a4ebe6f3d8c15473aa7f. The recurrence, the in-kernel
//   gates, the warp-level state layout (one warp per V row, 4 FP32 per lane) and
//   the shared-memory q/k normalisation are that kernel's; the geometry and the
//   state-slot rules below are this repo's, because the model here differs from
//   the donor's (422B at TP4, 10 local heads, ``slot <= 0`` = null slot).
//
// Modifications vs. the donor kernel:
//   * Fixed geometry: 24 heads at TP1 and 12 local heads at Nano TP2, K=128,
//     V=64, rank 3, ONE token per sequence. SGLANG_GDP_TP2 selects the 12-head
//     instantiation; the default is the unchanged 24-head TP1 instantiation.
//     The token loop (W), the speculative snapshot path (``HAS_SNAP`` /
//     ``snap_slots``), the fused decay lower bound (this repo clamps ``a``
//     upstream, in ``Mistral5GDPMixer._clamp_decay_input``) and the
//     B-dependent 4-vs-8-rows-per-CTA dispatch are gone; one instantiation per
//     head count, always 4 warps / 4 V rows per CTA.
//   * State-slot rules follow this repo's FLA update kernel, not the donor:
//     slot 0 is a real (pool-padding) row and IS addressed, and a slot that is not
//     one -- a negative index (cuda-graph padding) or one past the end of the pool
//     -- computes the output from the ZERO initial state and skips BOTH the state
//     read and the write, so no non-live slot can touch the pool or dangle outside
//     it. The donor's ``slot <= 0: return`` instead skipped the whole CTA, leaving
//     that row's output unwritten, and had no upper bound at all.
//   * Decay is floored at 1e-38, the floor ``gdp_expand_to_gdn`` applies to
//     ``alpha`` before handing ``g`` to FLA, and the softplus knee is 20.0 like
//     ``torch.nn.functional.softplus``'s default, so the FP32 gates match the
//     unfused path. No ``--use_fast_math``: the exact reciprocals/transcendentals
//     keep the FP32 state close to the torch gate math (this kernel is
//     bandwidth-bound, not transcendental-bound).
//   * tvm-ffi host wrapper (``GdpSm120DecodeKernel``) with ``TensorMatcher``
//     shape / stride / dtype / device validation and explicit vector-alignment
//     checks replaces the donor's pybind binding; the recurrent-state slot pitch
//     is taken from ``state.stride(0)`` in int64 (an int32 slot product overflows
//     a big pool), so the kernel updates an envelope-strided pool in place.
//   * Launched through ``host::LaunchKernel``, i.e. on the calling thread's
//     current device and stream, with no allocation, no sync and no
//     error-check-and-retry (a launch that could have advanced the pool is never
//     re-run on the fallback path).
//
// Grid: (B * kHeads * 16) CTAs of 128 threads (4 warps), with kHeads 24 at TP1
// and 12 at TP2. A CTA owns 4 rows of one head's V dimension for one sequence;
// each warp owns one V row and keeps that
// row's 128 K elements as 4 FP32 registers per lane. Q and the three Householder
// vectors are L2-normalised once per CTA in 2 KB of shared memory: warp 0 does Q
// plus the decay / beta scalars, warps 1..3 do K_0..K_2.
//
// 4 V rows per CTA is fixed in both instantiations. The donor's 8-rows-per-CTA
// variant for large batches went out with the speculative path; add it back only
// if big-batch SM120 GDP decode regresses against the FLA path.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace gdp_sm120 {

#ifdef SGLANG_GDP_TP2
constexpr int kHeads = 12;                 // Nano TP2: 12 local of 24 heads
#else
constexpr int kHeads = 24;                 // Nano TP1: all 24 heads
#endif
constexpr int kK = 128;                    // key / query head dim
constexpr int kV = 64;                     // value head dim
constexpr int kRank = 3;                   // Householder rewrites per token
constexpr int kRowsPerCta = 4;             // one warp per V row
constexpr int kChunks = kV / kRowsPerCta;  // CTAs per (sequence, head)
constexpr int kThreads = kRowsPerCta * 32;
constexpr float kDecayFloor = 1e-38f;   // gdp_expand_to_gdn's alpha floor
constexpr float kL2NormEps = 1e-6f;     // the FLA kernels' l2norm eps
constexpr float kSoftplusKnee = 20.0f;  // torch F.softplus default threshold

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, sh);
  }
  return v;
}

__device__ __forceinline__ float bf16_as_f32(const __nv_bfloat16* ptr) {
  const uint16_t raw = *reinterpret_cast<const uint16_t*>(ptr);
  return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ float4 load_bf16x4_as_f4(const __nv_bfloat16* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  float4 r;
  r.x = __uint_as_float((raw.x & 0xFFFFu) << 16);
  r.y = __uint_as_float(raw.x & 0xFFFF0000u);
  r.z = __uint_as_float((raw.y & 0xFFFFu) << 16);
  r.w = __uint_as_float(raw.y & 0xFFFF0000u);
  return r;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

// One GDP decode token of one (sequence, head): apply the decay once, then the
// kRank ordered Householder rewrites, and read the state out with the query after
// the last one. Every input is strided (q/k/v are slices of the conv output, a/b
// of in_proj) and the pool row is updated in place at ``indices[b]``.
__global__ void __launch_bounds__(kThreads) gdp_sm120_decode_kernel(
    const __nv_bfloat16* __restrict__ q,
    int64_t sq_b,
    int64_t sq_h,
    const __nv_bfloat16* __restrict__ k,
    int64_t sk_b,
    int64_t sk_u,
    int64_t sk_h,
    const __nv_bfloat16* __restrict__ v,
    int64_t sv_b,
    int64_t sv_u,
    int64_t sv_h,
    const __nv_bfloat16* __restrict__ a,
    int64_t sa_b,
    const __nv_bfloat16* __restrict__ beta_logits,
    int64_t sb_b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    int64_t st_slot,
    int64_t st_num_slots,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    int64_t so_b,
    int64_t so_h,
    float scale) {
  const int v_chunk = blockIdx.x % kChunks;
  const int bh = blockIdx.x / kChunks;
  const int h = bh % kHeads;
  const int b = bh / kHeads;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v_row = v_chunk * kRowsPerCta + warp;

  // Slot 0 is a real pool row; anything outside [0, st_num_slots) -- a negative
  // cuda-graph padding slot, or a slot past the end of the pool -- is not live:
  // the row is computed from the zero state, no state is read or written, and no
  // pointer is formed outside the pool. Both bounds are device-side, so the slot
  // table is never read back to the host.
  const int64_t slot = static_cast<int64_t>(__ldg(indices + b));
  const bool live = slot >= 0 && slot < st_num_slots;
  float4* state_row = nullptr;
  float4 h4 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (live) {
    float* const head_base = state + slot * st_slot + static_cast<int64_t>(h) * (kV * kK);
    state_row = reinterpret_cast<float4*>(head_base + static_cast<int64_t>(v_row) * kK) + lane;
    h4 = __ldg(reinterpret_cast<const float4*>(state_row));
  }

  __shared__ float4 s_q[32];
  __shared__ float4 s_k[kRank][32];
  __shared__ float s_decay;
  __shared__ float s_beta[kRank];

  if (warp == 0) {
    const float4 qv = load_bf16x4_as_f4(q + b * sq_b + h * sq_h + lane * 4);
    const float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    // L2-normalise with eps INSIDE the sqrt and scale by 1/sqrt(K), as the FLA
    // kernel does to the expanded query.
    const float qinv = scale / sqrtf(qn + kL2NormEps);
    s_q[lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
    if (lane == 0) {
      // g = -exp(A_log) * softplus(a + dt_bias), alpha = exp(g) floored at
      // 1e-38 (the expansion's clamp_min) -- the state is multiplied by alpha.
      const float d = bf16_as_f32(a + b * sa_b + h) + __ldg(dt_bias + h);
      const float sp = (d <= kSoftplusKnee) ? log1pf(expf(d)) : d;
      const float log_g = -expf(__ldg(a_log + h)) * sp;
      s_decay = fmaxf(expf(log_g), kDecayFloor);
    }
    if (lane < kRank) {
      // Row-major (householder, head) inside the row: b is the [B, n * H] gate
      // block of in_proj, contiguous along the row.
      const float bl = bf16_as_f32(beta_logits + b * sb_b + lane * kHeads + h);
      s_beta[lane] = 1.0f / (1.0f + expf(-bl));
    }
  } else {
    const int u = warp - 1;
    const float4 kv = load_bf16x4_as_f4(k + b * sk_b + u * sk_u + h * sk_h + lane * 4);
    const float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    const float kinv = 1.0f / sqrtf(kn + kL2NormEps);
    s_k[u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
  }
  __syncthreads();

  h4.x *= s_decay;
  h4.y *= s_decay;
  h4.z *= s_decay;
  h4.w *= s_decay;

#pragma unroll
  for (int u = 0; u < kRank; ++u) {
    const float4 ku = s_k[u][lane];
    const float dot = warp_sum(h4.x * ku.x + h4.y * ku.y + h4.z * ku.z + h4.w * ku.w);
    const float vv = bf16_as_f32(v + b * sv_b + u * sv_u + h * sv_h + v_row);
    const float dv = (vv - dot) * s_beta[u];
    h4.x = fmaf(dv, ku.x, h4.x);
    h4.y = fmaf(dv, ku.y, h4.y);
    h4.z = fmaf(dv, ku.z, h4.z);
    h4.w = fmaf(dv, ku.w, h4.w);
  }

  const float4 qv = s_q[lane];
  const float o = warp_sum(h4.x * qv.x + h4.y * qv.y + h4.z * qv.z + h4.w * qv.w);
  if (lane == 0) {
    out[b * so_b + h * so_h + v_row] = f32_to_bf16(o);
  }
  if (live) {
    *state_row = h4;
  }
}

// Host entry point: validates the shapes / strides / dtypes the kernel's vector
// loads need, then launches one CTA per (sequence, head, 4 V rows).
struct GdpSm120DecodeKernel {
  static void
  run(const tvm::ffi::TensorView q,            // [B, kHeads, 128] bf16, q-block slice of the conv output
      const tvm::ffi::TensorView k,            // [B, 3, kHeads, 128] bf16, Householder-major k block
      const tvm::ffi::TensorView v,            // [B, 3, kHeads, 64] bf16, Householder-major v block
      const tvm::ffi::TensorView a,            // [B, kHeads] bf16 decay input (already clamped)
      const tvm::ffi::TensorView beta_logits,  // [B, 3 * kHeads] bf16, (householder, head)
      const tvm::ffi::TensorView a_log,        // [kHeads] fp32
      const tvm::ffi::TensorView dt_bias,      // [kHeads] fp32
      const tvm::ffi::TensorView state,        // [slots, kHeads, 64, 128] fp32, any slot pitch
      const tvm::ffi::TensorView indices,      // [B] int32, pool slot per sequence (< 0 = padding)
      const tvm::ffi::TensorView out) {        // [B, kHeads, 64] bf16, dense
    using namespace host;

    auto B_ = SymbolicSize{"batch"};
    auto Slots_ = SymbolicSize{"pool_slots"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    // A stride of -1 is a wildcard: the blocks come straight out of the packed
    // conv output / in_proj, so only the innermost element must be contiguous.
    TensorMatcher({B_, kHeads, kK}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(q);
    TensorMatcher({B_, kRank, kHeads, kK})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, -1, -1, 1})
        .verify(k);
    TensorMatcher({B_, kRank, kHeads, kV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, -1, -1, 1})
        .verify(v);
    TensorMatcher({B_, kHeads}).with_dtype<bf16_t>().with_device(device).with_strides({-1, 1}).verify(a);
    TensorMatcher({B_, kRank * kHeads})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, 1})
        .verify(beta_logits);
    TensorMatcher({kHeads}).with_dtype<fp32_t>().with_device(device).verify(a_log);
    TensorMatcher({kHeads}).with_dtype<fp32_t>().with_device(device).verify(dt_bias);
    // Slot pitch (dim 0) is a wildcard -- a local pool pitches a slot at
    // kHeads*kV*kK, an envelope / page-major pool pitches it wider; only the
    // inner [heads, V, K] contiguity is load-bearing (float4 state loads).
    TensorMatcher({Slots_, kHeads, kV, kK})
        .with_dtype<fp32_t>()
        .with_device(device)
        .with_strides({-1, kV * kK, kK, 1})
        .verify(state);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(indices);
    TensorMatcher({B_, kHeads, kV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({kHeads * kV, kV, 1})
        .verify(out);

    const int64_t B = B_.unwrap();
    if (B == 0) {
      return;
    }

    // Vector loads: one uint2 (8 B) per lane for the bf16 q/k rows, one float4
    // (16 B) per lane for the state row. A base pointer is torch-aligned, but a
    // view's offsets have to keep it that way.
    auto aligned = [](const void* ptr, size_t bytes) { return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0; };
    auto elements_keep_alignment = [](int64_t stride, int64_t bytes_per_element, size_t bytes) {
      return (stride * bytes_per_element) % static_cast<int64_t>(bytes) == 0;
    };
    RuntimeCheck(
        aligned(q.data_ptr(), 8) && elements_keep_alignment(q.stride(0), 2, 8) &&
            elements_keep_alignment(q.stride(1), 2, 8),
        "gdp_sm120_decode: q block is not 8-byte aligned at every row");
    RuntimeCheck(
        aligned(k.data_ptr(), 8) && elements_keep_alignment(k.stride(0), 2, 8) &&
            elements_keep_alignment(k.stride(1), 2, 8) && elements_keep_alignment(k.stride(2), 2, 8),
        "gdp_sm120_decode: k block is not 8-byte aligned at every row");
    RuntimeCheck(
        aligned(state.data_ptr(), 16) && elements_keep_alignment(state.stride(0), 4, 16),
        "gdp_sm120_decode: recurrent state is not 16-byte aligned at every slot");
    RuntimeCheck(
        aligned(a_log.data_ptr(), 4) && aligned(dt_bias.data_ptr(), 4) && aligned(a.data_ptr(), 2) &&
            aligned(beta_logits.data_ptr(), 2) && aligned(v.data_ptr(), 2) && aligned(indices.data_ptr(), 4) &&
            aligned(out.data_ptr(), 2),
        "gdp_sm120_decode: misaligned input");

    const float scale = 1.0f / sqrtf(static_cast<float>(kK));
    LaunchKernel(dim3(static_cast<uint32_t>(B * kHeads * kChunks)), dim3(kThreads), device.unwrap())(
        gdp_sm120_decode_kernel,
        static_cast<const __nv_bfloat16*>(q.data_ptr()),
        q.stride(0),
        q.stride(1),
        static_cast<const __nv_bfloat16*>(k.data_ptr()),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        static_cast<const __nv_bfloat16*>(v.data_ptr()),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        static_cast<const __nv_bfloat16*>(a.data_ptr()),
        a.stride(0),
        static_cast<const __nv_bfloat16*>(beta_logits.data_ptr()),
        beta_logits.stride(0),
        static_cast<const float*>(a_log.data_ptr()),
        static_cast<const float*>(dt_bias.data_ptr()),
        static_cast<float*>(state.data_ptr()),
        // int64 slot pitch: the pool offset of a late slot overflows int32.
        state.stride(0),
        Slots_.unwrap(),  // upper bound, so a bad slot cannot reach past the pool
        static_cast<const int32_t*>(indices.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        out.stride(0),
        out.stride(1),
        scale);
  }
};

}  // namespace gdp_sm120
}  // namespace sglang
