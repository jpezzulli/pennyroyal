// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX PRO 6000 / GB202) fused Gated Delta Product (GDP) TARGET VERIFY step
// for Mistral 5 / LeChonk 95B TP1/TP2: replaces the per-draft-token ``n*T`` expanded
// FLA recurrence of ``Mistral5GDPAttnBackend._forward_target_verify`` (one
// ``gdp_expand_to_gdn`` + ``fused_recurrent_gated_delta_rule`` launch and one
// snapshot copy PER draft token) with ONE kernel that walks the whole draft chain
// in registers and hands back the post-token state snapshots.
//
// Adapted, with credit, from the published SM120 GDP speculative-verify path of
// the vLLM-Moet NemoChonk tooling:
//   https://github.com/kacper-daftcode/vLLM-Moet/blob/
//   55975e2edd33f2fbf87be9ce2b646dca0e86151a/tools/nemochonk_sm120/gdp/
//   nemochonk_gdp_sm120.cu
//   (``gdp_decode_w4_kernel``, the compile-time 2<=W<=4 barrier-free parallel-W
//   kernel, Apache-2.0), pinned at commit
//   55975e2edd33f2fbf87be9ce2b646dca0e86151a (the staged copy's SHA256 is
//   6c1ef0e75d7d44c4ea9c404bfd244e01dbc4959a8082184831e2e1da207242d2). The
//   parallel per-token q/k/decay/beta prep (one prep item per warp), the single
//   ``__syncthreads()`` before the recurrence, the warp-level state layout (one
//   warp per V row, 4 FP32 per lane) and the per-token snapshot store are that
//   kernel's; the geometry, the read-only live state, the separate scratch tensor
//   and the slot rules below are this repo's, because the model here differs from
//   the donor's (422B at TP4, 10 local heads, ``slot <= 0`` = null slot, snapshots
//   taken as extra slots of the state pool itself).
//
// The live / scratch split is cross-checked against upstream SGLang PR 59418
// (commit 37b4a8c96992ede5cd229435f106d29d6a4d9573),
// ``python/sglang/srt/layers/attention/linear/kernels/gdp_triton.py``'s
// ``_gdp_verify_kernel`` (Apache-2.0), which likewise reads the live state without
// mutating it, writes each post-token state to ``scratch[scratch_rows[b], t]``
// under real strides, and takes no scratch write for a padded (negative) slot.
//
// Modifications vs. the donor kernel:
//   * The live recurrent state is READ-ONLY here. The donor's snapshot path pointed
//     ``snap_slots`` at another row of the SAME state pool and only its no-snapshot
//     branch wrote the live row; verify here must leave both live state rows
//     untouched (a rejected suffix then costs nothing and an inactive row keeps its
//     state), so the pool is never written and the snapshots go to the pool's
//     separate per-draft ``intermediate_ssm`` scratch -- another tensor, with its
//     own [row, step] pitch, its own row count and its own bounds check.
//   * Fixed geometry: 24 local heads at TP1 or 12 at TP2, K=128, V=64, rank 3,
//     exactly FOUR tokens (three draft tokens plus the token already decoded -- the
//     Nano MTP width), with one instantiation at 16 warps / 16 V rows per CTA for
//     each local-head count. The donor's W==1 and generic W>4 kernels, its runtime
//     ``W`` and its 8-vs-16-rows dispatch are gone: this kernel always uses the wide
//     instantiation for both geometries.
//   * State-slot rules follow this repo's FLA kernels, not the donor: slot 0 is a
//     real (pool-padding) row and IS read, and a slot that is not one -- a negative
//     index (cuda-graph padding) or one past the end of the pool -- is not live: the
//     chain runs from the ZERO state, no state is read, and no snapshot is written,
//     so no non-live slot can touch either pool. The donor's ``slot <= 0: return``
//     instead skipped the whole CTA, leaving that row's outputs unwritten, and had
//     no upper bound at all.
//   * The fused decay lower bound is gone (this repo clamps ``a`` upstream, in
//     ``Mistral5GDPMixer._clamp_decay_input``); the decay is floored at 1e-38, the
//     floor ``gdp_expand_to_gdn`` applies to ``alpha``, and the softplus knee is
//     20.0 like ``torch.nn.functional.softplus``'s default, so the FP32 gates match
//     the unfused path. No ``--use_fast_math``: the exact reciprocals and
//     transcendentals keep the FP32 state close to the torch gate math (this kernel
//     is bandwidth-bound, not transcendental-bound).
//   * tvm-ffi host wrapper (``GdpSm120VerifyKernel``) with ``TensorMatcher`` shape /
//     stride / dtype / device validation and explicit vector-alignment checks
//     replaces the donor's pybind binding. The token blocks are handed over exactly
//     as the conv output and ``in_proj`` lay them out (flat, batch-major and
//     draft-minor, no ``.contiguous()`` copy), and every stride and both pool /
//     scratch row counts are int64 -- an int32 slot product overflows a big pool --
//     so the kernel reads a strided pool and writes a strided scratch at their real
//     per-layer pitches.
//   * Launched through ``host::LaunchKernel``, i.e. on the calling thread's current
//     device and stream, with no allocation, no sync and no error-check-and-retry.
//
// Grid: (B * kHeads * 4) CTAs of 512 threads (16 warps), with kHeads 24 or 12.
// A CTA owns 16 rows of one
// head's V dimension for one sequence and runs all four tokens of that sequence's
// draft chain. The 16 warps are the donor's 4 tokens x 4 prep items: item 0 of each
// token normalises its query and computes that token's decay / beta scalars, items
// 1..3 normalise its three Householder vectors, after which one barrier covers the
// whole chain. Each warp keeps that row's 128 K elements as 4 FP32 registers per
// lane across all four tokens.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace gdp_sm120_verify {

#ifdef SGLANG_GDP_TP2
constexpr int kHeads = 12;                 // Nano GDP local heads at TP2
#else
constexpr int kHeads = 24;                 // Mistral 5 Nano GDP heads at TP1: this kernel's shape
#endif
constexpr int kK = 128;                    // key / query head dim
constexpr int kV = 64;                     // value head dim
constexpr int kRank = 3;                   // Householder rewrites per token
constexpr int kTokens = 4;                 // three draft tokens plus the token already decoded
constexpr int kRowsPerCta = 16;            // one warp per V row: 4 tokens x 4 prep items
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

// The whole GDP draft chain of one (sequence, head): per token, apply the decay
// once, then the kRank ordered Householder rewrites, read the state out with that
// token's query and snapshot the state after the last update. Every input is
// strided (q/k/v are slices of the conv output, a/b of in_proj), the token rows are
// batch-major and draft-minor exactly as ``mixed_qkv`` lays them out, the live pool
// row is read at ``read_slots[b]`` and never written, and the snapshots go to
// ``snap[snap_rows[b], token]``.
__global__ void __launch_bounds__(kThreads) gdp_sm120_verify_kernel(
    const __nv_bfloat16* __restrict__ q,
    int64_t sq_b,
    int64_t sq_w,
    int64_t sq_h,
    const __nv_bfloat16* __restrict__ k,
    int64_t sk_b,
    int64_t sk_w,
    int64_t sk_u,
    int64_t sk_h,
    const __nv_bfloat16* __restrict__ v,
    int64_t sv_b,
    int64_t sv_w,
    int64_t sv_u,
    int64_t sv_h,
    const __nv_bfloat16* __restrict__ a,
    int64_t sa_b,
    int64_t sa_w,
    const __nv_bfloat16* __restrict__ beta_logits,
    int64_t sb_b,
    int64_t sb_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ state,  // read-only: verify never advances the live pool row
    int64_t st_slot,
    int64_t st_num_slots,
    const int32_t* __restrict__ read_slots,
    float* __restrict__ snap,  // the pool's per-draft intermediate_ssm scratch
    int64_t sn_row,
    int64_t sn_step,
    int64_t sn_num_rows,
    const int32_t* __restrict__ snap_rows,
    __nv_bfloat16* __restrict__ out,
    int64_t so_b,
    int64_t so_w,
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
  // cuda-graph padding slot, or a slot past the end of the pool -- is not live: the
  // chain runs from the zero state, no state is read and no snapshot is written, so
  // no non-live slot can touch either pool and no pointer is formed outside it. Both
  // bounds are device-side, so neither index table is ever read back to the host.
  // The scratch row is positional (batch position -> scratch row, the table the
  // shared MTP commit reads) and is bounded against the scratch for the same reason.
  const int64_t slot = static_cast<int64_t>(__ldg(read_slots + b));
  const int64_t snap_row_id = static_cast<int64_t>(__ldg(snap_rows + b));
  float4 h4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float* snap_row = nullptr;
  if (slot >= 0 && slot < st_num_slots) {
    const float* const head_base = state + slot * st_slot + static_cast<int64_t>(h) * (kV * kK);
    h4 = __ldg(reinterpret_cast<const float4*>(head_base + static_cast<int64_t>(v_row) * kK) + lane);
    if (snap_row_id >= 0 && snap_row_id < sn_num_rows) {
      // One float4 per lane, so the row base carries this lane's 4 elements; the
      // token stride is added at the store.
      snap_row = snap + snap_row_id * sn_row + static_cast<int64_t>(h) * (kV * kK) + static_cast<int64_t>(v_row) * kK +
                 static_cast<int64_t>(lane) * 4;
    }
  }

  __shared__ float4 s_q[kTokens][32];
  __shared__ float4 s_k[kTokens][kRank][32];
  __shared__ float s_decay[kTokens];
  __shared__ float s_beta[kTokens][kRank];

  // The donor's wide parallel prep: 16 warps = 4 tokens x 4 items, item 0 loading
  // that token's query and computing its decay / beta scalars and items 1..3 its
  // three Householder vectors, so every vector is loaded by its own warp while the
  // initial state streams in from GDDR7.
  const int prep_token = warp >> 2;
  const int prep_item = warp & 3;
  if (prep_item == 0) {
    const float4 qv = load_bf16x4_as_f4(q + b * sq_b + prep_token * sq_w + h * sq_h + lane * 4);
    const float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    // L2-normalise with eps INSIDE the sqrt and scale by 1/sqrt(K), as the FLA
    // kernel does to the expanded query.
    const float qinv = scale / sqrtf(qn + kL2NormEps);
    s_q[prep_token][lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
    if (lane == 0) {
      // g = -exp(A_log) * softplus(a + dt_bias), alpha = exp(g) floored at
      // 1e-38 (the expansion's clamp_min) -- the state is multiplied by alpha.
      const float d = bf16_as_f32(a + b * sa_b + prep_token * sa_w + h) + __ldg(dt_bias + h);
      const float sp = (d <= kSoftplusKnee) ? log1pf(expf(d)) : d;
      const float log_g = -expf(__ldg(a_log + h)) * sp;
      s_decay[prep_token] = fmaxf(expf(log_g), kDecayFloor);
    }
    if (lane < kRank) {
      // Row-major (householder, head) inside the row: b is the [T, n * H] gate
      // block of in_proj, contiguous along the row.
      const float bl = bf16_as_f32(beta_logits + b * sb_b + prep_token * sb_w + lane * kHeads + h);
      s_beta[prep_token][lane] = 1.0f / (1.0f + expf(-bl));
    }
  } else {
    const int u = prep_item - 1;
    const float4 kv = load_bf16x4_as_f4(k + b * sk_b + prep_token * sk_w + u * sk_u + h * sk_h + lane * 4);
    const float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    const float kinv = 1.0f / sqrtf(kn + kL2NormEps);
    s_k[prep_token][u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
  }
  __syncthreads();  // the ONE barrier for the whole four-token recurrence

#pragma unroll
  for (int tok = 0; tok < kTokens; ++tok) {
    h4.x *= s_decay[tok];
    h4.y *= s_decay[tok];
    h4.z *= s_decay[tok];
    h4.w *= s_decay[tok];

#pragma unroll
    for (int u = 0; u < kRank; ++u) {
      const float4 ku = s_k[tok][u][lane];
      const float dot = warp_sum(h4.x * ku.x + h4.y * ku.y + h4.z * ku.z + h4.w * ku.w);
      const float vv = bf16_as_f32(v + b * sv_b + tok * sv_w + u * sv_u + h * sv_h + v_row);
      const float dv = (vv - dot) * s_beta[tok][u];
      h4.x = fmaf(dv, ku.x, h4.x);
      h4.y = fmaf(dv, ku.y, h4.y);
      h4.z = fmaf(dv, ku.z, h4.z);
      h4.w = fmaf(dv, ku.w, h4.w);
    }

    const float4 qv = s_q[tok][lane];
    const float o = warp_sum(h4.x * qv.x + h4.y * qv.y + h4.z * qv.z + h4.w * qv.w);
    if (lane == 0) {
      out[b * so_b + tok * so_w + h * so_h + v_row] = f32_to_bf16(o);
    }
    // The state as it stands right AFTER this token -- the commit's candidate for a
    // prefix that ends here. A row with no live slot has no snapshot to give, and
    // the commit never reads one for it (it skips ``step < 0``).
    if (snap_row != nullptr) {
      *reinterpret_cast<float4*>(snap_row + tok * sn_step) = h4;
    }
  }
}

// Host entry point: validates the shapes / strides / dtypes the kernel's vector
// loads need, then launches one CTA per (sequence, head, 16 V rows) for the whole
// four-token chain. The token axis is not a tensor dimension here: the blocks are
// the flat [rows, ...] slices the conv output and in_proj produce (rows = batch *
// kTokens, batch-major and draft-minor), so the batch and token strides are derived
// from their row pitch and nothing is copied or reshaped first.
struct GdpSm120VerifyKernel {
  static void
  run(const tvm::ffi::TensorView q,            // [B*4, kHeads, 128] bf16, q-block slice of the conv output
      const tvm::ffi::TensorView k,            // [B*4, 3, kHeads, 128] bf16, Householder-major k block
      const tvm::ffi::TensorView v,            // [B*4, 3, kHeads, 64] bf16, Householder-major v block
      const tvm::ffi::TensorView a,            // [B*4, kHeads] bf16 decay input (already clamped)
      const tvm::ffi::TensorView beta_logits,  // [B*4, 3 * kHeads] bf16, (householder, head)
      const tvm::ffi::TensorView a_log,        // [kHeads] fp32
      const tvm::ffi::TensorView dt_bias,      // [kHeads] fp32
      const tvm::ffi::TensorView state,        // [slots, kHeads, 64, 128] fp32, READ ONLY, any slot pitch
      const tvm::ffi::TensorView read_slots,   // [B] int32, live pool slot per sequence (< 0 = padding)
      const tvm::ffi::TensorView snap_rows,    // [B] int32, scratch row per batch position
      const tvm::ffi::TensorView snap,         // [rows, steps, kHeads, 64, 128] fp32, intermediate_ssm
      const tvm::ffi::TensorView out) {        // [B, 4, kHeads, 64] bf16, dense
    using namespace host;

    auto Rows_ = SymbolicSize{"token_rows"};
    auto Slots_ = SymbolicSize{"pool_slots"};
    auto SnapRows_ = SymbolicSize{"scratch_rows"};
    auto SnapSteps_ = SymbolicSize{"scratch_steps"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    // A stride of -1 is a wildcard: the blocks come straight out of the packed
    // conv output / in_proj, so only the innermost element must be contiguous.
    TensorMatcher({Rows_, kHeads, kK}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(q);
    TensorMatcher({Rows_, kRank, kHeads, kK})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, -1, -1, 1})
        .verify(k);
    TensorMatcher({Rows_, kRank, kHeads, kV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, -1, -1, 1})
        .verify(v);
    TensorMatcher({Rows_, kHeads}).with_dtype<bf16_t>().with_device(device).with_strides({-1, 1}).verify(a);
    TensorMatcher({Rows_, kRank * kHeads})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, 1})
        .verify(beta_logits);
    TensorMatcher({kHeads}).with_dtype<fp32_t>().with_device(device).verify(a_log);
    TensorMatcher({kHeads}).with_dtype<fp32_t>().with_device(device).verify(dt_bias);
    // Slot pitch (dim 0) is a wildcard -- a local pool pitches a slot at
    // kHeads*kV*kK, an envelope / page-major pool pitches it wider; only the inner
    // [heads, V, K] contiguity is load-bearing (float4 state loads). The pool is
    // read here and written nowhere.
    TensorMatcher({Slots_, kHeads, kV, kK})
        .with_dtype<fp32_t>()
        .with_device(device)
        .with_strides({-1, kV * kK, kK, 1})
        .verify(state);
    // The scratch is the pool's own intermediate_ssm view for this layer:
    // [rows, steps, heads, V, K] with both outer pitches open (the layer sits at
    // dim 0 of the allocated buffer, steps are one draft token apart) and the inner
    // [heads, V, K] contiguous. At least kTokens steps must exist.
    TensorMatcher({SnapRows_, SnapSteps_, kHeads, kV, kK})
        .with_dtype<fp32_t>()
        .with_device(device)
        .with_strides({-1, -1, kV * kK, kK, 1})
        .verify(snap);

    const int64_t rows = Rows_.unwrap();
    RuntimeCheck(rows % kTokens == 0, "gdp_sm120_verify: the verify batch is not a whole number of draft chains");
    auto B_ = SymbolicSize{"batch"};
    B_.set_value(rows / kTokens);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(read_slots);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(snap_rows);
    TensorMatcher({B_, kTokens, kHeads, kV})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({kTokens * kHeads * kV, kHeads * kV, kV, 1})
        .verify(out);

    const int64_t B = B_.unwrap();
    if (B == 0) {
      return;
    }
    RuntimeCheck(SnapSteps_.unwrap() >= kTokens, "gdp_sm120_verify: the scratch has fewer steps than the draft chain");

    // Vector loads and stores: one uint2 (8 B) per lane for the bf16 q/k rows, one
    // float4 (16 B) per lane for the state row and for each snapshot. A base pointer
    // is torch-aligned, but a view's offsets have to keep it that way -- including
    // the derived batch pitch, which is kTokens times the row pitch.
    auto aligned = [](const void* ptr, size_t bytes) { return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0; };
    auto elements_keep_alignment = [](int64_t stride, int64_t bytes_per_element, size_t bytes) {
      return (stride * bytes_per_element) % static_cast<int64_t>(bytes) == 0;
    };
    RuntimeCheck(
        aligned(q.data_ptr(), 8) && elements_keep_alignment(q.stride(0), 2, 8) &&
            elements_keep_alignment(q.stride(1), 2, 8),
        "gdp_sm120_verify: q block is not 8-byte aligned at every row");
    RuntimeCheck(
        aligned(k.data_ptr(), 8) && elements_keep_alignment(k.stride(0), 2, 8) &&
            elements_keep_alignment(k.stride(1), 2, 8) && elements_keep_alignment(k.stride(2), 2, 8),
        "gdp_sm120_verify: k block is not 8-byte aligned at every row");
    RuntimeCheck(
        aligned(state.data_ptr(), 16) && elements_keep_alignment(state.stride(0), 4, 16),
        "gdp_sm120_verify: recurrent state is not 16-byte aligned at every slot");
    RuntimeCheck(
        aligned(snap.data_ptr(), 16) && elements_keep_alignment(snap.stride(0), 4, 16) &&
            elements_keep_alignment(snap.stride(1), 4, 16),
        "gdp_sm120_verify: intermediate scratch is not 16-byte aligned at every snapshot");
    RuntimeCheck(
        aligned(a_log.data_ptr(), 4) && aligned(dt_bias.data_ptr(), 4) && aligned(a.data_ptr(), 2) &&
            aligned(beta_logits.data_ptr(), 2) && aligned(v.data_ptr(), 2) && aligned(read_slots.data_ptr(), 4) &&
            aligned(snap_rows.data_ptr(), 4) && aligned(out.data_ptr(), 2),
        "gdp_sm120_verify: misaligned input");

    const float scale = 1.0f / sqrtf(static_cast<float>(kK));
    LaunchKernel(dim3(static_cast<uint32_t>(B * kHeads * kChunks)), dim3(kThreads), device.unwrap())(
        gdp_sm120_verify_kernel,
        static_cast<const __nv_bfloat16*>(q.data_ptr()),
        kTokens * q.stride(0),  // a batch row is kTokens token rows
        q.stride(0),
        q.stride(1),
        static_cast<const __nv_bfloat16*>(k.data_ptr()),
        kTokens * k.stride(0),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        static_cast<const __nv_bfloat16*>(v.data_ptr()),
        kTokens * v.stride(0),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        static_cast<const __nv_bfloat16*>(a.data_ptr()),
        kTokens * a.stride(0),
        a.stride(0),
        static_cast<const __nv_bfloat16*>(beta_logits.data_ptr()),
        kTokens * beta_logits.stride(0),
        beta_logits.stride(0),
        static_cast<const float*>(a_log.data_ptr()),
        static_cast<const float*>(dt_bias.data_ptr()),
        static_cast<const float*>(state.data_ptr()),
        // int64 pitches: the pool offset of a late slot overflows int32.
        state.stride(0),
        Slots_.unwrap(),  // upper bound, so a bad slot cannot reach past the pool
        static_cast<const int32_t*>(read_slots.data_ptr()),
        static_cast<float*>(snap.data_ptr()),
        snap.stride(0),
        snap.stride(1),
        SnapRows_.unwrap(),  // upper bound, so a bad scratch row cannot reach past the scratch
        static_cast<const int32_t*>(snap_rows.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        scale);
  }
};

}  // namespace gdp_sm120_verify
}  // namespace sglang
