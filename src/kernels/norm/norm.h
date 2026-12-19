#pragma once

// RMSNorm, fused sandwich post-norm + residual add + pre-norm (with optional DFlash-2 tap
// capture and optional rank-2 runtime ablation projection), and attention sigmoid gating
// for Meta Muse Glimmer 1.5 (H = 6656).
//
// Note: Muse Glimmer 1.5's 4 per-layer norms are centered (1 + w); we fold +1.0f into FP32
// norm weight vectors at model load time so every weighted RMSNorm uses exact `x * rstd * w`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mengine::kernels {

// Plain or weightless RMSNorm over BF16 [T, 6656]:
//   out[t, d] = bf16(x[t, d] * rsqrt(mean(x[t]^2) + eps) * (w_f32 ? w_f32[d] : 1.0f)).
void rmsnorm_bf16(const __nv_bfloat16* x, const float* w_f32, std::int32_t T, float eps,
                  __nv_bfloat16* out, cudaStream_t stream);

// Optional rank-2 orthogonal projection applied to `sub_out` BEFORE post_norm (for mengine-ablate).
struct LayerAblationHook {
    const float* dir1 = nullptr; // [6656] unit vector (or null)
    const float* w1   = nullptr; // device scalar pointer (or null)
    const float* dir2 = nullptr; // [6656] unit vector (or null)
    const float* w2   = nullptr; // device scalar pointer (or null)
};

// Optional low-rank oblique edit applied directly to linear projection output `y[T, N]`
// given projection input `x[T, K]` (for mengine-ablate):
//   y[t, n] = bf16(float(y[t, n]) - sum_{r=0..rank-1} (V[r] . x[t]) * U[r, n])
// Matches baked weight edit `W' = W - sum_r U[r]^T * V[r]` 1-to-1!
struct LayerObliqueHook {
    static constexpr std::int32_t kMaxRank = 4;
    const float* U    = nullptr; // [rank, N] row-major FP32 on device
    const float* V    = nullptr; // [rank, K] row-major FP32 on device
    std::int32_t rank = 0;       // 0 = inactive, 1..kMaxRank
};

void apply_oblique_sub_bf16(const __nv_bfloat16* x, std::int32_t K, __nv_bfloat16* y,
                            std::int32_t N, std::int32_t T, const LayerObliqueHook& hook,
                            cudaStream_t stream);

// Fused Muse Glimmer 1.5 sandwich block transition over [T, 6656]:
//   1. Optional rank-2 ablation on `sub_out`
//   2. normed = bf16(rmsnorm(sub_out, post_w_f32, post_eps))
//   3. residual[t] = bf16(float(residual[t]) + float(normed))
//   4. Optional DFlash-2 tap capture: for t >= tap_row_offset, writes residual[t] into
//      tap_out[(t - tap_row_offset) * 5 * 6656 + tap_slot * 6656]
//   5. Optional next_out[t] = bf16(rmsnorm(residual[t], pre_w_f32, pre_eps))
void post_norm_add_pre_norm_bf16(const __nv_bfloat16* sub_out, const float* post_w_f32,
                                 float post_eps, __nv_bfloat16* residual_inout,
                                 const float* pre_w_f32, float pre_eps, __nv_bfloat16* next_out,
                                 std::int32_t T, __nv_bfloat16* tap_out, std::int32_t tap_slot,
                                 std::int32_t tap_row_offset, const LayerAblationHook* ablation,
                                 cudaStream_t stream);

// Standalone DFlash-2 tap capture from BF16 [T, 6656] into [T - row_offset, 5 * 6656] at `slot`.
void capture_dflash_tap_bf16(const __nv_bfloat16* residual, std::int32_t T,
                             std::int32_t row_offset, std::int32_t slot, __nv_bfloat16* tap_out,
                             cudaStream_t stream);

// In-place attention sigmoid output gating: attn_out[i] *= sigmoid(gate[i]).
void attn_sigmoid_gate_bf16(__nv_bfloat16* attn_out, const __nv_bfloat16* gate,
                            std::int64_t num_elements, cudaStream_t stream);

// Helper to convert BF16 [N] norm weights to FP32 [N] with optional +1.0f offset at load time.
void prepare_norm_weight_f32(const __nv_bfloat16* src_bf16, std::int32_t N, float offset,
                             float* dst_f32, cudaStream_t stream);

} // namespace mengine::kernels
