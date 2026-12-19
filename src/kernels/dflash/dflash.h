#pragma once

// CUDA kernels for Meta Muse Glimmer 1.5 official DFlash-2 block-16 speculative drafter
// (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant):
//   - H = 6656, L = 5, Q = 32, KV = 8, D = 128, B = 16 (15 draft slots), theta = 500,000
//   - Dynamic 2-tap grouped convolutions (conv_group_size = 16, 416 groups)
//   - Bidirectional-within-block + context-ring SWA-2048 attention (is_causal = false)
//   - Exact 2-stage top-16 extraction over softcapped target lm_head unary logits
//   - Rank-256 predecessor/successor codebook CandidateSelector walk (greedy & exact sampled)
//
// All kernels are CUDA-graph capturable and run on sm_86, sm_89, sm_120a, sm_121a.

#include "core/model_dims.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mengine::kernels {

inline constexpr std::int32_t kDfAttnSplits      = 16;
inline constexpr std::int32_t kDfAttnSplitStride = dims::kDflashHeadDim + 4; // 132 floats
inline constexpr std::int32_t kDfTopkTiles       = 64;

[[nodiscard]] constexpr std::size_t dflash_attn_workspace_bytes() noexcept {
    return std::size_t(dims::kDflashBlockSize) * dims::kDflashQHeads * kDfAttnSplits *
           kDfAttnSplitStride * sizeof(float);
}

[[nodiscard]] constexpr std::size_t dflash_topk_workspace_bytes() noexcept {
    return std::size_t(dims::kDflashDraftSlots) * kDfTopkTiles * dims::kDflashSelectorTopK *
           sizeof(unsigned long long);
}

// Context KV ring write for one DFlash-2 layer from raw KV [T, 2048] (K[8][128] | V[8][128]).
// Applies plain per-head k_norm (eps=1e-5) + NeoX RoPE (theta=500,000) to K and stores into ring.
// If `pos0_dev != nullptr`, reads `*pos0_dev` and `*valid_count_dev` on device (graph-capturable).
void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, float eps,
                             __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, cudaStream_t stream);

struct DflashCtxRingLayerPtrs {
    const __nv_bfloat16* k_norm_w[dims::kDflashLayers];
    __nv_bfloat16* k_ring[dims::kDflashLayers];
    __nv_bfloat16* v_ring[dims::kDflashLayers];
};

// Single-launch 5-layer context KV ring commit from `kv_raw_all` [5, T_stride, 2048]
// (used after concurrent-stream projection joins main stream). Optional `row_map_dev` maps
// output position offset `t` -> source row index `row_map_dev[t]` (for verify-tree compaction).
void dflash_context_kv_write_all(const __nv_bfloat16* kv_raw_all, std::int32_t T_stride,
                                 const DflashCtxRingLayerPtrs& ptrs, const std::int32_t* pos0_dev,
                                 const std::int32_t* valid_count_dev,
                                 const std::int32_t* row_map_dev, std::int32_t T,
                                 std::int32_t pos0_host, float eps, cudaStream_t stream);

// Small-B (B <= 16) BF16 linear projection: Y[B, N] = X[B, 6656] * W[N, 6656]^T.
// Used for attention_conv / mlp_conv kernel_projection (N=1664 -> BF16) and
// candidate_selector.hidden_projection (N=256 -> FP32).
void dflash_bf16_linear_small_b(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t B,
                                std::int32_t N, __nv_bfloat16* out_bf16, float* out_f32,
                                cudaStream_t stream);

// Side-0 dynamic grouped 2-tap convolution (B <= 16, H = 6656, G = 416, group_size = 16).
void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream);

// Fused side-1 dynamic grouped 2-tap convolution + residual add + plain RMSNorm:
//   res_new[t] = bf16(conv_side1(sub_out)[t]) + residual_inout[t]
//   if (t >= norm_start_row) norm_out[t - norm_start_row] = plain_rmsnorm(res_new[t], norm_w, eps)
void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream);

// Block Q/K per-head plain RMSNorm + NeoX RoPE (theta=500,000) at `*frontier_dev + t` and V split
// from fused `qkv` [B, 6144] -> q [B, 32, 128], k [B, 8, 128], v [B, 8, 128].
void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream);

// Split-K SWA-2048 GQA-4 attention (32 Q / 8 KV, D=128) over context KV ring
// `[max(0, p_q - 2047), frontier)` plus block KV `[frontier, frontier + B)` (bidirectional when
// `is_causal == false`, which is Muse Glimmer 1.5's DFlash-2 setting).
void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream);

// Exact 2-stage top-16 extraction over FP32 `logits` [rows][vocab] (descending, lower id wins ties).
// Optional `output_mult` and `softcap` are applied ONLY to the 16 winning logits per row, allowing
// `nvfp4_lm_head_logits` to skip 3.03M tanhf() evaluations!
void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   unsigned long long* tile_ws, float* out_vals, std::int32_t* out_ids,
                   cudaStream_t stream, float output_mult = 1.0f, float softcap = 0.0f);

// Lazy sequential DFlash-2 CandidateSelector walk (rank=256, top_k=16, slots <= 15).
//   - Greedy (`config->temperature <= 0`): argmax per slot, `dists_out[i].n = 0`.
//   - Sampled (`config->temperature > 0`): shaped softmax + counter RNG, fills `dists_out[i]`
//     for 100% lossless target rejection sampling.
void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t* tree_alts_out = nullptr);

} // namespace mengine::kernels
