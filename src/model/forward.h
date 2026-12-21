#pragma once

// Forward pass launchers for Meta Muse Glimmer 1.5 target (52 layers) and official DFlash-2
// drafter (5 bidirectional sliding-window layers + CandidateSelector).

#include "core/device.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "model/dflash_weights.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>

namespace mengine::model {

// Optional per-layer runtime directional & oblique ablation hooks (for mengine-ablate).
struct AblationHooks {
    bool active = false;
    std::array<kernels::LayerAblationHook, dims::kLayers> attn{};
    std::array<kernels::LayerAblationHook, dims::kLayers> mlp{};
    std::array<kernels::LayerObliqueHook, dims::kLayers> oblique_attn{};
    std::array<kernels::LayerObliqueHook, dims::kLayers> oblique_mlp{};
};

// Optional per-layer activation capture callback (for mengine-ablate covariance / row capture).
using ProjCaptureFn = void (*)(std::int32_t layer, const __nv_bfloat16* x_dev, std::int32_t T,
                               std::int32_t K, cudaStream_t stream, void* user);

// Optional per-layer residual-stream & projection-input activation capture (for mengine-ablate).
// When `layer_reads` is non-null, captures row `T - 1` of the residual stream BEFORE each layer
// l in [0, 52) into `layer_reads[l * 6656 .. (l+1) * 6656)` (BF16).
struct ReadCaptureHook {
    __nv_bfloat16* layer_reads = nullptr; // [52, 6656] BF16 on device
    bool all_chunks            = false;   // invoke callbacks on every prefill chunk (not only last)
    ProjCaptureFn on_attn_in   = nullptr; // ws.attn_out [T, 4096] right before o_proj
    ProjCaptureFn on_attn_out  = nullptr; // ws.sub_out  [T, 6656] right after o_proj (pre-postnorm)
    ProjCaptureFn on_mlp_in    = nullptr; // ws.mlp_mid  [T, 19968] right before down_proj
    ProjCaptureFn on_after_x   = nullptr; // ws.residual [T, 6656] after layer l completes
    void* user                 = nullptr;
};

// Optional concurrent-stream overlap of DFlash-2 context projection (fc + hidden_norm + 5x kv)
// forked right after target layer 48 finishes capturing the 5th tap, overlapping with target
// layers 49-51 + lm_head + verification. Caller MUST join `concurrent->events[1]` on the main
// stream and call `forward_dflash_context_commit` before launching `forward_dflash_draft`.
struct DflashCtxOverlap {
    const DflashWeights* df           = nullptr;
    const ConcurrentStream* concurrent = nullptr;
};

// Optional pre-encoded vision embedding slice overwritten into ws.residual [T, 6656]
// after text embedding lookup and BEFORE layer-0 input_layernorm.
// Embeddings must already be post-perception_emb_norm (matching embed_norm).
struct ImageEmbedSpan {
    std::int32_t chunk_offset        = 0;
    std::int32_t count               = 0;
    const __nv_bfloat16* embeds_dev  = nullptr; // [count, 6656] BF16 on device
};

struct TargetForwardOptions {
    std::int32_t T              = 0;
    std::int32_t pos0_host      = 0;
    const std::int32_t* pos0_dev = nullptr; // non-null in captured decode/verify graphs
    // How many rows to pass through lm_head into ws.logits:
    //   0 = intermediate prefill chunk (skip lm_head)
    //   1 = final prefill chunk (last token row T - 1 -> ws.logits[0])
    //   T = decode/verify step (all T rows -> ws.logits[0..T))
    std::int32_t logit_rows     = 0;
    bool capture_dflash_taps    = false;
    // Offset in [0, T) of first row captured into ws.dflash_taps (used when prefill chunk > 2048).
    std::int32_t tap_row_offset = 0;
    bool use_w4a4_mlp           = true;
    bool skip_logit_softcap     = false; // greedy argmax is invariant under monotonic softcap
    const AblationHooks* ablation      = nullptr;
    const ReadCaptureHook* read_capture = nullptr;
    const DflashCtxOverlap* dflash_ctx_overlap = nullptr;
    // Optional verify-tree metadata (T == 16): RoPE uses `rope_positions_dev[t]`, attention checks
    // `tree_mask_dev[t]` for keys >= pos0, while KV slots remain contiguous at `pos0 + t`.
    const std::int32_t* rope_positions_dev = nullptr;
    const std::uint16_t* tree_mask_dev     = nullptr;
    const std::int8_t* tree_depth_dev      = nullptr;
    // Optional pre-encoded multimodal image embeddings for this prefill chunk.
    std::span<const ImageEmbedSpan> image_embeds{};
};

// Executes full 52-layer Muse Glimmer 1.5 forward pass on `tokens` [T] (device pointer).
void forward_target(const ModelWeights& w, ModelState& state, ModelWorkspace& ws,
                    const std::int32_t* tokens, const TargetForwardOptions& opts,
                    cudaStream_t stream);

// Projects `T_ctx` rows of captured DFlash-2 taps (`ws.dflash_taps[0..T_ctx)`) through
// fc -> hidden_norm -> 5 layers of KV projection + k_norm + RoPE into `state.dflash_{k,v}_ring`.
// In captured graphs, pass `pos0_dev` and `valid_count_dev` (commits only rows < *valid_count_dev).
void forward_dflash_context(const DflashWeights& df, ModelState& state, ModelWorkspace& ws,
                            std::int32_t T_ctx, std::int32_t pos0_host,
                            const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                            cudaStream_t stream);

// Overlapped decode/verify split (T_ctx <= 16):
//  - `forward_dflash_context_proj`: runs fc -> hidden_norm -> 5x kv into `ws.dflash_ctx_kv_all`
//    using ONLY isolated DFlash scratch buffers (safe on `concurrent.stream` during layers 49..51).
//  - `forward_dflash_context_commit`: single-launch 5-layer k_norm + RoPE + ring commit for rows
//    `< *valid_count_dev` (with optional `row_map_dev` for verify-tree path compaction).
void forward_dflash_context_proj(const DflashWeights& df, ModelWorkspace& ws, std::int32_t T_ctx,
                                 cudaStream_t stream);
void forward_dflash_context_commit(const DflashWeights& df, ModelState& state, ModelWorkspace& ws,
                                   std::int32_t T_ctx, std::int32_t pos0_host,
                                   const std::int32_t* pos0_dev,
                                   const std::int32_t* valid_count_dev,
                                   const std::int32_t* row_map_dev, cudaStream_t stream);

// Runs one DFlash-2 block-16 draft pass (anchor + 15 masks) and selects 15 draft tokens
// (plus optional truncated proposal distributions for lossless stochastic verification).
// Fully CUDA-graph capturable.
void forward_dflash_draft(const ModelWeights& target_w, const DflashWeights& df,
                          const ModelState& state, ModelWorkspace& ws,
                          const std::int32_t* anchor_dev, const std::int32_t* pos0_dev,
                          const std::int32_t* add_count_dev, const std::uint32_t* seq_dev,
                          const kernels::SamplingConfig* config_dev, std::int32_t* drafts_out,
                          kernels::DraftDistribution* dists_out, cudaStream_t stream,
                          std::int32_t* tree_alts_out = nullptr);

} // namespace mengine::model
