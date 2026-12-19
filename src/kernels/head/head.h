#pragma once

// Model head and token-selection kernels for Muse Glimmer 1.5 (vocab = 202,048, top_k <= 64,
// verify width T <= 16). All launchers are CUDA-graph capturable.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/model_dims.h"

#include <cstddef>
#include <cstdint>

namespace mengine::kernels {

// ---------------------------------------------------------------- argmax
void argmax(const float* logits, std::int32_t T, std::int32_t token_domain, std::int32_t* out,
            cudaStream_t stream);

// ---------------------------------------------------------------- sampling
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDraft                 = 5,
};

struct SamplingConfig {
    float temperature          = 1.0f; // <= 0 => greedy argmax
    std::int32_t top_k         = 64;   // contract [1,64]; <=0 or >=64 keeps 64 candidates
    float top_p                = 0.95f;
    float min_p                = 0.0f;
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr;
    // Per-slot drafter proposal shaping for up to 16 slots (DFlash-2 has 15 draft slots).
    float draft_temp_scale[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    float draft_cut[16]        = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    // Opt-in FLy entropy-gated relaxed speculative verification (0 = strictly lossless).
    float spec_relaxed_tau     = 0.0f;
    float spec_relaxed_entropy = 1.2f;
};

[[nodiscard]] std::size_t sampling_workspace_bytes(std::int32_t token_domain,
                                                   std::int32_t max_columns);

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// Truncated draft proposal distribution (DFlash-2 selector_top_k = 16).
inline constexpr std::int32_t kDraftSupport = 16;
struct alignas(16) DraftDistribution {
    std::int32_t n = 0;
    std::int32_t ids[kDraftSupport] = {};
    float probs[kDraftSupport]      = {};
};

// ---------------------------------------------------------------- speculative round
void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream);

[[nodiscard]] std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                                             std::int32_t max_drafts);

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        cudaStream_t stream, const DraftDistribution* draft_dist = nullptr,
                        const std::int32_t* draft_kind = nullptr,
                        const std::int32_t* in_length = nullptr,
                        std::int32_t* commit_out = nullptr);

} // namespace mengine::kernels
