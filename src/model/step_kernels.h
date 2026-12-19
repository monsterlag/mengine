#pragma once

// Small device-side glue kernels for CUDA-graph captured decode/verify steps and abliteration
// log-softmax KL diagnostics.

#include "core/model_dims.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mengine::model {

inline constexpr std::int32_t kStepMaxTokens = dims::kMaxStepTokens; // 16

// Device-resident step inputs, copied from mapped host memory at the start of every step graph.
struct alignas(16) StepInDev {
    std::int32_t tokens[kStepMaxTokens];    // [anchor, d1..dk]
    std::int32_t positions[kStepMaxTokens]; // pos0 + j
    std::int32_t drafts[kStepMaxTokens];    // d1..dk
    std::int32_t k;                         // drafts offered in this step (T = k + 1)
    std::int32_t length;                    // committed token count before this step
    std::uint32_t seq;                      // monotonic step counter (DFlash RNG salt)
    std::int32_t draft_kind;                // 1 = DFlash chain, 2 = DFlash greedy verify tree
    std::uint16_t tree_mask[kStepMaxTokens];
    std::int8_t tree_parent[kStepMaxTokens];
    std::int8_t tree_depth[kStepMaxTokens];
};

// Device-resident step outputs, copied to mapped host memory at the end of every step graph.
struct alignas(16) StepOutDev {
    std::int32_t licensed[kStepMaxTokens];        // accepted drafts then bonus/correction token
    std::int32_t licensed_count;                  // accepted + 1
    std::int32_t accepted;                        // accepted drafts in [0, k]
    std::int32_t anchor;                          // last licensed token (next step anchor)
    std::int32_t length;                          // committed token count after this step
    std::int32_t dflash_drafts[kStepMaxTokens];   // next 15 DFlash-2 drafts
    std::int32_t dflash_tree_alts[5];             // [alt0_2nd, alt0_2nd_next, alt0_3rd, alt1_2nd, alt2_2nd]
    std::int32_t target[kStepMaxTokens];          // target argmax per column (diagnostics)
    float draft_conf[kStepMaxTokens];             // q(draft_j) under proposal
    float draft_conf_expected[kStepMaxTokens];    // sum_x q(x)^2 under proposal
};

struct alignas(16) StepScratch {
    std::int32_t argmax_done[kStepMaxTokens];
    unsigned long long argmax_key[kStepMaxTokens];
    std::int32_t accept_done;
    std::int32_t tree_path[kStepMaxTokens];
};

struct alignas(16) StepDraftDists {
    kernels::DraftDistribution next[kStepMaxTokens];
};

// 16-byte vectorized copy between mapped host memory and device memory inside a CUDA graph.
void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t stream);

// Single-token (T=1) bookkeeping after sample(): licensed[0]=target[0], count=1, accepted=0,
// anchor=target[0], length=in->length+1.
void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t stream);

// Computes out->draft_conf[j] and out->draft_conf_expected[j] for dynamic speculative horizon sizing.
void step_draft_confidence(const kernels::DraftDistribution* dists, StepOutDev* out,
                           std::int32_t slots, cudaStream_t stream);

// Fast fused raw-greedy T=1 argmax + finish_single (when temperature <= 0 and no penalties).
void step_greedy_decode_1(const float* logits, std::int32_t vocab, const StepInDev* in,
                          StepOutDev* out, StepScratch* scratch, cudaStream_t stream);

// Fast fused raw-greedy T=k+1 argmax + greedy accept + commit count (when temperature <= 0, no penalties).
void step_greedy_verify_accept(const float* logits, std::int32_t T, std::int32_t vocab,
                               const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                               cudaStream_t stream);

// Exact FP32 log-softmax top-K per row (for mengine-ablate KL divergence baseline).
void step_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab,
                           std::int32_t K, float* out_vals, std::int32_t* out_ids,
                           cudaStream_t stream);

// Exact FP32 log-softmax gathered at ref_ids [rows][K] plus row argmax [rows] (for mengine-ablate).
void step_log_softmax_gather(const float* logits, std::int32_t rows, std::int32_t vocab,
                             const std::int32_t* ref_ids, std::int32_t K, float* out_logprobs,
                             std::int32_t* out_argmax, cudaStream_t stream);

} // namespace mengine::model
