#pragma once

// CUDA-graph captured decode/verify step runner for Meta Muse Glimmer 1.5 (+ optional DFlash-2).
// One CUDA graph per width T in [1, 16] and mode bank [sampled, raw-greedy] executes:
//   input copy -> 52-layer target forward (+ DFlash-2 tap capture) -> lm_head ->
//   sampling / speculative_accept -> DFlash-2 context KV update -> DFlash-2 block-16 draft ->
//   output copy to mapped host memory.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace mengine::model {

struct StepResult {
    std::int32_t licensed[kStepMaxTokens]      = {};
    std::int32_t count                         = 0; // accepted + 1
    std::int32_t accepted                      = 0;
    std::int32_t dflash_drafts[kStepMaxTokens] = {};
    std::int32_t dflash_count                  = 0; // up to 15
    std::int32_t dflash_tree_alts[5]           = {};
    bool has_tree_alts                         = false;
    float draft_conf[kStepMaxTokens]           = {};
    float draft_conf_expected[kStepMaxTokens]  = {};
    double seconds                             = 0.0;

    [[nodiscard]] std::span<const std::int32_t> tokens() const {
        return {licensed, std::size_t(count)};
    }
};

class StepRunner {
public:
    StepRunner(ModelRuntime& rt, bool use_graphs, bool enable_dflash);
    StepRunner(const StepRunner&)            = delete;
    StepRunner& operator=(const StepRunner&) = delete;

    [[nodiscard]] bool dflash() const noexcept { return dflash_; }

    // Configures sampling parameters for a new request and resets penalty token counts.
    void set_sampling(const kernels::SamplingConfig& config);

    // Samples the first generated token from `rt_.workspace().logits[0]` after prefill, and
    // optionally runs the initial DFlash-2 block-16 draft pass.
    StepResult first_token(std::int32_t prompt_length);

    // Runs one decode (drafts empty, T=1) or verify (drafts size k in [1..15], T=k+1) step,
    // commits the licensed tokens to `rt_`, and optionally produces the next 15 DFlash-2 drafts.
    StepResult step(std::int32_t anchor, std::span<const std::int32_t> drafts,
                    bool drafts_from_dflash = false, bool run_dflash_draft = true);

    // Runs a lossless greedy T=16 DFlash-2 mini verify tree (primary chain depth 10 + alt branches
    // at slots 0, 1, 2) using the exact same target GEMM cost as a single T=16 chain.
    StepResult step_tree(std::int32_t anchor, std::span<const std::int32_t> drafts,
                         const std::int32_t tree_alts[5], bool run_dflash_draft = true);

    void reset_graphs();
    void warmup_graphs();

private:
    void enqueue_step(std::int32_t T, cudaStream_t stream, bool run_draft, bool tree_mode = false);
    StepResult finish_step(double seconds, bool ran_draft);

    ModelRuntime& rt_;
    bool use_graphs_   = true;
    bool dflash_       = false;
    bool raw_greedy_   = true;
    std::uint32_t seq_ = 0;

    DeviceBuffer dev_;
    MappedHostBuffer host_;

    StepInDev* in_dev_                = nullptr;
    StepOutDev* out_dev_              = nullptr;
    StepScratch* scratch_             = nullptr;
    StepDraftDists* dists_            = nullptr;
    kernels::SamplingConfig* cfg_dev_ = nullptr;
    std::int32_t* token_counts_       = nullptr;
    std::int32_t* first_add_zero_dev_ = nullptr; // constant 0 for first_token frontier = pos0 + 0

    StepInDev* in_host_         = nullptr;
    StepOutDev* out_host_       = nullptr;
    const StepInDev* in_mapped_ = nullptr;
    StepOutDev* out_mapped_     = nullptr;

    // 4 graph banks: [raw_greedy (0/1)][run_draft (0/1)][T (1..16)]
    std::array<std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>, 2>,
               2>
        graphs_{};
    // Dedicated greedy T=16 verify-tree CUDA graph [run_draft (0/1)].
    std::array<std::unique_ptr<DecodeGraphExecutable>, 2> tree_graphs_{};
};

} // namespace mengine::model
