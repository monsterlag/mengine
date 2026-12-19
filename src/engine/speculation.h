#pragma once

// Cost-model speculation controller for mengine (DFlash-2 up to 15 drafts + PromptLookup up to 15).
// Chooses (source, k) maximizing expected committed tokens/second:
//   value(source, k) = (1 + sum_{i=1..k} prod_{j=1..i} a_j) / L(1 + k).

#include "core/model_dims.h"
#include "mengine/types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace mengine::engine {

enum class SpecSource : std::uint8_t {
    None,
    DFlash,
    Lookup,
};

const char* to_string(SpecSource s) noexcept;

struct SpecDecision {
    SpecSource source = SpecSource::None;
    int k             = 0;   // drafts to verify (width T = 1 + k)
    double value      = 0.0; // expected tok/s
    bool probe        = false;
    int width() const noexcept { return 1 + k; }
};

struct SpecSourceStats {
    std::uint64_t decisions       = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafts_offered  = 0;
    std::uint64_t drafts_accepted = 0;

    double tokens_per_round() const noexcept {
        return rounds ? double(drafts_accepted + rounds) / double(rounds) : 0.0;
    }
    double acceptance() const noexcept {
        return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
    }
};

class SpeculationController {
public:
    static constexpr int kMaxWidth        = dims::kMaxStepTokens; // 16
    static constexpr int kMaxDflashDrafts = dims::kMaxDrafts;     // 15
    static constexpr int kMaxLookupDrafts = dims::kMaxDrafts;     // 15
    static constexpr std::array<int, 3> kLookupWindows{8, 4, 2};

    explicit SpeculationController(SpeculativeBackend backend,
                                   int max_dflash = kMaxDflashDrafts,
                                   int max_lookup = kMaxLookupDrafts);

    SpecDecision decide(int dflash_available, int lookup_available, float lookup_token_prob,
                        int lookup_window = 0, std::span<const float> draft_conf = {},
                        std::span<const float> draft_conf_expected = {});

    void record_step(int T, double seconds);
    void record_dflash_outcome(int offered, int accepted);
    void record_lookup_outcome(int window, int offered, int accepted);
    void record_plain_round();

    [[nodiscard]] double step_latency(int T) const noexcept;
    [[nodiscard]] SpeculativeBackend backend() const noexcept { return backend_; }
    [[nodiscard]] const SpecSourceStats& stats(SpecSource s) const noexcept {
        return stats_[std::size_t(s)];
    }
    [[nodiscard]] double dflash_acceptance(int pos1) const noexcept {
        return dflash_accept_[std::size_t(pos1 - 1)];
    }
    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }

private:
    static int window_index(int window) noexcept;
    double lookup_prob(float token_prob, int window) const noexcept;
    double expected_tokens(SpecSource source, int k, double p,
                           std::span<const float> conf,
                           std::span<const float> conf_exp) const noexcept;
    void age_dflash(int offered) noexcept;

    static double prior_mult(int T) noexcept;

    SpeculativeBackend backend_;
    int max_dflash_;
    int max_lookup_;
    double base_         = 0.0125; // ~12.5 ms base step (target + DFlash-2) for 30B NVFP4
    std::array<double, 2> regime_scale_{1.0, 1.0}; // online multiplier for T<=8 vs T>=9
    bool measured_any_   = false;
    std::array<std::uint64_t, kMaxWidth> measured_{};
    std::array<double, kMaxWidth> width_latency_{};
    std::array<double, kMaxDflashDrafts> dflash_accept_{};
    std::array<double, kMaxDflashDrafts> dflash_weight_{};
    std::array<double, kMaxDflashDrafts> dflash_conf_ema_{};
    std::array<double, 3> lookup_accept_{0.82, 0.78, 0.72};
    std::array<SpecSourceStats, 3> stats_{};
    int since_probe_      = 0;
    bool probe_wider_     = false;
    std::uint64_t probes_ = 0;
};

} // namespace mengine::engine
