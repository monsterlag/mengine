#include "engine/speculation.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace mengine::engine {
namespace {

constexpr double kStartWeight      = 8.0;
constexpr double kMaxWeight        = 50.0;
constexpr double kMinWeight        = 4.0;
constexpr double kWeightDecay      = 0.99;
constexpr double kLookupAlpha      = 0.05;
constexpr double kBaseAlpha        = 0.18;
constexpr double kWidthAlpha       = 0.25;
constexpr double kConfEmaAlpha     = 0.05;
constexpr int kProbeInterval       = 32;
constexpr int kMaxProbeInterval    = 128;
constexpr double kProbeBudget      = 0.004;

bool use_conf_scaling() {
    static const bool enabled = [] {
        if (const char* e = std::getenv("MENGINE_SPEC_CONF")) {
            return std::atoi(e) != 0;
        }
        return true;
    }();
    return enabled;
}

} // namespace

const char* to_string(SpecSource s) noexcept {
    switch (s) {
    case SpecSource::None:
        return "none";
    case SpecSource::DFlash:
        return "dflash";
    case SpecSource::Lookup:
        return "lookup";
    }
    return "none";
}

SpeculationController::SpeculationController(SpeculativeBackend backend, int max_dflash,
                                             int max_lookup)
    : backend_(backend),
      max_dflash_(std::clamp(max_dflash, 0, kMaxDflashDrafts)),
      max_lookup_(std::clamp(max_lookup, 0, kMaxLookupDrafts)) {
    for (int i = 0; i < kMaxDflashDrafts; ++i) {
        dflash_accept_[std::size_t(i)]   = std::max(0.35, 0.85 - 0.03 * i);
        dflash_weight_[std::size_t(i)]   = kStartWeight;
        dflash_conf_ema_[std::size_t(i)] = std::max(0.40, 0.72 - 0.015 * i);
    }
    for (int t = 1; t <= kMaxWidth; ++t) {
        width_latency_[std::size_t(t - 1)] = base_ * prior_mult(t);
    }
}

double SpeculationController::prior_mult(int T) noexcept {
    // Hardware-matched 2-regime NVFP4 MMA latency shape:
    //   - T in [1..8]  (1 MMA batch): flat (~1.00 .. 1.07)
    //   - T in [9..16] (2 MMA batches): step jump at T=9 (~1.16), then flat to T=16 (~1.188)
    // Prevents the controller from wasting budget on T=9..12 when T=16 has virtually identical cost.
    const int tc = std::clamp(T, 1, kMaxWidth);
    if (tc <= 8) return 1.0 + 0.010 * double(tc - 1);
    return 1.16 + 0.004 * double(tc - 9);
}

int SpeculationController::window_index(int window) noexcept {
    for (int i = 0; i < int(kLookupWindows.size()); ++i) {
        if (kLookupWindows[std::size_t(i)] == window) return i;
    }
    return int(kLookupWindows.size()) - 1;
}

double SpeculationController::lookup_prob(float token_prob, int window) const noexcept {
    if (std::isfinite(token_prob) && token_prob > 0.0f && token_prob <= 1.0f) {
        return double(token_prob);
    }
    return lookup_accept_[std::size_t(window_index(window))];
}

double SpeculationController::step_latency(int T) const noexcept {
    const int tc         = std::clamp(T, 1, kMaxWidth);
    const int regime     = (tc > 8) ? 1 : 0;
    const double model_l = base_ * regime_scale_[std::size_t(regime)] * prior_mult(tc);
    const std::uint64_t n = measured_[std::size_t(tc - 1)];
    if (n == 0) return model_l;
    const double w = double(n) / (double(n) + 2.0);
    return (1.0 - w) * model_l + w * width_latency_[std::size_t(tc - 1)];
}

double SpeculationController::expected_tokens(SpecSource source, int k, double p,
                                              std::span<const float> conf,
                                              std::span<const float> conf_exp) const noexcept {
    if (source == SpecSource::None || k <= 0) return 1.0;
    double tot  = 1.0;
    double prod = 1.0;
    if (source == SpecSource::DFlash) {
        const bool have_conf = use_conf_scaling() && !conf.empty() && conf.size() == conf_exp.size();
        for (int i = 0; i < k; ++i) {
            double ai = dflash_accept_[std::size_t(i)];
            if (have_conf && i < int(conf.size())) {
                const float ce = conf_exp[std::size_t(i)];
                if (ce > 1e-4f) {
                    // Sampled mode: p_draft / sum(p^2)
                    const double ratio =
                        std::clamp(double(conf[std::size_t(i)]) / double(ce), 0.25, 1.5);
                    ai = std::clamp(ai * ratio, 0.02, 0.99);
                } else if (ce < -0.5f) {
                    // Greedy mode: top-1 softmax probability relative to online per-slot EMA!
                    const double ema   = std::max(0.15, dflash_conf_ema_[std::size_t(i)]);
                    const double ratio =
                        std::clamp(double(conf[std::size_t(i)]) / ema, 0.25, 1.35);
                    ai = std::clamp(ai * ratio, 0.02, 0.99);
                }
            }
            prod *= ai;
            tot += prod;
        }
    } else {
        for (int i = 0; i < k; ++i) {
            prod *= p;
            tot += prod;
        }
    }
    return tot;
}

SpecDecision SpeculationController::decide(int dflash_available, int lookup_available,
                                           float lookup_token_prob, int lookup_window,
                                           std::span<const float> draft_conf,
                                           std::span<const float> draft_conf_expected) {
    SpecDecision best{};
    best.source = SpecSource::None;
    best.k      = 0;
    best.value  = 1.0 / step_latency(1);

    if (backend_ == SpeculativeBackend::None) {
        ++stats_[std::size_t(SpecSource::None)].decisions;
        return best;
    }

    const bool allow_dflash =
        (backend_ == SpeculativeBackend::Auto || backend_ == SpeculativeBackend::DFlash);
    const bool allow_lookup =
        (backend_ == SpeculativeBackend::Auto || backend_ == SpeculativeBackend::Lookup);

    const int df_lim = allow_dflash ? std::min(dflash_available, max_dflash_) : 0;
    const int lk_lim = allow_lookup ? std::min(lookup_available, max_lookup_) : 0;
    const double lp  = lookup_prob(lookup_token_prob, lookup_window);

    auto consider = [&](SpecSource src, int k) {
        if (k <= 0) return;
        const double v =
            expected_tokens(src, k, lp, draft_conf, draft_conf_expected) / step_latency(1 + k);
        if (v > best.value * (1.0 + 1e-9)) {
            best.source = src;
            best.k      = k;
            best.value  = v;
        }
    };

    for (int k = 1; k <= df_lim; ++k) consider(SpecSource::DFlash, k);
    for (int k = 1; k <= lk_lim; ++k) consider(SpecSource::Lookup, k);

    // Periodic lightweight probe (+/-1 width) so latency slope & tail acceptance stay calibrated.
    ++since_probe_;
    if (best.source == SpecSource::DFlash && df_lim > 1 && since_probe_ >= kProbeInterval) {
        const int cand_k = probe_wider_ ? std::min(df_lim, best.k + 1) : std::max(1, best.k - 1);
        if (cand_k != best.k) {
            const double pv =
                expected_tokens(SpecSource::DFlash, cand_k, lp, draft_conf, draft_conf_expected) /
                step_latency(1 + cand_k);
            const double loss   = std::max(0.0, 1.0 - pv / std::max(1e-9, best.value));
            const int needed    = std::clamp(int(std::ceil(loss / kProbeBudget)), kProbeInterval,
                                             kMaxProbeInterval);
            if (since_probe_ >= needed) {
                best.k       = cand_k;
                best.value   = pv;
                best.probe   = true;
                since_probe_ = 0;
                probe_wider_ = !probe_wider_;
                ++probes_;
            }
        }
    }

    ++stats_[std::size_t(best.source)].decisions;

    // Update online per-slot greedy confidence EMA from live DFlash-2 softmax confidences.
    if (df_lim > 0 && draft_conf.size() == draft_conf_expected.size()) {
        const int lim = std::min<int>(int(draft_conf.size()), kMaxDflashDrafts);
        for (int i = 0; i < lim; ++i) {
            if (draft_conf_expected[std::size_t(i)] < -0.5f &&
                std::isfinite(draft_conf[std::size_t(i)])) {
                const double c = std::clamp(double(draft_conf[std::size_t(i)]), 0.05, 1.0);
                dflash_conf_ema_[std::size_t(i)] =
                    (1.0 - kConfEmaAlpha) * dflash_conf_ema_[std::size_t(i)] + kConfEmaAlpha * c;
            }
        }
    }

    return best;
}

void SpeculationController::record_step(int T, double seconds) {
    if (T < 1 || T > kMaxWidth || !std::isfinite(seconds) || seconds <= 0.0) return;
    const double pm   = prior_mult(T);
    const int regime  = (T > 8) ? 1 : 0;

    if (!measured_any_) {
        base_         = seconds / pm;
        measured_any_ = true;
        for (int t = 1; t <= kMaxWidth; ++t) {
            width_latency_[std::size_t(t - 1)] = base_ * prior_mult(t);
        }
        measured_[std::size_t(T - 1)]      = 1;
        width_latency_[std::size_t(T - 1)] = seconds;
        return;
    }

    // Ignore one-time CUDA graph capture spikes (> 2.2x expected step time) so they never poison
    // the latency model.
    const double pred = step_latency(T);
    if (seconds > 2.2 * pred) return;

    const std::size_t idx = std::size_t(T - 1);
    if (measured_[idx] == 0) {
        width_latency_[idx] = seconds;
    } else {
        width_latency_[idx] = (1.0 - kWidthAlpha) * width_latency_[idx] + kWidthAlpha * seconds;
    }
    ++measured_[idx];

    const double implied_base = seconds / (pm * regime_scale_[std::size_t(regime)]);
    base_ = std::max(1e-5, (1.0 - kBaseAlpha) * base_ + kBaseAlpha * implied_base);

    const double target_scale = std::clamp(seconds / (base_ * pm), 0.70, 1.45);
    regime_scale_[std::size_t(regime)] =
        (1.0 - kBaseAlpha) * regime_scale_[std::size_t(regime)] + kBaseAlpha * target_scale;
}

void SpeculationController::age_dflash(int offered) noexcept {
    for (int i = offered; i < kMaxDflashDrafts; ++i) {
        dflash_weight_[std::size_t(i)] =
            std::max(kMinWeight, dflash_weight_[std::size_t(i)] * kWeightDecay);
    }
}

void SpeculationController::record_dflash_outcome(int offered, int accepted) {
    auto& st = stats_[std::size_t(SpecSource::DFlash)];
    ++st.rounds;
    st.drafts_offered += std::uint64_t(std::max(0, offered));
    st.drafts_accepted += std::uint64_t(std::max(0, accepted));

    const int obs_limit = std::min(offered, std::min(accepted + 1, kMaxDflashDrafts));
    for (int i = 0; i < obs_limit; ++i) {
        const double y = (i < accepted) ? 1.0 : 0.0;
        double& w      = dflash_weight_[std::size_t(i)];
        w              = std::min(kMaxWeight, w + 1.0);
        dflash_accept_[std::size_t(i)] += (y - dflash_accept_[std::size_t(i)]) / w;
    }
    age_dflash(offered);
}

void SpeculationController::record_lookup_outcome(int window, int offered, int accepted) {
    auto& st = stats_[std::size_t(SpecSource::Lookup)];
    ++st.rounds;
    st.drafts_offered += std::uint64_t(std::max(0, offered));
    st.drafts_accepted += std::uint64_t(std::max(0, accepted));

    const int idx = window_index(window);
    const int obs = std::min(offered, accepted + 1);
    for (int i = 0; i < obs; ++i) {
        const double y = (i < accepted) ? 1.0 : 0.0;
        lookup_accept_[std::size_t(idx)] =
            (1.0 - kLookupAlpha) * lookup_accept_[std::size_t(idx)] + kLookupAlpha * y;
    }
    age_dflash(0);
}

void SpeculationController::record_plain_round() {
    ++stats_[std::size_t(SpecSource::None)].rounds;
    age_dflash(0);
}

} // namespace mengine::engine
