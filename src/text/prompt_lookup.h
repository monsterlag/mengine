// Derived from qwengine:src/text/prompt_lookup.h (Apache-2.0). See NOTICE.
#pragma once

#include "mengine/types.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace mengine::text {

class PromptLookup {
public:
    static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};
    static constexpr std::array<std::uint32_t, 2> kHistoryWindows{8, 4};
    static constexpr std::size_t kHistoryCapacity = 65536;

    PromptLookup();

    std::uint32_t propose(std::span<const TokenId> context, std::span<TokenId> out);
    void record_output(std::span<const TokenId> tokens);
    void observe(std::span<const TokenId> committed);

    [[nodiscard]] float log_probability() const noexcept;
    [[nodiscard]] int last_window() const noexcept {
        return proposal_window_ >= 0
                   ? int(proposal_source_ == ProposalSource::History
                             ? kHistoryWindows[std::size_t(proposal_window_)]
                             : kWindows[std::size_t(proposal_window_)])
                   : 0;
    }
    [[nodiscard]] bool confident() const noexcept;
    static constexpr float kConfident = 0.96F;

    void set_history_enabled(bool enabled) noexcept { history_enabled_ = enabled; }
    [[nodiscard]] bool history_enabled() const noexcept { return history_enabled_; }
    [[nodiscard]] bool last_proposal_from_history() const noexcept {
        return proposal_source_ == ProposalSource::History;
    }

private:
    enum class ProposalSource : std::uint8_t { None = 0, Context = 1, History = 2 };

    struct WindowTable {
        std::vector<std::uint64_t> keys;
        std::vector<std::uint32_t> ends;
        std::size_t size = 0;

        void insert(std::uint64_t key, std::uint32_t end);
        [[nodiscard]] std::uint32_t find(std::uint64_t key) const noexcept;
        void clear() noexcept;
    };

    struct HistoryTable {
        static constexpr std::size_t kSets = 16384;
        static constexpr std::size_t kWays = 4;
        struct Slot {
            std::uint64_t key  = 0;
            std::uint64_t end1 = 0;
        };
        std::vector<Slot> slots;

        void ensure_allocated();
        void insert(std::uint64_t key, std::uint64_t end);
        [[nodiscard]] std::uint64_t find(std::uint64_t key) const noexcept;
    };

    struct Estimate {
        double hits   = 0.0;
        double misses = 0.0;
    };

    void index_until(std::span<const TokenId> context, std::size_t end);

    std::array<WindowTable, kWindows.size()> tables_;
    std::array<Estimate, kWindows.size()> estimates_;
    std::size_t indexed_  = 0;
    TokenId indexed_last_ = 0;

    bool history_enabled_ = true;
    std::vector<TokenId> hist_ring_;
    std::uint64_t hist_pos_ = 0;
    std::array<HistoryTable, kHistoryWindows.size()> hist_tables_;
    std::array<Estimate, kHistoryWindows.size()> hist_estimates_;

    std::vector<TokenId> proposal_;
    ProposalSource proposal_source_ = ProposalSource::None;
    int proposal_window_            = -1;
    std::size_t proposal_match_     = 0;
};

} // namespace mengine::text
