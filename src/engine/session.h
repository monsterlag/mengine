#pragma once

// Session snapshots for prompt-prefix reuse across requests (single active GPU sequence):
//   - Zero-copy live rewind when within 2048 tokens (4096-slot SWA & DFlash rings!)
//   - Linear pinned snapshots of fixed ring state (SWA + DFlash rings)
//   - Multi-branch LRU RAM cache (fixed rings + active paged global KV) for diverging chats
//   - Optional persistent `.mekv` disk prefix cache (--kv-cache-dir)

#include "core/arena.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mengine::model {
class ModelRuntime;
}

namespace mengine::engine {

inline constexpr std::int32_t kSnapshotInterval = 2048;

[[nodiscard]] std::size_t common_prefix(std::span<const std::int32_t> a,
                                        std::span<const std::int32_t> b) noexcept;

class SessionStore {
public:
    explicit SessionStore(std::uint32_t slots);
    ~SessionStore() = default;
    SessionStore(const SessionStore&)            = delete;
    SessionStore& operator=(const SessionStore&) = delete;

    struct Entry {
        std::int32_t position  = 0;
        std::uint64_t last_use = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    struct Branch {
        std::uint64_t id       = 0;
        std::int32_t position  = 0;
        std::uint64_t last_use = 0;
        std::vector<std::int32_t> tokens;
        std::vector<std::uint8_t> data;
    };

    struct BranchMatch {
        std::uint64_t id      = 0;
        std::int32_t position = 0;
    };

    struct DiskCacheConfig {
        std::filesystem::path dir;
        std::uint64_t max_bytes   = 8ULL << 30;
        std::uint64_t fingerprint = 0;
        std::uint8_t kv_format    = 0;
        std::uint8_t dflash       = 0;
        std::int32_t max_context  = 0;
    };

    struct DiskEntry {
        std::uint64_t id             = 0;
        std::filesystem::path path;
        std::int32_t position        = 0;
        std::uint64_t prefix_hash    = 0;
        std::uint64_t snapshot_bytes = 0;
        std::uint64_t file_bytes     = 0;
        std::uint64_t last_use       = 0;
        std::vector<std::int32_t> tokens;
    };

    void enable_disk_cache(const DiskCacheConfig& cfg);
    [[nodiscard]] bool disk_cache_enabled() const noexcept { return disk_enabled_; }
    [[nodiscard]] std::optional<BranchMatch>
    find_best_disk(std::span<const std::int32_t> prompt) const;
    bool save_disk_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq);
    std::int32_t restore_disk(model::ModelRuntime& rt, std::uint64_t disk_id);

    // Restores best linear pinned snapshot <= min(lcp, prompt_len - 1), or returns 0.
    std::int32_t restore_best(model::ModelRuntime& rt, std::size_t lcp, std::size_t prompt_len);

    [[nodiscard]] std::optional<BranchMatch>
    find_best_branch(std::span<const std::int32_t> prompt) const;
    bool park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                     std::uint64_t protect_branch_id = 0);
    std::int32_t restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id);

    bool take(model::ModelRuntime& rt);
    void drop_above(std::int32_t position);
    void clear() { drop_above(0); }

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    std::uint32_t slots_;
    std::uint64_t clock_             = 0;
    std::uint64_t next_branch_id_    = 1;
    std::size_t branch_budget_bytes_ = 4ULL << 30;
    std::size_t max_branches_        = 4;
    std::size_t branch_bytes_        = 0;
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_;
    std::vector<Branch> branches_;

    bool disk_enabled_ = false;
    DiskCacheConfig disk_cfg_{};
    std::uint64_t next_disk_id_ = 1;
    std::uint64_t disk_bytes_   = 0;
    std::vector<DiskEntry> disk_entries_;
};

} // namespace mengine::engine
