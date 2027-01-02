#pragma once

// Session snapshots for prompt-prefix reuse across requests (single active GPU sequence):
//   - Zero-copy live rewind when within 2048 tokens (4096-slot SWA & DFlash rings!)
//   - Linear pinned snapshots of fixed ring state (SWA + DFlash rings)
//   - Multi-branch LRU RAM cache (fixed rings + active paged global KV) for diverging chats
//   - Optional persistent `.mekv` disk prefix cache (--kv-cache-dir) with async background
//     writer and fork-preserving strict-prefix ancestor pruning

#include "core/arena.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

namespace mengine::model {
class ModelRuntime;
}

namespace mengine::engine {

inline constexpr std::int32_t kSnapshotInterval       = 2048;
inline constexpr std::int32_t kDiskCheckpointInterval = 8192;

[[nodiscard]] std::size_t common_prefix(std::span<const std::int32_t> a,
                                        std::span<const std::int32_t> b) noexcept;

class SessionStore {
public:
    explicit SessionStore(std::uint32_t slots,
                          std::optional<std::uint64_t> branch_budget_bytes = std::nullopt,
                          std::uint32_t max_branches                       = 4);
    ~SessionStore();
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
        std::shared_ptr<const std::vector<std::uint8_t>> data;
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
        std::uint64_t id               = 0;
        std::filesystem::path path;
        std::int32_t position          = 0;
        std::uint32_t header_bytes     = 0;
        std::uint64_t prefix_hash      = 0;
        std::uint64_t payload_checksum = 0;
        bool has_checksum              = false;
        std::uint64_t snapshot_bytes   = 0;
        std::uint64_t file_bytes       = 0;
        std::uint64_t last_use         = 0;
        std::vector<std::int32_t> tokens;
    };

    void enable_disk_cache(const DiskCacheConfig& cfg);
    [[nodiscard]] bool disk_cache_enabled() const noexcept {
        return disk_enabled_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::optional<BranchMatch>
    find_best_disk(std::span<const std::int32_t> prompt) const;
    bool save_disk_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                          std::int32_t min_delta_tokens = 0, std::int32_t target_pos = 0);
    bool enqueue_disk_payload(std::int32_t pos, std::span<const std::int32_t> seq,
                              std::shared_ptr<const std::vector<std::uint8_t>> payload,
                              std::int32_t min_delta_tokens = 0);
    bool read_disk_payload(std::uint64_t disk_id, std::vector<std::uint8_t>& out_payload,
                           std::int32_t& out_pos);
    std::int32_t restore_disk(model::ModelRuntime& rt, std::uint64_t disk_id);
    void flush_disk_writes();

    // Restores best linear pinned snapshot <= min(lcp, prompt_len - 1), or returns 0.
    std::int32_t restore_best(model::ModelRuntime& rt, std::size_t lcp, std::size_t prompt_len);

    [[nodiscard]] std::optional<BranchMatch>
    find_best_branch(std::span<const std::int32_t> prompt) const;
    bool park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                     std::uint64_t protect_branch_id = 0, std::int32_t target_pos = 0);
    bool park_branch_payload(std::int32_t pos, std::span<const std::int32_t> seq,
                             std::shared_ptr<const std::vector<std::uint8_t>> payload,
                             std::uint64_t protect_branch_id = 0);
    std::int32_t restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id);

    bool take(model::ModelRuntime& rt);
    void drop_above(std::int32_t position);
    void clear() { drop_above(0); }

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return occupied_atomic_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t pinned_bytes() const noexcept {
        return pinned_bytes_atomic_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t branch_budget_bytes() const noexcept { return branch_budget_bytes_; }
    [[nodiscard]] std::size_t max_branches() const noexcept { return max_branches_; }
    [[nodiscard]] std::size_t branch_count() const noexcept {
        return branch_count_atomic_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t branch_bytes() const noexcept {
        return branch_bytes_atomic_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t disk_entry_count() const;
    [[nodiscard]] std::uint64_t disk_bytes() const;
    [[nodiscard]] std::uint64_t disk_max_bytes() const;

private:
    struct PendingDiskWrite {
        std::int32_t position     = 0;
        std::uint64_t prefix_hash = 0;
        std::vector<std::int32_t> tokens;
        std::shared_ptr<const std::vector<std::uint8_t>> payload;
    };

    void sync_ram_telemetry() noexcept;
    [[nodiscard]] const void* find_fixed_at(std::int32_t pos) const noexcept;
    [[nodiscard]] std::int32_t resolve_snapshot_pos(const model::ModelRuntime& rt,
                                                    std::int32_t target_pos,
                                                    const void*& fixed_src) const noexcept;
    void stop_disk_writer();
    void disk_writer_loop();
    void write_disk_job(PendingDiskWrite job);
    [[nodiscard]] bool has_exact_disk_locked(std::int32_t pos, std::uint64_t ph,
                                             std::span<const std::int32_t> prefix,
                                             bool touch_if_present);
    [[nodiscard]] std::int32_t
    best_disk_ancestor_pos_locked(std::span<const std::int32_t> prefix) const;
    void prune_disk_ancestors_for_locked(std::uint64_t newest_id,
                                         std::vector<std::filesystem::path>& to_unlink);

    std::uint32_t slots_;
    std::uint64_t clock_             = 0;
    std::uint64_t next_branch_id_    = 1;
    std::size_t branch_budget_bytes_ = 4ULL << 30;
    std::size_t max_branches_        = 4;
    std::size_t branch_bytes_        = 0;
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_;
    std::vector<Branch> branches_;
    std::atomic<std::uint32_t> occupied_atomic_{0};
    std::atomic<std::size_t> pinned_bytes_atomic_{0};
    std::atomic<std::size_t> branch_count_atomic_{0};
    std::atomic<std::size_t> branch_bytes_atomic_{0};

    std::atomic<bool> disk_enabled_{false};
    DiskCacheConfig disk_cfg_{};
    mutable std::mutex disk_mu_;
    std::condition_variable disk_cv_;
    std::condition_variable disk_done_cv_;
    std::thread disk_writer_;
    bool disk_stop_                      = false;
    bool disk_writing_                   = false;
    std::uint64_t restore_protect_id_    = 0;
    std::int32_t inflight_pos_           = 0;
    std::uint64_t inflight_hash_         = 0;
    std::vector<std::int32_t> inflight_tokens_;
    std::uint64_t disk_clock_   = 0;
    std::uint64_t next_disk_id_ = 1;
    std::uint64_t disk_bytes_   = 0;
    std::vector<DiskEntry> disk_entries_;
    std::deque<PendingDiskWrite> disk_queue_;
};

} // namespace mengine::engine
