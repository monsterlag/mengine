#include "engine/session.h"

#include "core/host_memory.h"
#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace mengine::engine {
namespace {

constexpr char kDiskMagic[8]                = {'M', 'E', 'K', 'V', '0', '0', '0', '1'};
constexpr std::uint32_t kDiskVerV1          = 1;
constexpr std::uint32_t kDiskVer            = 2;
constexpr std::size_t kKeepDiskAncestors    = 1;
constexpr std::size_t kMaxPendingDiskWrites = 2;

struct DiskHeaderV1 {
    char magic[8];
    std::uint32_t version;
    std::uint32_t flags;
    std::uint64_t fingerprint;
    std::int32_t position;
    std::int32_t max_context;
    std::uint64_t prefix_hash;
    std::uint64_t payload_bytes;
    std::uint64_t num_tokens;
};

struct DiskHeaderV2 {
    DiskHeaderV1 base;
    std::uint64_t payload_checksum;
};

std::uint64_t fnv1a_tokens(std::span<const std::int32_t> toks) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::int32_t t : toks) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(t));
        h *= 1099511628211ULL;
    }
    return h;
}

std::uint64_t fnv1a_bytes(const std::uint8_t* data, std::size_t size) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool is_stale_mekv_tmp(const std::filesystem::path& p) {
    const std::string name = p.filename().string();
    return name.rfind("kv_", 0) == 0 && name.size() > 9 &&
           name.compare(name.size() - 9, 9, ".mekv.tmp") == 0;
}

} // namespace

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

SessionStore::SessionStore(std::uint32_t slots, std::optional<std::uint64_t> branch_budget_bytes,
                           std::uint32_t max_branches)
    : slots_(slots), max_branches_(max_branches) {
    if (branch_budget_bytes.has_value()) {
        branch_budget_bytes_ = static_cast<std::size_t>(*branch_budget_bytes);
    } else {
        const std::uint64_t avail = mem_available_bytes();
        if (avail > 0) {
            branch_budget_bytes_ = std::min<std::size_t>(avail / 4, 8ULL << 30);
        }
    }
    spdlog::info("Session RAM cache configured: {:.2f} GiB budget, max {} branches, {} pinned slots",
                 double(branch_budget_bytes_) / double(1ULL << 30), max_branches_, slots_);
}

SessionStore::~SessionStore() { stop_disk_writer(); }

void SessionStore::stop_disk_writer() {
    disk_enabled_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        disk_stop_ = true;
    }
    disk_cv_.notify_all();
    if (disk_writer_.joinable()) {
        disk_writer_.join();
    }
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        disk_stop_     = false;
        disk_writing_  = false;
        inflight_pos_  = 0;
        inflight_hash_ = 0;
        inflight_tokens_.clear();
    }
}

void SessionStore::flush_disk_writes() {
    std::unique_lock<std::mutex> lk(disk_mu_);
    disk_done_cv_.wait(lk, [&]() { return disk_queue_.empty() && !disk_writing_; });
}

std::size_t SessionStore::disk_entry_count() const {
    std::lock_guard<std::mutex> lk(disk_mu_);
    return disk_entries_.size();
}

std::uint64_t SessionStore::disk_bytes() const {
    std::lock_guard<std::mutex> lk(disk_mu_);
    return disk_bytes_;
}

std::uint64_t SessionStore::disk_max_bytes() const {
    std::lock_guard<std::mutex> lk(disk_mu_);
    return disk_enabled_.load(std::memory_order_acquire) ? disk_cfg_.max_bytes : 0ULL;
}

void SessionStore::sync_ram_telemetry() noexcept {
    std::size_t sum = 0;
    for (const auto& e : entries_) {
        if (e.buffer) sum += e.buffer->size();
    }
    for (const auto& b : free_) {
        if (b) sum += b->size();
    }
    occupied_atomic_.store(static_cast<std::uint32_t>(entries_.size()), std::memory_order_relaxed);
    pinned_bytes_atomic_.store(sum, std::memory_order_relaxed);
    branch_count_atomic_.store(branches_.size(), std::memory_order_relaxed);
    branch_bytes_atomic_.store(branch_bytes_, std::memory_order_relaxed);
}

void SessionStore::drop_above(std::int32_t position) {
    auto it = entries_.begin();
    while (it != entries_.end()) {
        if (it->position > position) {
            if (it->buffer) free_.push_back(std::move(it->buffer));
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    sync_ram_telemetry();
}

bool SessionStore::take(model::ModelRuntime& rt) {
    if (slots_ == 0 || rt.position() <= 0) return false;
    const std::int32_t pos = rt.position();
    const std::size_t nb   = rt.snapshot_fixed_bytes();
    if (nb == 0) return false;

    for (auto& e : entries_) {
        if (e.position == pos) {
            rt.snapshot_fixed_to(e.buffer->data());
            e.last_use = ++clock_;
            return true;
        }
    }

    std::unique_ptr<PinnedHostBuffer> buf;
    if (entries_.size() < slots_) {
        if (!free_.empty() && free_.back()->size() == nb) {
            buf = std::move(free_.back());
            free_.pop_back();
        } else {
            free_.clear();
            try {
                buf = std::make_unique<PinnedHostBuffer>(nb);
            } catch (...) {
                sync_ram_telemetry();
                return false;
            }
        }
    } else {
        auto victim = std::min_element(
            entries_.begin(), entries_.end(),
            [](const Entry& a, const Entry& b) { return a.last_use < b.last_use; });
        buf = std::move(victim->buffer);
        entries_.erase(victim);
    }

    rt.snapshot_fixed_to(buf->data());
    entries_.push_back({pos, ++clock_, std::move(buf)});
    sync_ram_telemetry();
    return true;
}

std::int32_t SessionStore::restore_best(model::ModelRuntime& rt, std::size_t lcp,
                                        std::size_t prompt_len) {
    if (prompt_len <= 1 || lcp == 0) return 0;
    const std::size_t limit = std::min(lcp, prompt_len - 1);
    const Entry* best       = nullptr;
    for (const auto& e : entries_) {
        if (e.position > 0 && std::size_t(e.position) <= limit) {
            if (!best || e.position > best->position) best = &e;
        }
    }
    if (!best) return 0;
    rt.restore_fixed_from(best->buffer->data(), best->position);
    const std::int32_t pos = best->position;
    for (auto& e : entries_) {
        if (e.position == pos) {
            e.last_use = ++clock_;
            break;
        }
    }
    drop_above(pos);
    return pos;
}

std::optional<SessionStore::BranchMatch>
SessionStore::find_best_branch(std::span<const std::int32_t> prompt) const {
    if (prompt.size() <= 1) return std::nullopt;
    std::optional<BranchMatch> best;
    for (const auto& b : branches_) {
        const std::size_t lcp = common_prefix(b.tokens, prompt);
        if (b.position > 0 && std::size_t(b.position) <= lcp &&
            std::size_t(b.position) < prompt.size()) {
            if (!best || b.position > best->position) {
                best = BranchMatch{b.id, b.position};
            }
        }
    }
    return best;
}

bool SessionStore::park_branch_payload(std::int32_t pos, std::span<const std::int32_t> seq,
                                       std::shared_ptr<const std::vector<std::uint8_t>> payload,
                                       std::uint64_t protect_branch_id) {
    if (pos <= 0 || seq.size() < std::size_t(pos) || max_branches_ == 0 ||
        branch_budget_bytes_ == 0 || !payload || payload->empty() ||
        payload->size() > branch_budget_bytes_) {
        return false;
    }

    const auto prefix    = seq.subspan(0, std::size_t(pos));
    const std::size_t nb = payload->size();

    for (auto& b : branches_) {
        if (b.position == pos && b.tokens.size() == prefix.size() &&
            std::equal(b.tokens.begin(), b.tokens.end(), prefix.begin())) {
            b.last_use = ++clock_;
            return true;
        }
    }

    // Drop superseded strict-prefix RAM ancestors of this same conversation first so a growing
    // thread does not occupy multiple RAM slots or evict unrelated active conversations.
    for (auto it = branches_.begin(); it != branches_.end();) {
        if (it->id != protect_branch_id && it->position < pos &&
            common_prefix(it->tokens, prefix) == std::size_t(it->position)) {
            branch_bytes_ -= it->data ? it->data->size() : 0;
            it = branches_.erase(it);
        } else {
            ++it;
        }
    }

    while ((branches_.size() >= max_branches_ || branch_bytes_ + nb > branch_budget_bytes_) &&
           !branches_.empty()) {
        auto victim = branches_.end();
        for (auto it = branches_.begin(); it != branches_.end(); ++it) {
            if (it->id == protect_branch_id) continue;
            if (victim == branches_.end() || it->last_use < victim->last_use) victim = it;
        }
        if (victim == branches_.end()) {
            sync_ram_telemetry();
            return false;
        }
        branch_bytes_ -= victim->data ? victim->data->size() : 0;
        branches_.erase(victim);
    }

    Branch br{};
    br.id       = next_branch_id_++;
    br.position = pos;
    br.last_use = ++clock_;
    br.tokens.assign(prefix.begin(), prefix.end());
    br.data = std::move(payload);
    branch_bytes_ += nb;
    branches_.push_back(std::move(br));
    sync_ram_telemetry();
    return true;
}

const void* SessionStore::find_fixed_at(std::int32_t pos) const noexcept {
    for (const auto& e : entries_) {
        if (e.position == pos && e.buffer) return e.buffer->data();
    }
    return nullptr;
}

std::int32_t SessionStore::resolve_snapshot_pos(const model::ModelRuntime& rt,
                                                std::int32_t target_pos,
                                                const void*& fixed_src) const noexcept {
    fixed_src                   = nullptr;
    const std::int32_t live_pos = rt.position();
    if (target_pos > 0 && target_pos < live_pos) {
        if (const void* fixed = find_fixed_at(target_pos)) {
            fixed_src = fixed;
            return target_pos;
        }
        if (rt.can_rewind_in_place(target_pos)) {
            return target_pos;
        }
    }
    if (const void* fixed = find_fixed_at(live_pos)) {
        fixed_src = fixed;
    }
    return live_pos;
}

bool SessionStore::park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                               std::uint64_t protect_branch_id, std::int32_t target_pos) {
    const void* fixed_src  = nullptr;
    const std::int32_t pos = resolve_snapshot_pos(rt, target_pos, fixed_src);
    if (pos <= 0 || seq.size() < std::size_t(pos) || max_branches_ == 0 ||
        branch_budget_bytes_ == 0) {
        return false;
    }
    const auto prefix = seq.subspan(0, std::size_t(pos));
    for (auto& b : branches_) {
        if (b.position == pos && b.tokens.size() == prefix.size() &&
            std::equal(b.tokens.begin(), b.tokens.end(), prefix.begin())) {
            b.last_use = ++clock_;
            return true;
        }
    }
    const std::size_t nb = rt.snapshot_full_bytes(pos);
    if (nb == 0 || nb > branch_budget_bytes_) return false;

    auto buf = std::make_shared<std::vector<std::uint8_t>>(nb);
    rt.snapshot_full_at(buf->data(), pos, fixed_src);
    return park_branch_payload(pos, seq, std::move(buf), protect_branch_id);
}

std::int32_t SessionStore::restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id) {
    for (auto& b : branches_) {
        if (b.id == branch_id && b.data) {
            rt.restore_full_from(b.data->data(), b.data->size(), b.position);
            b.last_use = ++clock_;
            clear();
            take(rt);
            return b.position;
        }
    }
    return 0;
}

void SessionStore::prune_disk_ancestors_for_locked(
    std::uint64_t newest_id, std::vector<std::filesystem::path>& to_unlink) {
    const DiskEntry* newest = nullptr;
    for (const auto& e : disk_entries_) {
        if (e.id == newest_id) {
            newest = &e;
            break;
        }
    }
    if (!newest) return;

    std::vector<std::size_t> ancestors;
    for (std::size_t i = 0; i < disk_entries_.size(); ++i) {
        const auto& e = disk_entries_[i];
        if (e.id == newest->id || e.position >= newest->position) continue;
        if (common_prefix(e.tokens, newest->tokens) == std::size_t(e.position)) {
            ancestors.push_back(i);
        }
    }
    if (ancestors.size() <= kKeepDiskAncestors) return;

    std::sort(ancestors.begin(), ancestors.end(), [&](std::size_t a, std::size_t b) {
        return disk_entries_[a].position > disk_entries_[b].position;
    });

    std::unordered_set<std::uint64_t> chain_ids;
    chain_ids.reserve(ancestors.size() + 1);
    chain_ids.insert(newest->id);
    for (std::size_t idx : ancestors) chain_ids.insert(disk_entries_[idx].id);

    std::unordered_set<std::uint64_t> prune_ids;
    for (std::size_t k = kKeepDiskAncestors; k < ancestors.size(); ++k) {
        const auto& cand    = disk_entries_[ancestors[k]];
        const auto& next_up = disk_entries_[ancestors[k - 1]];
        if (cand.id == restore_protect_id_) continue;
        bool is_fork_point = false;
        for (const auto& other : disk_entries_) {
            if (chain_ids.count(other.id) != 0) continue;
            if (other.position > cand.position &&
                common_prefix(cand.tokens, other.tokens) == std::size_t(cand.position)) {
                const bool also_extends_next =
                    other.position >= next_up.position &&
                    common_prefix(next_up.tokens, other.tokens) == std::size_t(next_up.position);
                if (!also_extends_next) {
                    is_fork_point = true;
                    break;
                }
            }
        }
        if (!is_fork_point) {
            prune_ids.insert(cand.id);
        }
    }
    if (prune_ids.empty()) return;

    auto it = disk_entries_.begin();
    while (it != disk_entries_.end()) {
        if (prune_ids.count(it->id) != 0) {
            disk_bytes_ -= it->file_bytes;
            to_unlink.push_back(it->path);
            it = disk_entries_.erase(it);
        } else {
            ++it;
        }
    }
}

void SessionStore::enable_disk_cache(const DiskCacheConfig& cfg) {
    stop_disk_writer();

    std::vector<std::filesystem::path> to_unlink;
    std::size_t pruned_startup = 0;
    std::size_t loaded_count   = 0;
    std::uint64_t loaded_bytes = 0;

    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        disk_cfg_ = cfg;
        disk_entries_.clear();
        disk_queue_.clear();
        disk_bytes_ = 0;
        if (cfg.dir.empty() || cfg.max_bytes == 0) return;

        std::error_code ec;
        std::filesystem::create_directories(cfg.dir, ec);
        if (ec) {
            spdlog::warn("Failed to create kv-cache-dir {}: {}", cfg.dir.string(), ec.message());
            return;
        }

        const std::uint32_t want_flags =
            (std::uint32_t(cfg.kv_format) & 0xffu) | ((std::uint32_t(cfg.dflash) & 1u) << 8);

        struct LoadedItem {
            DiskEntry entry;
            std::filesystem::file_time_type mtime{};
        };
        std::vector<LoadedItem> items;

        for (const auto& entry : std::filesystem::directory_iterator(cfg.dir, ec)) {
            if (!entry.is_regular_file()) continue;
            if (is_stale_mekv_tmp(entry.path())) {
                to_unlink.push_back(entry.path());
                continue;
            }
            if (entry.path().extension() != ".mekv") continue;
            DiskHeaderV1 hdr{};
            std::uint32_t hdr_bytes        = sizeof(DiskHeaderV1);
            std::uint64_t payload_checksum = 0;
            bool has_checksum              = false;
            std::vector<std::int32_t> toks;
            bool corrupt_ours              = false;
            {
                std::ifstream in(entry.path(), std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
                if (std::memcmp(hdr.magic, kDiskMagic, 8) != 0) continue;
                if (hdr.version != kDiskVerV1 && hdr.version != kDiskVer) continue;
                if (hdr.fingerprint != cfg.fingerprint || hdr.flags != want_flags) continue;

                if (hdr.version == kDiskVer) {
                    hdr_bytes    = sizeof(DiskHeaderV2);
                    has_checksum = true;
                    if (!in.read(reinterpret_cast<char*>(&payload_checksum),
                                 sizeof(payload_checksum))) {
                        corrupt_ours = true;
                    }
                }
                const bool pos_ok =
                    !corrupt_ours && hdr.position > 0 &&
                    (cfg.max_context <= 0 || hdr.position < cfg.max_context) &&
                    hdr.num_tokens == std::uint64_t(hdr.position) && hdr.payload_bytes > 0;
                if (!pos_ok) {
                    corrupt_ours = true;
                } else {
                    const std::uint64_t tok_bytes = hdr.num_tokens * sizeof(std::int32_t);
                    const std::uint64_t fsz       = entry.file_size(ec);
                    if (ec || fsz < hdr_bytes + tok_bytes ||
                        (fsz - hdr_bytes - tok_bytes) != hdr.payload_bytes) {
                        corrupt_ours = true;
                    } else {
                        toks.resize(std::size_t(hdr.num_tokens));
                        if (!in.read(reinterpret_cast<char*>(toks.data()),
                                     std::streamsize(tok_bytes)) ||
                            fnv1a_tokens(toks) != hdr.prefix_hash) {
                            corrupt_ours = true;
                        }
                    }
                }
            }
            if (corrupt_ours) {
                spdlog::warn("Removing corrupt/truncated disk KV file: {}", entry.path().string());
                to_unlink.push_back(entry.path());
                continue;
            }
            const std::uint64_t fsz = entry.file_size(ec);
            if (ec) continue;
            std::error_code mt_ec;
            const auto mt = entry.last_write_time(mt_ec);

            DiskEntry de{};
            de.id               = next_disk_id_++;
            de.path             = entry.path();
            de.position         = hdr.position;
            de.header_bytes     = hdr_bytes;
            de.prefix_hash      = hdr.prefix_hash;
            de.payload_checksum = payload_checksum;
            de.has_checksum     = has_checksum;
            de.snapshot_bytes   = hdr.payload_bytes;
            de.file_bytes       = fsz;
            de.tokens           = std::move(toks);
            items.push_back(
                LoadedItem{std::move(de), mt_ec ? std::filesystem::file_time_type{} : mt});
        }

        // Preserve real recency across restarts so LRU evicts oldest conversations first.
        std::sort(items.begin(), items.end(),
                  [](const LoadedItem& a, const LoadedItem& b) { return a.mtime < b.mtime; });
        for (auto& item : items) {
            item.entry.last_use = ++disk_clock_;
            disk_bytes_ += item.entry.file_bytes;
            disk_entries_.push_back(std::move(item.entry));
        }

        // Prune superseded strict-prefix ancestors on startup (longest leaves first).
        std::vector<std::pair<std::int32_t, std::uint64_t>> by_pos;
        by_pos.reserve(disk_entries_.size());
        for (const auto& de : disk_entries_) by_pos.emplace_back(de.position, de.id);
        std::sort(by_pos.begin(), by_pos.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const std::size_t before_prune = disk_entries_.size();
        for (const auto& [_, id] : by_pos) {
            prune_disk_ancestors_for_locked(id, to_unlink);
        }
        pruned_startup = before_prune - disk_entries_.size();

        // Enforce configured disk cap if pre-existing entries exceed max_bytes.
        while (disk_bytes_ > disk_cfg_.max_bytes && !disk_entries_.empty()) {
            auto victim = std::min_element(
                disk_entries_.begin(), disk_entries_.end(),
                [](const DiskEntry& a, const DiskEntry& b) { return a.last_use < b.last_use; });
            disk_bytes_ -= victim->file_bytes;
            to_unlink.push_back(victim->path);
            disk_entries_.erase(victim);
        }

        loaded_count = disk_entries_.size();
        loaded_bytes = disk_bytes_;
        disk_stop_   = false;
        disk_writer_ = std::thread([this]() { disk_writer_loop(); });
        disk_enabled_.store(true, std::memory_order_release);
    }

    for (const auto& p : to_unlink) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
    spdlog::info(
        "Disk KV prefix cache enabled at {} ({} entries, {:.2f} MiB, cap {:.1f} GiB, pruned {} "
        "superseded ancestors)",
        cfg.dir.string(), loaded_count, double(loaded_bytes) / double(1ULL << 20),
        double(cfg.max_bytes) / double(1ULL << 30), pruned_startup);
}

std::optional<SessionStore::BranchMatch>
SessionStore::find_best_disk(std::span<const std::int32_t> prompt) const {
    if (!disk_cache_enabled() || prompt.size() <= 1) return std::nullopt;
    std::lock_guard<std::mutex> lk(disk_mu_);
    std::optional<BranchMatch> best;
    for (const auto& de : disk_entries_) {
        const std::size_t lcp = common_prefix(de.tokens, prompt);
        if (de.position > 0 && std::size_t(de.position) <= lcp &&
            std::size_t(de.position) < prompt.size()) {
            if (!best || de.position > best->position) {
                best = BranchMatch{de.id, de.position};
            }
        }
    }
    return best;
}

bool SessionStore::has_exact_disk_locked(std::int32_t pos, std::uint64_t ph,
                                         std::span<const std::int32_t> prefix,
                                         bool touch_if_present) {
    for (auto& de : disk_entries_) {
        if (de.position == pos && de.prefix_hash == ph && de.tokens.size() == prefix.size() &&
            std::equal(de.tokens.begin(), de.tokens.end(), prefix.begin())) {
            if (touch_if_present) de.last_use = ++disk_clock_;
            return true;
        }
    }
    for (const auto& q : disk_queue_) {
        if (q.position == pos && q.prefix_hash == ph && q.tokens.size() == prefix.size() &&
            std::equal(q.tokens.begin(), q.tokens.end(), prefix.begin())) {
            return true;
        }
    }
    if (disk_writing_ && inflight_pos_ == pos && inflight_hash_ == ph &&
        inflight_tokens_.size() == prefix.size() &&
        std::equal(inflight_tokens_.begin(), inflight_tokens_.end(), prefix.begin())) {
        return true;
    }
    return false;
}

std::int32_t
SessionStore::best_disk_ancestor_pos_locked(std::span<const std::int32_t> prefix) const {
    std::int32_t best = 0;
    auto consider     = [&](std::int32_t pos, const std::vector<std::int32_t>& toks) {
        if (pos > best && std::size_t(pos) <= prefix.size() &&
            common_prefix(toks, prefix) == std::size_t(pos)) {
            best = pos;
        }
    };
    for (const auto& de : disk_entries_) consider(de.position, de.tokens);
    for (const auto& q : disk_queue_) consider(q.position, q.tokens);
    if (disk_writing_) consider(inflight_pos_, inflight_tokens_);
    return best;
}

bool SessionStore::enqueue_disk_payload(std::int32_t pos, std::span<const std::int32_t> seq,
                                        std::shared_ptr<const std::vector<std::uint8_t>> payload,
                                        std::int32_t min_delta_tokens) {
    if (!disk_cache_enabled() || pos < 256 || seq.size() < std::size_t(pos) || !payload ||
        payload->empty()) {
        return false;
    }

    const auto prefix      = seq.subspan(0, std::size_t(pos));
    const std::uint64_t ph = fnv1a_tokens(prefix);
    const std::uint64_t need_file =
        sizeof(DiskHeaderV2) + prefix.size() * sizeof(std::int32_t) + payload->size();

    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        if (disk_stop_ || need_file > disk_cfg_.max_bytes) return false;
        if (has_exact_disk_locked(pos, ph, prefix, /*touch_if_present=*/true)) return true;
        if (min_delta_tokens > 0) {
            const std::int32_t anc = best_disk_ancestor_pos_locked(prefix);
            if (anc > 0 && (pos - anc) < min_delta_tokens) return false;
        }

        // Keep pending host RAM bounded if NVMe falls behind rapid branch switching.
        while (disk_queue_.size() >= kMaxPendingDiskWrites) {
            auto superseded = disk_queue_.end();
            for (auto it = disk_queue_.begin(); it != disk_queue_.end(); ++it) {
                if (it->position < pos &&
                    common_prefix(it->tokens, prefix) == std::size_t(it->position)) {
                    superseded = it;
                    break;
                }
            }
            if (superseded != disk_queue_.end()) {
                disk_queue_.erase(superseded);
            } else {
                disk_queue_.pop_front();
            }
        }

        PendingDiskWrite job{};
        job.position    = pos;
        job.prefix_hash = ph;
        job.tokens.assign(prefix.begin(), prefix.end());
        job.payload = std::move(payload);
        disk_queue_.push_back(std::move(job));
    }
    disk_cv_.notify_one();
    return true;
}

bool SessionStore::save_disk_branch(const model::ModelRuntime& rt,
                                    std::span<const std::int32_t> seq,
                                    std::int32_t min_delta_tokens, std::int32_t target_pos) {
    if (!disk_cache_enabled()) return false;
    const void* fixed_src  = nullptr;
    const std::int32_t pos = resolve_snapshot_pos(rt, target_pos, fixed_src);
    if (pos < 256 || seq.size() < std::size_t(pos)) return false;

    const auto prefix      = seq.subspan(0, std::size_t(pos));
    const std::uint64_t ph = fnv1a_tokens(prefix);
    const std::size_t nb   = rt.snapshot_full_bytes(pos);
    if (nb == 0) return false;
    const std::uint64_t need_file =
        sizeof(DiskHeaderV2) + prefix.size() * sizeof(std::int32_t) + nb;

    // Fast pre-check under disk_mu_ before doing any GPU->Host transfer.
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        if (disk_stop_ || need_file > disk_cfg_.max_bytes) return false;
        if (has_exact_disk_locked(pos, ph, prefix, /*touch_if_present=*/true)) return true;
        if (min_delta_tokens > 0) {
            const std::int32_t anc = best_disk_ancestor_pos_locked(prefix);
            if (anc > 0 && (pos - anc) < min_delta_tokens) return false;
        }
    }

    // Zero-copy reuse when park_branch() just captured this exact snapshot into RAM.
    std::shared_ptr<const std::vector<std::uint8_t>> payload;
    for (const auto& b : branches_) {
        if (b.position == pos && b.data && b.data->size() == nb &&
            b.tokens.size() == prefix.size() &&
            std::equal(b.tokens.begin(), b.tokens.end(), prefix.begin())) {
            payload = b.data;
            break;
        }
    }
    if (!payload) {
        auto buf = std::make_shared<std::vector<std::uint8_t>>(nb);
        rt.snapshot_full_at(buf->data(), pos, fixed_src);
        payload = std::move(buf);
    }

    return enqueue_disk_payload(pos, seq, std::move(payload), min_delta_tokens);
}

void SessionStore::disk_writer_loop() {
    while (true) {
        PendingDiskWrite job;
        {
            std::unique_lock<std::mutex> lk(disk_mu_);
            disk_cv_.wait(lk, [&]() { return disk_stop_ || !disk_queue_.empty(); });
            if (disk_queue_.empty()) {
                disk_writing_ = false;
                disk_done_cv_.notify_all();
                return;
            }
            job              = std::move(disk_queue_.front());
            disk_queue_.pop_front();
            disk_writing_    = true;
            inflight_pos_    = job.position;
            inflight_hash_   = job.prefix_hash;
            inflight_tokens_ = job.tokens;
        }
        write_disk_job(std::move(job));
    }
}

void SessionStore::write_disk_job(PendingDiskWrite job) {
    const std::size_t nb = job.payload ? job.payload->size() : 0;
    const std::uint64_t need_file =
        sizeof(DiskHeaderV2) + job.tokens.size() * sizeof(std::int32_t) + nb;

    std::ostringstream fn;
    fn << "kv_" << std::hex << job.prefix_hash << "_" << std::dec << job.position << ".mekv";
    const auto final_path = disk_cfg_.dir / fn.str();
    const auto tmp_path   = disk_cfg_.dir / (fn.str() + ".tmp");

    const std::uint64_t payload_crc =
        (nb > 0) ? fnv1a_bytes(job.payload->data(), nb) : 0ULL;

    DiskHeaderV2 hdr{};
    std::memcpy(hdr.base.magic, kDiskMagic, 8);
    hdr.base.version       = kDiskVer;
    hdr.base.flags         = (std::uint32_t(disk_cfg_.kv_format) & 0xffu) |
                             ((std::uint32_t(disk_cfg_.dflash) & 1u) << 8);
    hdr.base.fingerprint   = disk_cfg_.fingerprint;
    hdr.base.position      = job.position;
    hdr.base.max_context   = disk_cfg_.max_context;
    hdr.base.prefix_hash   = job.prefix_hash;
    hdr.base.payload_bytes = nb;
    hdr.base.num_tokens    = job.tokens.size();
    hdr.payload_checksum   = payload_crc;

    bool write_ok = false;
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (out) {
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(job.tokens.data()),
                      std::streamsize(job.tokens.size() * sizeof(std::int32_t)));
            out.write(reinterpret_cast<const char*>(job.payload->data()), std::streamsize(nb));
            out.flush();
            write_ok = out.good();
        }
    }

    if (write_ok) {
        std::error_code ec;
        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            spdlog::warn("Disk KV cache rename failed for {}: {}", final_path.string(),
                         ec.message());
            std::filesystem::remove(tmp_path, ec);
            write_ok = false;
        }
    } else {
        spdlog::warn("Disk KV cache write failed for {}", tmp_path.string());
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    }

    std::vector<std::filesystem::path> to_unlink;
    std::size_t entries_after = 0;
    std::uint64_t bytes_after = 0;
    {
        std::lock_guard<std::mutex> lk(disk_mu_);
        disk_writing_  = false;
        inflight_pos_  = 0;
        inflight_hash_ = 0;
        inflight_tokens_.clear();

        if (write_ok) {
            bool already = false;
            for (auto& de : disk_entries_) {
                if (de.position == job.position && de.prefix_hash == job.prefix_hash &&
                    de.tokens == job.tokens) {
                    de.last_use = ++disk_clock_;
                    already     = true;
                    break;
                }
            }
            if (!already) {
                DiskEntry de{};
                de.id                      = next_disk_id_++;
                de.path                    = final_path;
                de.position                = job.position;
                de.header_bytes            = sizeof(DiskHeaderV2);
                de.prefix_hash             = job.prefix_hash;
                de.payload_checksum        = payload_crc;
                de.has_checksum            = true;
                de.snapshot_bytes          = nb;
                de.file_bytes              = need_file;
                de.last_use                = ++disk_clock_;
                de.tokens                  = std::move(job.tokens);
                const std::uint64_t new_id = de.id;
                disk_bytes_ += de.file_bytes;
                disk_entries_.push_back(std::move(de));

                prune_disk_ancestors_for_locked(new_id, to_unlink);

                while (disk_bytes_ > disk_cfg_.max_bytes && disk_entries_.size() > 1) {
                    auto victim = disk_entries_.end();
                    for (auto it = disk_entries_.begin(); it != disk_entries_.end(); ++it) {
                        if (it->id == new_id || it->id == restore_protect_id_) continue;
                        if (victim == disk_entries_.end() || it->last_use < victim->last_use) {
                            victim = it;
                        }
                    }
                    if (victim == disk_entries_.end()) break;
                    disk_bytes_ -= victim->file_bytes;
                    to_unlink.push_back(victim->path);
                    disk_entries_.erase(victim);
                }
            }
            entries_after = disk_entries_.size();
            bytes_after   = disk_bytes_;
        }
        disk_done_cv_.notify_all();
    }

    for (const auto& p : to_unlink) {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
    if (write_ok && !to_unlink.empty()) {
        spdlog::debug(
            "Disk KV cache persisted pos={} ({:.1f} MiB), pruned {} old file(s), now {} entries "
            "({:.1f} MiB)",
            job.position, double(need_file) / double(1ULL << 20), to_unlink.size(), entries_after,
            double(bytes_after) / double(1ULL << 20));
    }
}

bool SessionStore::read_disk_payload(std::uint64_t disk_id,
                                     std::vector<std::uint8_t>& out_payload,
                                     std::int32_t& out_pos) {
    out_payload.clear();
    out_pos = 0;

    std::filesystem::path entry_path;
    std::size_t off                = 0;
    std::size_t snapshot_bytes     = 0;
    std::int32_t pos               = 0;
    std::uint64_t expected_crc     = 0;
    bool has_checksum              = false;
    bool found                     = false;
    bool failed                    = false;
    std::string fail_reason;

    {
        struct RestoreGuard {
            SessionStore& store;
            ~RestoreGuard() {
                std::lock_guard<std::mutex> lk(store.disk_mu_);
                store.restore_protect_id_ = 0;
            }
        };

        // Declare guard before `in` so the file stream closes before protection is cleared
        // (and before any corrupt-file unlink — required on Windows).
        RestoreGuard guard{*this};
        std::ifstream in;

        {
            std::lock_guard<std::mutex> lk(disk_mu_);
            for (auto& de : disk_entries_) {
                if (de.id != disk_id) continue;
                found        = true;
                entry_path   = de.path;
                pos          = de.position;
                expected_crc = de.payload_checksum;
                has_checksum = de.has_checksum;
                off = std::size_t(de.header_bytes) + de.tokens.size() * sizeof(std::int32_t);
                snapshot_bytes = std::size_t(de.snapshot_bytes);
                in.open(de.path, std::ios::binary);
                if (!in) {
                    failed      = true;
                    fail_reason = "open failed";
                    break;
                }
                restore_protect_id_ = de.id;
                de.last_use         = ++disk_clock_;
                break;
            }
        }
        if (!found) return false;
        if (!failed && pos > 0) {
            in.seekg(std::streamoff(off));
            out_payload.resize(snapshot_bytes);
            if (!in.read(reinterpret_cast<char*>(out_payload.data()),
                         std::streamsize(out_payload.size()))) {
                failed      = true;
                fail_reason = "truncated payload read";
            } else if (has_checksum &&
                       fnv1a_bytes(out_payload.data(), out_payload.size()) != expected_crc) {
                failed      = true;
                fail_reason = "payload checksum mismatch";
            }
        } else if (!failed) {
            failed      = true;
            fail_reason = "invalid position";
        }
        in.close();
    }

    if (failed) {
        out_payload.clear();
        std::filesystem::path to_remove;
        {
            std::lock_guard<std::mutex> lk(disk_mu_);
            for (auto it = disk_entries_.begin(); it != disk_entries_.end(); ++it) {
                if (it->id == disk_id) {
                    disk_bytes_ -= it->file_bytes;
                    to_remove = it->path;
                    disk_entries_.erase(it);
                    break;
                }
            }
        }
        if (!to_remove.empty()) {
            std::error_code ec;
            std::filesystem::remove(to_remove, ec);
            spdlog::warn("Evicted and removed corrupt disk KV file {} ({})", to_remove.string(),
                         fail_reason);
        }
        return false;
    }

    out_pos = pos;
    return true;
}

std::int32_t SessionStore::restore_disk(model::ModelRuntime& rt, std::uint64_t disk_id) {
    std::vector<std::uint8_t> payload;
    std::int32_t pos = 0;
    if (!read_disk_payload(disk_id, payload, pos) || pos <= 0) {
        return 0;
    }
    rt.restore_full_from(payload.data(), payload.size(), pos);
    clear();
    take(rt);
    return pos;
}

} // namespace mengine::engine
