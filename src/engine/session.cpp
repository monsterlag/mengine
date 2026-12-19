#include "engine/session.h"

#include "core/host_memory.h"
#include "model/runtime.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

namespace mengine::engine {
namespace {

constexpr char kDiskMagic[8]        = {'M', 'E', 'K', 'V', '0', '0', '0', '1'};
constexpr std::uint32_t kDiskVer    = 1;

struct DiskHeader {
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

std::uint64_t fnv1a_tokens(std::span<const std::int32_t> toks) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::int32_t t : toks) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(t));
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

SessionStore::SessionStore(std::uint32_t slots) : slots_(slots) {
    const std::uint64_t avail = mem_available_bytes();
    if (avail > 0) {
        branch_budget_bytes_ = std::min<std::size_t>(avail / 4, 8ULL << 30);
    }
}

std::size_t SessionStore::pinned_bytes() const noexcept {
    std::size_t sum = 0;
    for (const auto& e : entries_) {
        if (e.buffer) sum += e.buffer->size();
    }
    for (const auto& b : free_) {
        if (b) sum += b->size();
    }
    return sum;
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

bool SessionStore::park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                               std::uint64_t protect_branch_id) {
    const std::int32_t pos = rt.position();
    if (pos <= 0 || seq.size() < std::size_t(pos)) return false;
    const std::size_t nb = rt.snapshot_full_bytes(pos);
    if (nb == 0 || nb > branch_budget_bytes_) return false;

    while ((branches_.size() >= max_branches_ || branch_bytes_ + nb > branch_budget_bytes_) &&
           !branches_.empty()) {
        auto victim = branches_.end();
        for (auto it = branches_.begin(); it != branches_.end(); ++it) {
            if (it->id == protect_branch_id) continue;
            if (victim == branches_.end() || it->last_use < victim->last_use) victim = it;
        }
        if (victim == branches_.end()) return false;
        branch_bytes_ -= victim->data.size();
        branches_.erase(victim);
    }

    Branch br{};
    br.id       = next_branch_id_++;
    br.position = pos;
    br.last_use = ++clock_;
    br.tokens.assign(seq.begin(), seq.begin() + pos);
    br.data.resize(nb);
    rt.snapshot_full_to(br.data.data());
    branch_bytes_ += br.data.size();
    branches_.push_back(std::move(br));
    return true;
}

std::int32_t SessionStore::restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id) {
    for (auto& b : branches_) {
        if (b.id == branch_id) {
            rt.restore_full_from(b.data.data(), b.data.size(), b.position);
            b.last_use = ++clock_;
            clear();
            take(rt);
            return b.position;
        }
    }
    return 0;
}

void SessionStore::enable_disk_cache(const DiskCacheConfig& cfg) {
    disk_cfg_     = cfg;
    disk_enabled_ = false;
    disk_entries_.clear();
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

    for (const auto& entry : std::filesystem::directory_iterator(cfg.dir, ec)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".mekv") continue;
        std::ifstream in(entry.path(), std::ios::binary);
        DiskHeader hdr{};
        if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
        if (std::memcmp(hdr.magic, kDiskMagic, 8) != 0 || hdr.version != kDiskVer) continue;
        if (hdr.fingerprint != cfg.fingerprint || hdr.flags != want_flags ||
            hdr.position <= 0 || hdr.num_tokens != std::uint64_t(hdr.position)) {
            continue;
        }
        std::vector<std::int32_t> toks(std::size_t(hdr.num_tokens));
        if (!in.read(reinterpret_cast<char*>(toks.data()),
                     std::streamsize(toks.size() * sizeof(std::int32_t)))) {
            continue;
        }
        if (fnv1a_tokens(toks) != hdr.prefix_hash) continue;
        const std::uint64_t fsz = entry.file_size(ec);
        if (ec || fsz < sizeof(hdr) + toks.size() * sizeof(std::int32_t) + hdr.payload_bytes) {
            continue;
        }
        DiskEntry de{};
        de.id             = next_disk_id_++;
        de.path           = entry.path();
        de.position       = hdr.position;
        de.prefix_hash    = hdr.prefix_hash;
        de.snapshot_bytes = hdr.payload_bytes;
        de.file_bytes     = fsz;
        de.last_use       = ++clock_;
        de.tokens         = std::move(toks);
        disk_bytes_ += fsz;
        disk_entries_.push_back(std::move(de));
    }
    disk_enabled_ = true;
    spdlog::info("Disk KV prefix cache enabled at {} ({} entries, {:.2f} MiB)", cfg.dir.string(),
                 disk_entries_.size(), double(disk_bytes_) / double(1ULL << 20));
}

std::optional<SessionStore::BranchMatch>
SessionStore::find_best_disk(std::span<const std::int32_t> prompt) const {
    if (!disk_enabled_ || prompt.size() <= 1) return std::nullopt;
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

bool SessionStore::save_disk_branch(const model::ModelRuntime& rt,
                                    std::span<const std::int32_t> seq) {
    if (!disk_enabled_) return false;
    const std::int32_t pos = rt.position();
    if (pos < 256 || seq.size() < std::size_t(pos)) return false;

    const auto prefix      = seq.subspan(0, std::size_t(pos));
    const std::uint64_t ph = fnv1a_tokens(prefix);
    for (const auto& de : disk_entries_) {
        if (de.position == pos && de.prefix_hash == ph && de.tokens.size() == prefix.size() &&
            std::equal(de.tokens.begin(), de.tokens.end(), prefix.begin())) {
            return true;
        }
    }

    const std::size_t nb = rt.snapshot_full_bytes(pos);
    const std::uint64_t need_file =
        sizeof(DiskHeader) + prefix.size() * sizeof(std::int32_t) + nb;
    if (need_file > disk_cfg_.max_bytes) return false;

    while (disk_bytes_ + need_file > disk_cfg_.max_bytes && !disk_entries_.empty()) {
        auto victim = std::min_element(
            disk_entries_.begin(), disk_entries_.end(),
            [](const DiskEntry& a, const DiskEntry& b) { return a.last_use < b.last_use; });
        std::error_code ec;
        std::filesystem::remove(victim->path, ec);
        disk_bytes_ -= victim->file_bytes;
        disk_entries_.erase(victim);
    }

    std::vector<std::uint8_t> payload(nb);
    rt.snapshot_full_to(payload.data());

    std::ostringstream fn;
    fn << "kv_" << std::hex << ph << "_" << std::dec << pos << ".mekv";
    const auto final_path = disk_cfg_.dir / fn.str();
    const auto tmp_path   = disk_cfg_.dir / (fn.str() + ".tmp");

    DiskHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, 8);
    hdr.version       = kDiskVer;
    hdr.flags         = (std::uint32_t(disk_cfg_.kv_format) & 0xffu) |
                        ((std::uint32_t(disk_cfg_.dflash) & 1u) << 8);
    hdr.fingerprint   = disk_cfg_.fingerprint;
    hdr.position      = pos;
    hdr.max_context   = disk_cfg_.max_context;
    hdr.prefix_hash   = ph;
    hdr.payload_bytes = nb;
    hdr.num_tokens    = prefix.size();

    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(prefix.data()),
                  std::streamsize(prefix.size() * sizeof(std::int32_t)));
        out.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
        if (!out.good()) return false;
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    DiskEntry de{};
    de.id             = next_disk_id_++;
    de.path           = final_path;
    de.position       = pos;
    de.prefix_hash    = ph;
    de.snapshot_bytes = nb;
    de.file_bytes     = need_file;
    de.last_use       = ++clock_;
    de.tokens.assign(prefix.begin(), prefix.end());
    disk_bytes_ += de.file_bytes;
    disk_entries_.push_back(std::move(de));
    return true;
}

std::int32_t SessionStore::restore_disk(model::ModelRuntime& rt, std::uint64_t disk_id) {
    for (auto& de : disk_entries_) {
        if (de.id != disk_id) continue;
        std::ifstream in(de.path, std::ios::binary);
        if (!in) return 0;
        const std::size_t off = sizeof(DiskHeader) + de.tokens.size() * sizeof(std::int32_t);
        in.seekg(std::streamoff(off));
        std::vector<std::uint8_t> payload(std::size_t(de.snapshot_bytes));
        if (!in.read(reinterpret_cast<char*>(payload.data()), std::streamsize(payload.size()))) {
            return 0;
        }
        rt.restore_full_from(payload.data(), payload.size(), de.position);
        de.last_use = ++clock_;
        clear();
        take(rt);
        return de.position;
    }
    return 0;
}

} // namespace mengine::engine
