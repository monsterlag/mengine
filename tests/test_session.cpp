// Unit tests for mengine::engine::SessionStore (RAM branch cache budget, ancestor dedupe,
// async disk persistence, strict-prefix ancestor pruning, fork preservation, and LRU eviction).

#include "engine/session.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace fs = std::filesystem;
using mengine::engine::SessionStore;

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_fail;
    }
}

std::vector<std::int32_t> make_seq(std::size_t n, std::int32_t base = 100) {
    std::vector<std::int32_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = base + static_cast<std::int32_t>(i);
    return v;
}

std::shared_ptr<const std::vector<std::uint8_t>> make_payload(std::size_t n, std::uint8_t tag) {
    return std::make_shared<std::vector<std::uint8_t>>(n, tag);
}

void test_ram_branch_budget_and_ancestor_dedupe() {
    SessionStore store(/*slots=*/4, /*branch_budget_bytes=*/4096ULL, /*max_branches=*/3);
    expect(store.branch_budget_bytes() == 4096ULL, "explicit RAM budget applied");
    expect(store.max_branches() == 3, "explicit max_branches applied");

    auto a1 = make_seq(500, 10);
    auto a2 = make_seq(900, 10); // strict extension of a1
    auto b1 = make_seq(500, 50000);
    auto c1 = make_seq(500, 90000);

    expect(store.park_branch_payload(500, a1, make_payload(1024, 1)), "park a1");
    expect(store.branch_count() == 1 && store.branch_bytes() == 1024, "a1 accounting");

    // Growing A1 -> A2 replaces A1 rather than consuming a second slot.
    expect(store.park_branch_payload(900, a2, make_payload(1500, 2)), "park a2");
    expect(store.branch_count() == 1 && store.branch_bytes() == 1500, "a1 deduped by a2");

    // Exact duplicate is a no-op.
    expect(store.park_branch_payload(900, a2, make_payload(1500, 2)), "duplicate a2 ok");
    expect(store.branch_count() == 1, "duplicate did not add slot");

    // Distinct branches B and C fit within 3 slots / 4096 B.
    expect(store.park_branch_payload(500, b1, make_payload(1024, 3)), "park b1");
    expect(store.park_branch_payload(500, c1, make_payload(1024, 4)), "park c1");
    expect(store.branch_count() == 3 && store.branch_bytes() == 3548, "3 branches stored");

    auto a2_q = a2;
    a2_q.push_back(999999);
    auto m = store.find_best_branch(a2_q);
    expect(m.has_value() && m->position == 900, "find_best_branch hits a2");

    // Adding D evicts LRU (B1, since A2 is protected).
    auto d1 = make_seq(500, 120000);
    expect(store.park_branch_payload(500, d1, make_payload(1024, 5), m ? m->id : 0), "park d1");
    expect(store.branch_count() == 3, "capped at max_branches=3");
    expect(store.find_best_branch(a2_q).has_value(), "protected a2 survived eviction");

    // Oversized payload rejected without evicting existing branches.
    expect(!store.park_branch_payload(500, d1, make_payload(5000, 9)), "reject > budget");
    expect(store.branch_count() == 3, "existing branches untouched on reject");
    std::cout << "PASS test_ram_branch_budget_and_ancestor_dedupe\n";
}

void test_async_disk_pruning_fork_and_lru() {
    const fs::path tmp = fs::temp_directory_path() / "mengine_test_session_kv";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // Leave a stale .mekv.tmp file to verify startup cleanup.
    {
        std::ofstream stale(tmp / "kv_deadbeef_1024.mekv.tmp", std::ios::binary);
        stale << "stale";
    }

    SessionStore::DiskCacheConfig cfg{};
    cfg.dir         = tmp;
    cfg.max_bytes   = 64ULL << 20;
    cfg.fingerprint = 0x123456789abcdef0ULL;
    cfg.kv_format   = 1;
    cfg.dflash      = 1;
    cfg.max_context = 65536;

    {
        SessionStore store(4, 4096ULL, 4);
        expect(store.disk_max_bytes() == 0ULL, "disk_max_bytes 0 before enable");
        store.enable_disk_cache(cfg);
        expect(store.disk_max_bytes() == cfg.max_bytes, "disk_max_bytes matches cfg");
        expect(!fs::exists(tmp / "kv_deadbeef_1024.mekv.tmp"), "stale .mekv.tmp removed on start");

        auto a0           = make_seq(2000, 100);
        auto a_small_step = make_seq(2500, 100);
        auto a1           = make_seq(10000, 100);
        auto a2           = make_seq(20000, 100);
        auto a3           = make_seq(30000, 100);
        auto a4           = make_seq(40000, 100);

        expect(store.enqueue_disk_payload(2000, a0, make_payload(2048, 0x11), 8192), "enqueue a0");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 1, "1 entry after a0");

        // Delta 500 < 8192 -> throttled.
        expect(!store.enqueue_disk_payload(2500, a_small_step, make_payload(2048, 0x12), 8192),
               "small delta throttled");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 1, "still 1 entry after throttled write");

        // min_delta=0 forces write (e.g. park/shutdown).
        expect(store.enqueue_disk_payload(10000, a1, make_payload(4096, 0x22), 0), "enqueue a1");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 2, "a0 parent + a1 latest");

        // 20K arrives -> keeps 10K (parent) + 20K (latest), prunes 2K.
        expect(store.enqueue_disk_payload(20000, a2, make_payload(4096, 0x33), 8192), "enqueue a2");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 2, "a0 pruned, 10K + 20K kept");

        // Sibling branch B1 forking at 10K.
        auto b1 = a1;
        b1.resize(15000);
        for (std::size_t i = 10000; i < 15000; ++i) b1[i] = 900000 + static_cast<std::int32_t>(i);
        expect(store.enqueue_disk_payload(15000, b1, make_payload(4096, 0x44), 0), "enqueue b1");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 3, "10K fork + 20K A + 15K B");

        // A grows 20K -> 30K: 20K is parent, 10K is exact fork point -> both kept.
        expect(store.enqueue_disk_payload(30000, a3, make_payload(4096, 0x55), 8192), "enqueue a3");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 4, "10K fork + 20K parent + 30K A + 15K B");

        // A grows 30K -> 40K: 30K becomes parent, 20K is neither fork nor parent -> 20K pruned.
        expect(store.enqueue_disk_payload(40000, a4, make_payload(4096, 0x66), 8192), "enqueue a4");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 4, "20K pruned; 10K fork + 30K parent + 40K A + 15K B");

        auto a4_q = a4;
        a4_q.push_back(777);
        auto hit_a = store.find_best_disk(a4_q);
        expect(hit_a.has_value() && hit_a->position == 40000, "find_best_disk hits a4");

        auto b1_q = b1;
        b1_q.push_back(777);
        auto hit_b = store.find_best_disk(b1_q);
        expect(hit_b.has_value() && hit_b->position == 15000, "find_best_disk hits b1");

        auto fork_q = a1;
        fork_q.push_back(888888);
        auto hit_fork = store.find_best_disk(fork_q);
        expect(hit_fork.has_value() && hit_fork->position == 10000, "exact fork point preserved");
    }

    // Reload from disk in a fresh SessionStore and confirm all 4 files survive intact.
    {
        SessionStore reloaded(4, 4096ULL, 4);
        reloaded.enable_disk_cache(cfg);
        expect(reloaded.disk_entry_count() == 4, "reload kept all 4 entries");
    }

    // Reload with a tight max_bytes cap to verify startup LRU enforcement.
    {
        auto tight      = cfg;
        tight.max_bytes = 250ULL * 1024ULL; // smaller than all 4 files combined (~385 KiB)
        SessionStore capped(4, 4096ULL, 4);
        capped.enable_disk_cache(tight);
        expect(capped.disk_bytes() <= tight.max_bytes && capped.disk_entry_count() < 4,
               "startup cap evicted oldest entries");
    }

    fs::remove_all(tmp, ec);
    std::cout << "PASS test_async_disk_pruning_fork_and_lru\n";
}

void test_disk_checksum_v1_compat_and_corrupt_recovery() {
    const fs::path tmp = fs::temp_directory_path() / "mengine_test_session_kv_integrity";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    SessionStore::DiskCacheConfig cfg{};
    cfg.dir         = tmp;
    cfg.max_bytes   = 64ULL << 20;
    cfg.fingerprint = 0xfeedfacecafebeefULL;
    cfg.kv_format   = 2;
    cfg.dflash      = 1;
    cfg.max_context = 65536;

    auto seq = make_seq(2000, 42);
    auto q   = seq;
    q.push_back(99999);

    // 1. V2 write -> exact read_disk_payload -> bit-flip corruption -> auto-evict + unlink.
    {
        SessionStore store(4, 4096ULL, 4);
        store.enable_disk_cache(cfg);
        auto payload = make_payload(4096, 0x5a);
        expect(store.enqueue_disk_payload(2000, seq, payload, 0), "enqueue v2 payload");
        store.flush_disk_writes();
        expect(store.disk_entry_count() == 1, "1 v2 entry written");

        auto hit = store.find_best_disk(q);
        expect(hit.has_value() && hit->position == 2000, "v2 match found");

        std::vector<std::uint8_t> loaded;
        std::int32_t loaded_pos = 0;
        expect(store.read_disk_payload(hit->id, loaded, loaded_pos), "v2 checksum read ok");
        expect(loaded_pos == 2000 && loaded == *payload, "v2 payload byte-identical");

        // Locate the written .mekv file and corrupt its last payload byte.
        fs::path mekv_path;
        for (const auto& e : fs::directory_iterator(tmp)) {
            if (e.path().extension() == ".mekv") mekv_path = e.path();
        }
        expect(!mekv_path.empty(), "located v2 .mekv file");
        {
            std::fstream io(mekv_path, std::ios::binary | std::ios::in | std::ios::out);
            io.seekg(-1, std::ios::end);
            char b = 0;
            io.read(&b, 1);
            b ^= 0x01;
            io.seekp(-1, std::ios::end);
            io.write(&b, 1);
            io.flush();
        }

        // Corrupt read must fail, evict entry, drop bytes to 0, and remove file from disk.
        expect(!store.read_disk_payload(hit->id, loaded, loaded_pos), "corrupt v2 rejected");
        expect(store.disk_entry_count() == 0 && store.disk_bytes() == 0,
               "corrupt v2 evicted from index");
        expect(!fs::exists(mekv_path), "corrupt v2 file unlinked from disk");
        expect(!store.find_best_disk(q).has_value(), "corrupt v2 no longer matches");
    }

    // 2. Startup scan: valid v1 .mekv stays compatible; truncated matching .mekv is unlinked.
    {
        struct LegacyV1Header {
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
        std::uint64_t ph = 14695981039346656037ULL;
        for (std::int32_t t : seq) {
            ph ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(t));
            ph *= 1099511628211ULL;
        }
        const std::vector<std::uint8_t> v1_payload(1024, 0x3c);
        LegacyV1Header hdr{};
        std::memcpy(hdr.magic, "MEKV0001", 8);
        hdr.version       = 1;
        hdr.flags         = (std::uint32_t(cfg.kv_format) & 0xffu) | ((std::uint32_t(cfg.dflash) & 1u) << 8);
        hdr.fingerprint   = cfg.fingerprint;
        hdr.position      = 2000;
        hdr.max_context   = cfg.max_context;
        hdr.prefix_hash   = ph;
        hdr.payload_bytes = v1_payload.size();
        hdr.num_tokens    = seq.size();

        const fs::path v1_path = tmp / "kv_legacy_v1_2000.mekv";
        {
            std::ofstream out(v1_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(seq.data()),
                      std::streamsize(seq.size() * sizeof(std::int32_t)));
            out.write(reinterpret_cast<const char*>(v1_payload.data()),
                      std::streamsize(v1_payload.size()));
        }

        const fs::path trunc_path = tmp / "kv_truncated_2000.mekv";
        {
            std::ofstream out(trunc_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(seq.data()),
                      std::streamsize(seq.size() * sizeof(std::int32_t)));
            // Truncated: write only 16 of 1024 payload bytes.
            out.write(reinterpret_cast<const char*>(v1_payload.data()), 16);
        }

        SessionStore reloaded(4, 4096ULL, 4);
        reloaded.enable_disk_cache(cfg);
        expect(!fs::exists(trunc_path), "truncated .mekv removed on startup scan");
        expect(fs::exists(v1_path) && reloaded.disk_entry_count() == 1,
               "valid legacy v1 .mekv preserved on startup scan");
        auto hit = reloaded.find_best_disk(q);
        expect(hit.has_value() && hit->position == 2000, "legacy v1 entry matched");
        std::vector<std::uint8_t> loaded;
        std::int32_t loaded_pos = 0;
        expect(reloaded.read_disk_payload(hit->id, loaded, loaded_pos) && loaded_pos == 2000 &&
                   loaded == v1_payload,
               "legacy v1 payload restored intact");
    }

    fs::remove_all(tmp, ec);
    std::cout << "PASS test_disk_checksum_v1_compat_and_corrupt_recovery\n";
}

} // namespace

int main() {
    test_ram_branch_budget_and_ancestor_dedupe();
    test_async_disk_pruning_fork_and_lru();
    test_disk_checksum_v1_compat_and_corrupt_recovery();
    if (g_fail > 0) {
        std::cerr << g_fail << " session test failure(s)\n";
        return 1;
    }
    std::cout << "ALL SESSION TESTS PASSED!\n";
    return 0;
}
