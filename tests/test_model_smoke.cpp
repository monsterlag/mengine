// Live end-to-end GPU smoke test on the real Muse Glimmer 1.5 NVFP4 + DFlash-2 checkpoints.
// Verifies:
//   1. Parallel NVFP4 target + DFlash-2 weight loading
//   2. Target prefill + plain greedy decode (64 tokens)
//   3. DFlash-2 speculative greedy decode (64 tokens) matches plain greedy 100% token-for-token!
//   4. Reports exact throughput (tok/s) and DFlash-2 accepted tokens/round.

#include "model/runtime.h"
#include "model/step_graph.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

namespace {
std::filesystem::path find_model_dir() {
    namespace fs = std::filesystem;
    std::vector<fs::path> cands;
    if (const char* env = std::getenv("MENGINE_MODEL_DIR"); env && *env) cands.emplace_back(env);
    cands.emplace_back("models/Muse-Glimmer-1.5-30B-NVFP4-Abliterated");
    cands.emplace_back("models/Muse-Glimmer-1.5-30B-NVFP4");
    cands.emplace_back("../models/Muse-Glimmer-1.5-30B-NVFP4-Abliterated");
    cands.emplace_back("../models/Muse-Glimmer-1.5-30B-NVFP4");
    cands.emplace_back("/mnt/data/muse-glimmer-1.5/model-abliterated");
    cands.emplace_back("/mnt/data/muse-glimmer-1.5/model");
    for (const auto& d : cands) {
        if (fs::is_regular_file(d / "config.json")) return d;
    }
    return {};
}

std::filesystem::path find_dflash_dir(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> cands;
    if (const char* env = std::getenv("MENGINE_DFLASH_DIR"); env && *env) cands.emplace_back(env);
    cands.emplace_back(model_dir / "dflash2");
    cands.emplace_back(model_dir.parent_path() / "dflash2");
    for (const auto& d : cands) {
        if (fs::is_regular_file(d / "config.json")) return d;
    }
    return {};
}
} // namespace

int main() {
    using namespace mengine;
    using namespace mengine::model;

    const auto model_dir = find_model_dir();
    if (model_dir.empty()) {
        std::printf("SKIP: no Muse Glimmer 1.5 checkpoint found (set MENGINE_MODEL_DIR to run)\n");
        return 0;
    }

    RuntimeOptions opts{};
    opts.model_dir     = model_dir;
    opts.dflash_dir    = find_dflash_dir(model_dir);
    opts.max_context   = 16384;
    opts.prefill_chunk = 4096;
    opts.kv_cache      = KvCacheStorage::NVFP4;

    ModelRuntime rt(opts);

    // Real Muse Glimmer 1.5 coding prompt:
    // <|begin_of_text|><|start|>user<|message|>Write a clean C++ implementation of merge sort with a brief explanation.<|eot|><|start|>assistant
    std::vector<std::int32_t> prompt = {
        200000, 200022, 1556, 200023, 10064, 262, 7485, 354, 1881, 10889,
        323, 20694, 5638, 517, 262, 17867, 20966, 26, 200008, 200022, 140680};

    constexpr int kGenTokens = 256;

    // 1. Plain greedy decode (no DFlash-2)
    std::vector<std::int32_t> plain_out;
    {
        StepRunner runner(rt, /*use_graphs=*/true, /*enable_dflash=*/false);
        runner.warmup_graphs();
        kernels::SamplingConfig sc{};
        sc.temperature = 0.0f;
        runner.set_sampling(sc);

        rt.reset();
        PrefillStats pstats{};
        rt.prefill(prompt, &pstats);
        auto first = runner.first_token(std::int32_t(prompt.size()));
        plain_out.push_back(first.licensed[0]);

        double decode_sec = 0.0;
        std::int32_t anchor = first.licensed[0];
        while (int(plain_out.size()) < kGenTokens) {
            auto r = runner.step(anchor, {}, false, false);
            decode_sec += r.seconds;
            for (std::int32_t tok : r.tokens()) {
                plain_out.push_back(tok);
                if (int(plain_out.size()) >= kGenTokens) break;
            }
            anchor = r.licensed[r.count - 1];
        }
        std::printf("[Plain Greedy] prefill=%d tok in %.2fms | decode=%zu tok in %.2fms (%.1f tok/s)\n",
                    pstats.tokens, pstats.seconds * 1e3, plain_out.size() - 1, decode_sec * 1e3,
                    double(plain_out.size() - 1) / decode_sec);
    }

    // 2. DFlash-2 greedy speculative decode (k = 15 drafts/round)
    std::vector<std::int32_t> df_out;
    {
        StepRunner runner(rt, /*use_graphs=*/true, /*enable_dflash=*/true);
        runner.warmup_graphs();
        kernels::SamplingConfig sc{};
        sc.temperature = 0.0f;
        runner.set_sampling(sc);

        rt.reset();
        PrefillStats pstats{};
        rt.prefill(prompt, &pstats);
        auto first = runner.first_token(std::int32_t(prompt.size()));
        df_out.push_back(first.licensed[0]);

        double decode_sec       = 0.0;
        int rounds              = 0;
        int total_accepted      = 0;
        int total_drafted       = 0;
        std::int32_t anchor     = first.licensed[0];
        std::vector<std::int32_t> next_drafts(first.dflash_drafts,
                                              first.dflash_drafts + first.dflash_count);

        while (int(df_out.size()) < kGenTokens) {
            const int rem = kGenTokens - int(df_out.size());
            const int use_k = std::min<int>(int(next_drafts.size()), std::max(0, rem - 1));
            auto r = runner.step(anchor, std::span<const std::int32_t>(next_drafts.data(), use_k),
                                 /*drafts_from_dflash=*/true, /*run_dflash_draft=*/true);
            if (rounds < 6) {
                std::printf("  round %d (pos=%d): acc=%d/%d | drafts:", rounds, rt.position() - r.count, r.accepted, use_k);
                for (int j = 0; j < std::min(8, use_k); ++j) std::printf(" %d", next_drafts[j]);
                std::printf(" | licensed:");
                for (int j = 0; j < r.count; ++j) std::printf(" %d", r.licensed[j]);
                std::printf("\n");
            }
            decode_sec += r.seconds;
            ++rounds;
            total_drafted += use_k;
            total_accepted += r.accepted;
            for (std::int32_t tok : r.tokens()) {
                df_out.push_back(tok);
                if (int(df_out.size()) >= kGenTokens) break;
            }
            anchor = r.licensed[r.count - 1];
            next_drafts.assign(r.dflash_drafts, r.dflash_drafts + r.dflash_count);
        }
        std::printf(
            "[DFlash-2 Greedy] prefill=%d tok in %.2fms | decode=%zu tok in %.2fms (%.1f tok/s) | "
            "rounds=%d avg_licensed=%.2f/round acc=%d/%d (%.1f%%)\n",
            pstats.tokens, pstats.seconds * 1e3, df_out.size() - 1, decode_sec * 1e3,
            double(df_out.size() - 1) / decode_sec, rounds,
            double(df_out.size() - 1) / std::max(1, rounds), total_accepted, total_drafted,
            100.0 * double(total_accepted) / std::max(1, total_drafted));
    }

    // 3. Assert 100% lossless greedy token-for-token exactness!
    int mismatches = 0;
    for (int i = 0; i < kGenTokens; ++i) {
        if (plain_out[i] != df_out[i]) {
            if (mismatches < 10) {
                std::fprintf(stderr, "MISMATCH at pos %d: plain=%d vs dflash=%d\n", i, plain_out[i],
                             df_out[i]);
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "FAILED: %d/%d token mismatches between plain and DFlash-2!\n",
                     mismatches, kGenTokens);
        return 1;
    }
    std::printf("EXACT MATCH: %d/%d tokens bit-identical between plain and DFlash-2!\n", kGenTokens,
                kGenTokens);
    std::printf("Generated %d token IDs:", kGenTokens);
    for (int i = 0; i < kGenTokens; ++i) std::printf(" %d", plain_out[i]);
    std::printf("\n");
    return 0;
}
