// mengine-bench: prefill, decode, speculative acceptance, and coding-chat benchmark suite
// for Meta Muse Glimmer 1.5 (30B dense NVFP4 + DFlash-2).

#include "mengine/engine.h"
#include "serve/cli_common.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using json = nlohmann::json;

struct BenchTest {
    std::uint32_t n_prompt = 0;
    std::uint32_t n_gen    = 0;
    std::string label;
};

struct BenchOptions {
    bool help_requested = false;
    mengine::EngineOptions engine;
    std::vector<std::uint32_t> prompt_lens;
    std::vector<std::uint32_t> gen_lens;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pp_tg_pairs;
    bool coding_chat  = false;
    int repetitions   = 3;
    int warmup        = 1;
    bool sample       = false;
    float temperature = 1.0F;
    float top_p       = 0.95F;
    bool json_output  = false;
    std::filesystem::path output_file;
    mengine::serve::LogLevel log_level = mengine::serve::LogLevel::Warning;
};

std::vector<std::uint32_t> parse_csv_u32(std::string_view s, const char* label) {
    std::vector<std::uint32_t> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t comma = s.find(',', pos);
        const std::string tok(
            s.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos));
        const auto v = mengine::serve::parse_u64(tok.c_str(), label);
        out.push_back(static_cast<std::uint32_t>(v));
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " --model-dir PATH [bench options] [engine options]\n"
           "\nBenchmark:\n"
           "  -p, --prompt-len LIST     comma-separated prefill lengths (e.g. 512,2048,4096)\n"
           "  -n, --gen-len LIST        comma-separated decode lengths (e.g. 128,256)\n"
           "  --pp-tg P,G               paired prefill+decode test (repeatable)\n"
           "  --coding-chat             two-turn realistic coding chat benchmark (measures DFlash-2)\n"
           "  -r, --repetitions N       measured repetitions per test (default 3)\n"
           "  --warmup N                unmeasured warmup runs per test (default 1)\n"
           "  --sample                  use stochastic sampling (default greedy temp=0)\n"
           "  --json                    output JSON report\n"
           "  -o, --output FILE         also write report to FILE\n"
           "  --log-level LEVEL         log verbosity (default warning)\n"
           "\nEngine:\n" +
           mengine::serve::engine_flags_usage();
}

BenchOptions parse_args(int argc, char** argv) {
    BenchOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const mengine::serve::RequireValue val = [&](const char* flag) -> const char* {
            if (++i >= argc) throw std::invalid_argument(std::string(flag) + " needs a value");
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            o.help_requested = true;
            return o;
        }
        if (mengine::serve::parse_engine_flag(arg, val, o.engine)) continue;
        if (arg == "-p" || arg == "--prompt-len") {
            auto v = parse_csv_u32(val("--prompt-len"), "prompt-len");
            o.prompt_lens.insert(o.prompt_lens.end(), v.begin(), v.end());
        } else if (arg == "-n" || arg == "--gen-len") {
            auto v = parse_csv_u32(val("--gen-len"), "gen-len");
            o.gen_lens.insert(o.gen_lens.end(), v.begin(), v.end());
        } else if (arg == "--pp-tg") {
            auto v = parse_csv_u32(val("--pp-tg"), "pp-tg");
            if (v.size() != 2) throw std::invalid_argument("--pp-tg expects P,G");
            o.pp_tg_pairs.emplace_back(v[0], v[1]);
        } else if (arg == "--coding-chat") {
            o.coding_chat = true;
        } else if (arg == "-r" || arg == "--repetitions") {
            o.repetitions = std::max(1, mengine::serve::parse_nonnegative_int(val("-r"), "reps"));
        } else if (arg == "--warmup") {
            o.warmup = mengine::serve::parse_nonnegative_int(val("--warmup"), "warmup");
        } else if (arg == "--sample") {
            o.sample = true;
        } else if (arg == "--json") {
            o.json_output = true;
        } else if (arg == "-o" || arg == "--output") {
            o.output_file = val("--output");
        } else if (arg == "--log-level") {
            o.log_level = mengine::serve::parse_log_level(val("--log-level"));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    mengine::serve::validate_engine_options(o.engine);
    if (!o.coding_chat && o.prompt_lens.empty() && o.gen_lens.empty() && o.pp_tg_pairs.empty()) {
        o.prompt_lens = {512, 2048, 4096};
        o.gen_lens    = {256};
    }
    return o;
}

std::string gpu_name(int device) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return "unknown";
    return prop.name;
}

std::vector<mengine::TokenId> build_corpus(const mengine::Engine& engine, std::size_t min_tokens) {
    static constexpr std::string_view kSeedText =
        "In high-performance GPU inference engines for dense quantized transformers, "
        "memory bandwidth governs autoregressive decoding while tensor core throughput "
        "governs long-context prefill. Meta Muse Glimmer 1.5 combines 39 local sliding-window "
        "attention layers with 13 global NoPE layers compressed into unit-scale NVFP4 KV pages. "
        "Block-16 DFlash-2 speculative decoding drafts 15 future tokens in a single bidirectional "
        "5-layer forward pass, verifying up to 16 tokens per target step.\n\n"
        "```cpp\n"
        "template <typename T>\n"
        "void merge_sort(std::vector<T>& arr, std::size_t lo, std::size_t hi) {\n"
        "    if (hi - lo <= 1) return;\n"
        "    const std::size_t mid = lo + (hi - lo) / 2;\n"
        "    merge_sort(arr, lo, mid);\n"
        "    merge_sort(arr, mid, hi);\n"
        "    std::inplace_merge(arr.begin() + lo, arr.begin() + mid, arr.begin() + hi);\n"
        "}\n"
        "```\n\n";
    auto base = engine.tokenize_text(kSeedText);
    if (base.empty()) base = {100, 200, 300, 400};
    std::vector<mengine::TokenId> corpus;
    corpus.reserve(min_tokens + base.size());
    while (corpus.size() < min_tokens) {
        corpus.insert(corpus.end(), base.begin(), base.end());
    }
    return corpus;
}

struct RowSummary {
    std::string label;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t gen_tokens    = 0;
    double mean_pp_tps          = 0.0;
    double mean_tg_tps          = 0.0;
    double std_tg_tps           = 0.0;
    double mean_tok_per_round   = 0.0;
    std::uint64_t total_rounds  = 0;
    std::uint64_t total_acc     = 0;
    std::uint64_t total_draft   = 0;
};

RowSummary summarize(std::string label, const std::vector<mengine::GenerationResult>& reps) {
    RowSummary s;
    s.label = std::move(label);
    if (reps.empty()) return s;
    std::vector<double> pp_tps, tg_tps;
    for (const auto& r : reps) {
        s.prompt_tokens = r.prompt.prompt_tokens;
        const std::size_t gen = r.generated_token_ids.size();
        s.gen_tokens          = static_cast<std::uint32_t>(gen);
        const std::size_t pf  = r.prompt.prompt_tokens - r.reused_prompt_tokens;
        if (pf > 0 && r.timings.prefill_seconds > 0.0) {
            pp_tps.push_back(double(pf) / r.timings.prefill_seconds);
        }
        const std::size_t dec = gen > 0 ? gen - 1 : 0;
        if (dec > 0 && r.timings.decode_seconds > 0.0) {
            tg_tps.push_back(double(dec) / r.timings.decode_seconds);
        }
        s.total_rounds += r.speculative.rounds;
        s.total_acc += r.speculative.accepted_tokens;
        s.total_draft += r.speculative.drafted_tokens;
    }
    auto avg = [](const std::vector<double>& v) {
        if (v.empty()) return 0.0;
        return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    };
    s.mean_pp_tps = avg(pp_tps);
    s.mean_tg_tps = avg(tg_tps);
    if (tg_tps.size() > 1) {
        double var = 0.0;
        for (double x : tg_tps) var += (x - s.mean_tg_tps) * (x - s.mean_tg_tps);
        s.std_tg_tps = std::sqrt(var / double(tg_tps.size() - 1));
    }
    if (s.total_rounds > 0) {
        s.mean_tok_per_round = 1.0 + double(s.total_acc) / double(s.total_rounds);
    }
    return s;
}

mengine::RequestOptions make_bench_req(std::uint32_t max_new, const BenchOptions& opt,
                                       std::uint64_t seed, bool raw) {
    mengine::RequestOptions req;
    req.execution.requested_output_tokens = std::max<std::uint32_t>(1, max_new);
    req.execution.allow_prefix_reuse      = false;
    if (opt.sample) {
        req.execution.sampling.temperature = opt.temperature;
        req.execution.sampling.top_p       = opt.top_p;
        req.execution.sampling.seed        = seed;
    } else {
        req.execution.sampling.temperature = 0.0F;
    }
    req.stop.include_model_defaults = false;
    req.output.raw                  = raw;
    return req;
}

} // namespace

int main(int argc, char** argv) {
    BenchOptions opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "mengine-bench: " << e.what() << '\n' << usage_text(argv[0]);
        return 1;
    }
    if (opt.help_requested) {
        std::cout << usage_text(argv[0]);
        return 0;
    }
    mengine::serve::configure_logging(opt.log_level);

    try {
        std::cerr << "[mengine-bench] loading " << opt.engine.model_dir.string() << '\n';
        mengine::Engine engine(opt.engine);
        const auto load = engine.load_summary();
        const auto mem  = engine.memory_summary();
        const std::string gpu = gpu_name(opt.engine.device);

        std::vector<BenchTest> tests;
        for (auto p : opt.prompt_lens) {
            tests.push_back({p, 0, "pp" + std::to_string(p)});
        }
        for (auto g : opt.gen_lens) {
            tests.push_back({64, g, "tg" + std::to_string(g)});
        }
        for (auto [p, g] : opt.pp_tg_pairs) {
            tests.push_back({p, g, "pp" + std::to_string(p) + "+tg" + std::to_string(g)});
        }

        std::size_t max_p = 128;
        for (const auto& t : tests) max_p = std::max<std::size_t>(max_p, t.n_prompt);
        const auto corpus = build_corpus(engine, max_p);

        std::vector<RowSummary> rows;
        std::uint64_t seed = 1;

        if (opt.coding_chat) {
            const std::uint32_t n_gen = opt.gen_lens.empty() ? 256 : opt.gen_lens.front();
            std::vector<mengine::GenerationResult> turn1_reps, turn2_reps;
            for (int r = -opt.warmup; r < opt.repetitions; ++r) {
                std::cerr << "[mengine-bench] coding-chat " << (r < 0 ? "warmup" : "rep") << ' '
                          << (r < 0 ? (r + opt.warmup + 1) : (r + 1)) << '\n';
                mengine::PromptInput in;
                in.messages.push_back(
                    {.role = mengine::ChatRole::User,
                     .content = "Write a clean C++20 function that reverses a singly linked list "
                                "and include brief unit tests."});
                auto req1 = make_bench_req(n_gen, opt, seed++, /*raw=*/false);
                auto res1 = engine.generate(engine.prepare(in), std::move(req1));
                if (r >= 0) turn1_reps.push_back(res1);

                in.messages.push_back({.role              = mengine::ChatRole::Assistant,
                                       .content           = res1.content,
                                       .reasoning_content = res1.reasoning});
                in.messages.push_back(
                    {.role = mengine::ChatRole::User,
                     .content = "Now adapt it for a doubly linked list and explain the pointer "
                                "updates."});
                auto req2 = make_bench_req(n_gen, opt, seed++, /*raw=*/false);
                req2.execution.allow_prefix_reuse = true;
                auto res2 = engine.generate(engine.prepare(in), std::move(req2));
                if (r >= 0) turn2_reps.push_back(std::move(res2));
            }
            rows.push_back(summarize("coding-turn1", turn1_reps));
            rows.push_back(summarize("coding-turn2", turn2_reps));
        }

        for (const auto& t : tests) {
            std::cerr << "[mengine-bench] running " << t.label << '\n';
            std::vector<mengine::TokenId> toks(corpus.begin(), corpus.begin() + t.n_prompt);
            const std::uint32_t req_gen = t.n_gen == 0 ? 1 : t.n_gen;
            for (int w = 0; w < opt.warmup; ++w) {
                (void)engine.generate(engine.prepare_tokens(toks, false),
                                      make_bench_req(req_gen, opt, seed++, /*raw=*/true));
            }
            std::vector<mengine::GenerationResult> reps;
            for (int r = 0; r < opt.repetitions; ++r) {
                reps.push_back(engine.generate(engine.prepare_tokens(toks, false),
                                               make_bench_req(req_gen, opt, seed++, /*raw=*/true)));
            }
            rows.push_back(summarize(t.label, reps));
        }

        std::string report;
        if (opt.json_output) {
            json j;
            j["gpu"]          = gpu;
            j["model"]        = load.model_name;
            j["load_seconds"] = load.load_seconds;
            j["kv_cache"]     = std::string(mengine::kv_cache_storage_name(mem.kv_cache));
            j["speculation"] =
                std::string(mengine::speculative_backend_name(opt.engine.speculative.backend));
            j["target_weight_bytes"] = mem.target_weight_bytes;
            j["dflash_weight_bytes"] = mem.dflash_weight_bytes;
            j["state_bytes"]         = mem.state_bytes;
            j["workspace_bytes"]     = mem.workspace_bytes;
            json arr                 = json::array();
            for (const auto& r : rows) {
                arr.push_back({
                    {"label", r.label},
                    {"prompt_tokens", r.prompt_tokens},
                    {"gen_tokens", r.gen_tokens},
                    {"prefill_tok_s", r.mean_pp_tps},
                    {"decode_tok_s", r.mean_tg_tps},
                    {"decode_std_tok_s", r.std_tg_tps},
                    {"spec_tok_per_round", r.mean_tok_per_round},
                    {"spec_rounds", r.total_rounds},
                    {"spec_accepted", r.total_acc},
                    {"spec_drafted", r.total_draft},
                });
            }
            j["results"] = std::move(arr);
            report       = j.dump(2) + "\n";
        } else {
            std::ostringstream oss;
            constexpr double kGiB = double(1ULL << 30);
            oss << "mengine-bench | " << gpu << " | " << load.model_name
                << " | kv=" << mengine::kv_cache_storage_name(mem.kv_cache)
                << " | spec=" << mengine::speculative_backend_name(opt.engine.speculative.backend)
                << " | w4a4_mlp=" << (opt.engine.use_w4a4_mlp ? "on" : "off") << '\n';
            oss << "VRAM: target=" << std::fixed << std::setprecision(2)
                << (double(mem.target_weight_bytes) / kGiB)
                << " GiB, dflash=" << (double(mem.dflash_weight_bytes) / kGiB)
                << " GiB, state+ws=" << (double(mem.state_bytes + mem.workspace_bytes) / kGiB)
                << " GiB | load=" << load.load_seconds << "s\n\n";
            oss << std::left << std::setw(18) << "test" << std::right << std::setw(10) << "prompt"
                << std::setw(8) << "gen" << std::setw(14) << "pp (tok/s)" << std::setw(14)
                << "tg (tok/s)" << std::setw(14) << "spec (t/rnd)" << '\n';
            oss << std::string(78, '-') << '\n';
            for (const auto& r : rows) {
                oss << std::left << std::setw(18) << r.label << std::right << std::setw(10)
                    << r.prompt_tokens << std::setw(8) << r.gen_tokens << std::setw(14)
                    << std::fixed << std::setprecision(1) << r.mean_pp_tps << std::setw(14)
                    << r.mean_tg_tps << std::setw(14) << std::setprecision(2)
                    << r.mean_tok_per_round << '\n';
            }
            report = oss.str();
        }
        std::cout << report;
        if (!opt.output_file.empty()) {
            std::ofstream out(opt.output_file);
            if (!out || !(out << report)) {
                throw std::runtime_error("cannot write " + opt.output_file.string());
            }
        }
        return 0;
    } catch (const mengine::StartupError& e) {
        std::cerr << "mengine-bench: startup failed: " << e.what() << '\n';
        return e.exit_code();
    } catch (const std::exception& e) {
        std::cerr << "mengine-bench: " << e.what() << '\n';
        return 1;
    }
}
