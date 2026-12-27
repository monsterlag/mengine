#include "serve/cli_common.h"

#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace mengine::serve {

void configure_logging(LogLevel level) {
    switch (level) {
    case LogLevel::Trace:
        spdlog::set_level(spdlog::level::trace);
        break;
    case LogLevel::Debug:
        spdlog::set_level(spdlog::level::debug);
        break;
    case LogLevel::Info:
        spdlog::set_level(spdlog::level::info);
        break;
    case LogLevel::Warning:
        spdlog::set_level(spdlog::level::warn);
        break;
    case LogLevel::Error:
        spdlog::set_level(spdlog::level::err);
        break;
    case LogLevel::Critical:
        spdlog::set_level(spdlog::level::critical);
        break;
    case LogLevel::Off:
        spdlog::set_level(spdlog::level::off);
        break;
    }
}

LogLevel parse_log_level(std::string_view value) {
    if (value == "trace") return LogLevel::Trace;
    if (value == "debug") return LogLevel::Debug;
    if (value == "info") return LogLevel::Info;
    if (value == "warn" || value == "warning") return LogLevel::Warning;
    if (value == "error") return LogLevel::Error;
    if (value == "critical") return LogLevel::Critical;
    if (value == "off") return LogLevel::Off;
    throw std::invalid_argument("invalid --log-level: " + std::string(value));
}

int parse_nonnegative_int(const char* text, const char* label) {
    char* end   = nullptr;
    long long v = std::strtoll(text, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(v);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end = nullptr;
    float v   = std::strtof(text, &end);
    if (!end || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return v;
}

std::uint64_t parse_u64(const char* text, const char* label) {
    char* end            = nullptr;
    unsigned long long v = std::strtoull(text, &end, 10);
    if (!end || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(v);
}

KvCacheStorage parse_kv_storage(std::string_view value) {
    if (value == "nvfp4" || value == "fp4") return KvCacheStorage::NVFP4;
    if (value == "bf16") return KvCacheStorage::BF16;
    throw std::invalid_argument("invalid --kv (expected nvfp4|bf16): " + std::string(value));
}

SpeculativeBackend parse_spec_backend(std::string_view value) {
    if (value == "auto") return SpeculativeBackend::Auto;
    if (value == "dflash" || value == "dflash2") return SpeculativeBackend::DFlash;
    if (value == "lookup") return SpeculativeBackend::Lookup;
    if (value == "none" || value == "off") return SpeculativeBackend::None;
    throw std::invalid_argument("invalid --spec (expected auto|dflash|lookup|none): " +
                                std::string(value));
}

bool parse_engine_flag(std::string_view arg, const RequireValue& value, EngineOptions& options) {
    if (arg == "--model-dir" || arg == "--pack") {
        options.model_dir = value("--model-dir");
        return true;
    }
    if (arg == "--dflash-dir") {
        options.dflash_dir = value("--dflash-dir");
        return true;
    }
    if (arg == "--chat-template") {
        options.chat_template_path = value("--chat-template");
        return true;
    }
    if (arg == "--device") {
        options.device = parse_nonnegative_int(value("--device"), "--device");
        return true;
    }
    if (arg == "--ctx") {
        const char* v = value("--ctx");
        if (std::string_view(v) == "auto") {
            options.max_context = 0;
        } else {
            options.max_context = static_cast<std::uint32_t>(parse_nonnegative_int(v, "--ctx"));
        }
        return true;
    }
    if (arg == "--prefill-chunk") {
        options.prefill_chunk =
            static_cast<std::uint32_t>(parse_nonnegative_int(value("--prefill-chunk"), "--prefill-chunk"));
        return true;
    }
    if (arg == "--kv") {
        options.kv_cache = parse_kv_storage(value("--kv"));
        return true;
    }
    if (arg == "--spec") {
        options.speculative.backend = parse_spec_backend(value("--spec"));
        return true;
    }
    if (arg == "--max-dflash-drafts") {
        options.speculative.max_dflash_drafts = static_cast<std::uint32_t>(
            parse_nonnegative_int(value("--max-dflash-drafts"), "--max-dflash-drafts"));
        return true;
    }
    if (arg == "--max-lookup-drafts") {
        options.speculative.max_lookup_drafts = static_cast<std::uint32_t>(
            parse_nonnegative_int(value("--max-lookup-drafts"), "--max-lookup-drafts"));
        return true;
    }
    if (arg == "--spec-relaxed-tau") {
        options.speculative.relaxed_tau =
            parse_float_in(value("--spec-relaxed-tau"), "--spec-relaxed-tau", 0.0f, 1.0f);
        return true;
    }
    if (arg == "--no-cuda-graph") {
        options.use_cuda_graph = false;
        return true;
    }
    if (arg == "--no-w4a4-mlp") {
        options.use_w4a4_mlp = false;
        return true;
    }
    if (arg == "--no-vision") {
        options.enable_vision = false;
        return true;
    }
    if (arg == "--read-threads") {
        options.read_threads = parse_nonnegative_int(value("--read-threads"), "--read-threads");
        return true;
    }
    if (arg == "--snapshots") {
        options.snapshots =
            static_cast<std::uint32_t>(parse_nonnegative_int(value("--snapshots"), "--snapshots"));
        return true;
    }
    if (arg == "--ram-cache-gib") {
        const float gib =
            parse_float_in(value("--ram-cache-gib"), "--ram-cache-gib", 0.0f, 1024.0f);
        options.ram_cache_max_bytes = static_cast<std::uint64_t>(gib * double(1ULL << 30));
        return true;
    }
    if (arg == "--max-branches") {
        options.max_branches = static_cast<std::uint32_t>(
            parse_nonnegative_int(value("--max-branches"), "--max-branches"));
        return true;
    }
    if (arg == "--kv-cache-dir") {
        options.kv_cache_dir = value("--kv-cache-dir");
        return true;
    }
    if (arg == "--kv-cache-max-gib") {
        const float gib =
            parse_float_in(value("--kv-cache-max-gib"), "--kv-cache-max-gib", 0.1f, 4096.0f);
        options.kv_cache_max_bytes = static_cast<std::uint64_t>(gib * double(1ULL << 30));
        return true;
    }
    if (arg == "--max-pending") {
        options.max_pending_requests =
            static_cast<std::uint32_t>(parse_nonnegative_int(value("--max-pending"), "--max-pending"));
        return true;
    }
    if (arg == "--pending-timeout-ms") {
        options.pending_timeout_ms = static_cast<std::uint32_t>(
            parse_nonnegative_int(value("--pending-timeout-ms"), "--pending-timeout-ms"));
        return true;
    }
    return false;
}

bool parse_sampling_flag(std::string_view arg, const RequireValue& value,
                         SamplingOverrides& overrides) {
    if (arg == "--temperature") {
        overrides.temperature = parse_float_in(value("--temperature"), "--temperature", 0.0f, 2.0f);
        return true;
    }
    if (arg == "--top-p") {
        overrides.top_p = parse_float_in(value("--top-p"), "--top-p", 0.0f, 1.0f);
        return true;
    }
    if (arg == "--top-k") {
        const int k = parse_nonnegative_int(value("--top-k"), "--top-k");
        if (k > 64) throw std::invalid_argument("--top-k must be in [0, 64]");
        overrides.top_k = k;
        return true;
    }
    if (arg == "--min-p") {
        overrides.min_p = parse_float_in(value("--min-p"), "--min-p", 0.0f, 1.0f);
        return true;
    }
    if (arg == "--presence-penalty") {
        overrides.presence_penalty =
            parse_float_in(value("--presence-penalty"), "--presence-penalty", -2.0f, 2.0f);
        return true;
    }
    if (arg == "--frequency-penalty") {
        overrides.frequency_penalty =
            parse_float_in(value("--frequency-penalty"), "--frequency-penalty", -2.0f, 2.0f);
        return true;
    }
    if (arg == "--seed") {
        overrides.seed = parse_u64(value("--seed"), "--seed");
        return true;
    }
    return false;
}

void validate_engine_options(const EngineOptions& options) {
    if (options.model_dir.empty()) {
        throw std::invalid_argument("--model-dir is required");
    }
    if (options.prefill_chunk == 0 || (options.prefill_chunk % 64) != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 64");
    }
}

std::string engine_flags_usage() {
    return "  --model-dir PATH        Muse Glimmer 1.5 NVFP4 checkpoint directory (alias --pack)\n"
           "  --dflash-dir PATH       Optional DFlash-2 assistant directory (auto-detected if sibling)\n"
           "  --ctx N|auto            Max context length (default 131072; 'auto' sizes to free VRAM)\n"
           "  --prefill-chunk N       Prefill chunk size (default 4096, multiple of 64)\n"
           "  --kv nvfp4|bf16         Global NoPE KV cache format (default nvfp4)\n"
           "  --spec auto|dflash|lookup|none  Speculative decoding backend (default auto)\n"
           "  --max-dflash-drafts N   Cap DFlash-2 drafts per round (1..15, 0=15)\n"
           "  --no-cuda-graph         Disable CUDA graph capture for decode/verify\n"
           "  --no-w4a4-mlp           Use W4A16 instead of W4A4 FP4 MMA for Blackwell MLP prefill\n"
           "  --no-vision             Disable native vision encoder (saves ~1.6 GiB VRAM)\n"
           "  --kv-cache-dir PATH     Optional persistent disk KV prefix cache directory\n"
           "  --kv-cache-max-gib F    Max disk KV cache size in GiB (default 8)\n"
           "  --ram-cache-gib F       Max RAM parked-branch cache in GiB (default auto up to 8)\n"
           "  --max-branches N        Max parked RAM conversation branches (default 4)\n"
           "  --snapshots N           Pinned linear prefix snapshot slots (default 6)\n"
           "  --device N              CUDA device index (default 0)\n"
           "  --read-threads N        Parallel safetensors reader threads (default 8)\n"
           "  --max-pending N         Max queued requests before HTTP 429 (default 8)\n"
           "  --pending-timeout-ms N  Max request queue wait in ms (default 30000)\n"
           "  --chat-template FILE    Override chat_template.jinja path\n";
}

std::string sampling_flags_usage() {
    return "  --temperature F         Sampling temperature [0..2] (0 = greedy, default 1.0)\n"
           "  --top-p F               Nucleus sampling threshold [0..1] (default 0.95)\n"
           "  --top-k N               Top-K cap [0..64] (default 64)\n"
           "  --min-p F               Min-P filter [0..1] (default 0)\n"
           "  --presence-penalty F    Presence penalty [-2..2]\n"
           "  --frequency-penalty F   Frequency penalty [-2..2]\n"
           "  --seed N                RNG seed\n";
}

} // namespace mengine::serve
