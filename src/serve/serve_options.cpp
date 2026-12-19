#include "serve/serve_options.h"

#include <sstream>
#include <stdexcept>

namespace mengine::serve {

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions opts{};
    int i       = 1;
    auto reqval = [&](const char* flag) -> const char* {
        if (i + 1 >= argc) throw std::invalid_argument(std::string(flag) + " needs a value");
        return argv[++i];
    };

    for (; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.help_requested = true;
            return opts;
        }
        if (parse_engine_flag(arg, reqval, opts.engine)) continue;
        if (parse_sampling_flag(arg, reqval, opts.sampling_overrides)) continue;

        if (arg == "--host") {
            opts.host = reqval("--host");
        } else if (arg == "--port") {
            opts.port = parse_nonnegative_int(reqval("--port"), "--port");
            if (opts.port <= 0 || opts.port > 65535) throw std::invalid_argument("invalid --port");
        } else if (arg == "--api-key") {
            opts.api_key = reqval("--api-key");
        } else if (arg == "--model-id" || arg == "--served-model-name") {
            opts.model_id = reqval("--model-id");
        } else if (arg == "--max-tokens") {
            opts.default_max_tokens = parse_nonnegative_int(reqval("--max-tokens"), "--max-tokens");
        } else if (arg == "--reasoning-effort") {
            const auto eff = parse_reasoning_effort(reqval("--reasoning-effort"));
            if (!eff) throw std::invalid_argument("invalid --reasoning-effort");
            opts.default_reasoning_effort = *eff;
        } else if (arg == "--thinking-budget") {
            opts.default_thinking_budget = static_cast<std::uint32_t>(
                parse_nonnegative_int(reqval("--thinking-budget"), "--thinking-budget"));
        } else if (arg == "--cors") {
            opts.enable_cors = true;
        } else if (arg == "--greedy") {
            opts.greedy = true;
        } else if (arg == "--stats-interval-ms") {
            opts.log_stats_interval_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(reqval("--stats-interval-ms"), "--stats-interval-ms"));
        } else if (arg == "--log-level") {
            opts.log_level = parse_log_level(reqval("--log-level"));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    if (opts.greedy) {
        opts.sampling_overrides.temperature = 0.0f;
    }
    validate_engine_options(opts.engine);
    return opts;
}

std::string serve_usage_text(const char* argv0) {
    std::ostringstream ss;
    ss << "Usage: " << (argv0 ? argv0 : "mengine-serve") << " --model-dir PATH [options]\n\n"
       << "Server options:\n"
       << "  --host ADDR             Bind address (default 127.0.0.1)\n"
       << "  --port N                Bind port (default " << kDefaultServePort << ")\n"
       << "  --model-id NAME         Public model ID (default " << kDefaultModelId << ")\n"
       << "  --api-key KEY           Optional Bearer / x-api-key auth token\n"
       << "  --max-tokens N          Default max output tokens (default " << kDefaultMaxTokens << ")\n"
       << "  --reasoning-effort LVL  Default effort: low|medium|high|xhigh (default xhigh)\n"
       << "  --thinking-budget N     Default cap on reasoning tokens\n"
       << "  --greedy                Force temperature 0 (deterministic argmax)\n"
       << "  --cors                  Enable permissive CORS headers\n"
       << "  --stats-interval-ms N   Periodic stats log interval in ms (0=off, default 5000)\n"
       << "  --log-level LVL         trace|debug|info|warn|error|off (default info)\n\n"
       << "Engine options:\n"
       << engine_flags_usage() << "\n"
       << "Sampling options:\n"
       << sampling_flags_usage();
    return ss.str();
}

} // namespace mengine::serve
