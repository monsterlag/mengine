#pragma once

#include "serve/cli_common.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace mengine::serve {

inline constexpr int kDefaultMaxTokens               = 8192;
inline constexpr std::size_t kDefaultMaxRequestBytes = 64ULL << 20;
inline constexpr std::string_view kDefaultModelId    = "muse-glimmer-1.5-30b";
inline constexpr int kDefaultServePort               = 8004;

struct ServeOptions {
    bool help_requested = false;
    EngineOptions engine;
    std::string host                    = "127.0.0.1";
    int port                            = kDefaultServePort;
    std::string api_key;
    std::string model_id                = std::string(kDefaultModelId);
    std::uint32_t log_stats_interval_ms = 5000;
    std::size_t max_request_bytes       = kDefaultMaxRequestBytes;
    std::optional<ReasoningEffort> default_reasoning_effort;
    std::optional<std::uint32_t> default_thinking_budget;
    int default_max_tokens              = kDefaultMaxTokens;
    bool enable_cors                    = false;
    SamplingOverrides sampling_overrides;
    bool greedy                         = false;
    LogLevel log_level                  = LogLevel::Info;
};

ServeOptions parse_serve_options(int argc, char** argv);
std::string serve_usage_text(const char* argv0);

} // namespace mengine::serve
