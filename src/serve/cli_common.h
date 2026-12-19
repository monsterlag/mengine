#pragma once

// Shared command-line parsing for mengine-cli, mengine-serve, and mengine-bench.

#include "mengine/types.h"

#include <spdlog/common.h>

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace mengine::serve {

enum class LogLevel : std::uint8_t { Trace, Debug, Info, Warning, Error, Critical, Off };

void configure_logging(LogLevel level);
[[nodiscard]] LogLevel parse_log_level(std::string_view value);
[[nodiscard]] int parse_nonnegative_int(const char* text, const char* label);
[[nodiscard]] float parse_float_in(const char* text, const char* label, float lo, float hi);
[[nodiscard]] std::uint64_t parse_u64(const char* text, const char* label);
[[nodiscard]] KvCacheStorage parse_kv_storage(std::string_view value);
[[nodiscard]] SpeculativeBackend parse_spec_backend(std::string_view value);

using RequireValue = std::function<const char*(const char* flag)>;

bool parse_engine_flag(std::string_view arg, const RequireValue& value, EngineOptions& options);
bool parse_sampling_flag(std::string_view arg, const RequireValue& value,
                         SamplingOverrides& overrides);
void validate_engine_options(const EngineOptions& options);

[[nodiscard]] std::string engine_flags_usage();
[[nodiscard]] std::string sampling_flags_usage();

} // namespace mengine::serve
