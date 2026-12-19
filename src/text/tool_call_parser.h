#pragma once

// ATEM (<atem:function_calls> / <atem:invoke> / <atem:parameter>) tool-call parser for
// Meta Muse Glimmer 1.5, with optional JSONSchema type coercion.

#include "mengine/types.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mengine::text {

struct ToolParameterSchema {
    std::string type; // "string", "integer", "number", "boolean", "array", "object", ""
};

struct DeclaredToolSchema {
    std::string name;
    std::unordered_map<std::string, ToolParameterSchema> parameters;
};

using ToolSchemaMap = std::unordered_map<std::string, DeclaredToolSchema>;

// Builds a lookup map of declared tool names and their parameter types from OpenAI/namespace tool JSONs.
[[nodiscard]] ToolSchemaMap build_tool_schema_map(const std::vector<std::string>& tool_jsons);

struct ParsedToolCalls {
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics diagnostics;
};

// Parses one ATEM <atem:function_calls>...</atem:function_calls> block.
[[nodiscard]] ParsedToolCalls parse_atem_tool_calls(std::string_view body,
                                                    const ToolSchemaMap& schemas,
                                                    std::uint32_t max_name_len = 128);

} // namespace mengine::text
