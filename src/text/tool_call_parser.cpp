#include "text/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>

namespace mengine::text {
namespace {

std::string unescape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.substr(i, 5) == "&amp;") {
                out.push_back('&');
                i += 5;
                continue;
            }
            if (s.substr(i, 6) == "&quot;") {
                out.push_back('"');
                i += 6;
                continue;
            }
            if (s.substr(i, 5) == "&#39;" || s.substr(i, 6) == "&apos;") {
                out.push_back('\'');
                i += (s[i + 1] == '#') ? 5 : 6;
                continue;
            }
            if (s.substr(i, 4) == "&lt;") {
                out.push_back('<');
                i += 4;
                continue;
            }
            if (s.substr(i, 4) == "&gt;") {
                out.push_back('>');
                i += 4;
                continue;
            }
        }
        out.push_back(s[i++]);
    }
    return out;
}

std::string_view trim_ws(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

nlohmann::ordered_json parse_param_value(std::string_view raw, std::string_view expected_type,
                                         std::uint32_t& mismatch_count) {
    // Per Muse Glimmer prompt: "String and scalar parameters should be specified as is, while lists
    // and objects should use JSON format. Note that spaces for string values are not stripped."
    if (expected_type == "string") {
        return std::string(raw);
    }

    const std::string_view trimmed = trim_ws(raw);
    if (expected_type == "boolean") {
        if (trimmed == "true") return true;
        if (trimmed == "false") return false;
        ++mismatch_count;
        return std::string(raw);
    }
    if (expected_type == "integer" || expected_type == "number") {
        try {
            auto parsed = nlohmann::ordered_json::parse(trimmed);
            if (expected_type == "integer" && parsed.is_number_integer()) return parsed;
            if (expected_type == "number" && parsed.is_number()) return parsed;
        } catch (...) {
        }
        ++mismatch_count;
        return std::string(raw);
    }
    if (expected_type == "array" || expected_type == "object") {
        try {
            auto parsed = nlohmann::ordered_json::parse(trimmed);
            if ((expected_type == "array" && parsed.is_array()) ||
                (expected_type == "object" && parsed.is_object())) {
                return parsed;
            }
        } catch (...) {
        }
        ++mismatch_count;
        return std::string(raw);
    }

    // No schema type specified: parse exact JSON objects/arrays/bool/null/numbers; preserve strings as-is.
    if (trimmed == "true") return true;
    if (trimmed == "false") return false;
    if (trimmed == "null") return nullptr;
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        try {
            return nlohmann::ordered_json::parse(trimmed);
        } catch (...) {
        }
    }
    if (!trimmed.empty() && (std::isdigit(static_cast<unsigned char>(trimmed.front())) ||
                             trimmed.front() == '-')) {
        try {
            auto parsed = nlohmann::ordered_json::parse(trimmed);
            if (parsed.is_number()) return parsed;
        } catch (...) {
        }
    }
    return std::string(raw);
}

void add_fn_schema(const nlohmann::json& fn, const std::string& prefix, ToolSchemaMap& out) {
    if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) return;
    DeclaredToolSchema ds;
    ds.name = prefix.empty() ? fn["name"].get<std::string>()
                             : (prefix + "." + fn["name"].get<std::string>());
    if (fn.contains("parameters") && fn["parameters"].is_object() &&
        fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
        for (const auto& [k, v] : fn["parameters"]["properties"].items()) {
            ToolParameterSchema ps;
            if (v.is_object() && v.contains("type") && v["type"].is_string()) {
                ps.type = v["type"].get<std::string>();
            }
            ds.parameters.emplace(k, std::move(ps));
        }
    }
    out.emplace(ds.name, std::move(ds));
}

std::pair<std::string, const DeclaredToolSchema*> resolve_declared_tool_name(
    std::string raw_name, const ToolSchemaMap& schemas) {
    if (schemas.empty()) {
        return {std::move(raw_name), nullptr};
    }
    if (auto it = schemas.find(raw_name); it != schemas.end()) {
        return {std::move(raw_name), &it->second};
    }

    // Muse Glimmer's chat template includes `example_tool_name_1.example_function_name_1`
    // in few-shot examples even for flat (un-namespaced) tools, so the model occasionally
    // emits doubled self-names (`bash.bash`) or synthetic wrapper prefixes (`functions.bash`).
    // Normalize strictly against declared tool schemas so valid calls dispatch and keep typed
    // parameter coercion without misrouting genuinely unknown namespaced names.
    if (raw_name.size() >= 3 && (raw_name.size() % 2) == 1) {
        const std::size_t mid = raw_name.size() / 2;
        if (raw_name[mid] == '.' &&
            std::string_view(raw_name.data(), mid) ==
                std::string_view(raw_name.data() + mid + 1, mid)) {
            std::string candidate(raw_name.data(), mid);
            if (auto it = schemas.find(candidate); it != schemas.end()) {
                return {std::move(candidate), &it->second};
            }
        }
    }

    const std::size_t dot = raw_name.find('.');
    if (dot != std::string::npos && dot > 0 && dot + 1 < raw_name.size()) {
        const std::string_view prefix(raw_name.data(), dot);
        const std::string_view suffix(raw_name.data() + dot + 1, raw_name.size() - dot - 1);
        if (prefix == "functions" || prefix == "function" || prefix == "tools" ||
            prefix == "tool" || prefix == "default_api") {
            std::string candidate(suffix);
            if (auto it = schemas.find(candidate); it != schemas.end()) {
                return {std::move(candidate), &it->second};
            }
        }
    }

    return {std::move(raw_name), nullptr};
}

} // namespace

ToolSchemaMap build_tool_schema_map(const std::vector<std::string>& tool_jsons) {
    ToolSchemaMap out;
    for (const auto& raw : tool_jsons) {
        try {
            const auto j = nlohmann::json::parse(raw);
            if (!j.is_object()) continue;
            if (j.value("type", std::string{}) == "namespace" && j.contains("name") &&
                j["name"].is_string() && j.contains("tools") && j["tools"].is_array()) {
                const std::string ns = j["name"].get<std::string>();
                for (const auto& m : j["tools"]) {
                    const auto& fn = (m.is_object() && m.contains("function")) ? m["function"] : m;
                    add_fn_schema(fn, ns, out);
                }
            } else {
                const auto& fn = j.contains("function") ? j["function"] : j;
                add_fn_schema(fn, {}, out);
            }
        } catch (...) {
        }
    }
    return out;
}

ParsedToolCalls parse_atem_tool_calls(std::string_view body, const ToolSchemaMap& schemas,
                                      std::uint32_t max_name_len) {
    ParsedToolCalls res;
    constexpr std::string_view kOpenCalls  = "<atem:function_calls>";
    constexpr std::string_view kCloseCalls = "</atem:function_calls>";
    constexpr std::string_view kOpenInvoke = "<atem:invoke";
    constexpr std::string_view kCloseInvoke = "</atem:invoke>";
    constexpr std::string_view kOpenParam  = "<atem:parameter";
    constexpr std::string_view kCloseParam = "</atem:parameter>";

    const std::size_t open_pos = body.find(kOpenCalls);
    if (open_pos == std::string_view::npos) {
        return res;
    }
    res.diagnostics.marker_seen = true;
    const std::size_t close_pos = body.find(kCloseCalls, open_pos + kOpenCalls.size());
    if (close_pos == std::string_view::npos) {
        res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
        return res;
    }

    const std::string_view inner =
        body.substr(open_pos + kOpenCalls.size(), close_pos - (open_pos + kOpenCalls.size()));

    std::size_t pos = 0;
    while (pos < inner.size()) {
        const std::size_t inv_start = inner.find(kOpenInvoke, pos);
        if (inv_start == std::string_view::npos) break;
        const std::size_t inv_tag_end = inner.find('>', inv_start + kOpenInvoke.size());
        if (inv_tag_end == std::string_view::npos) {
            res.calls.clear();
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            return res;
        }
        const std::string_view inv_attrs =
            inner.substr(inv_start + kOpenInvoke.size(), inv_tag_end - (inv_start + kOpenInvoke.size()));
        const std::size_t name_k = inv_attrs.find("name=\"");
        if (name_k == std::string_view::npos) {
            res.calls.clear();
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            return res;
        }
        const std::size_t name_v0 = name_k + 6;
        const std::size_t name_v1 = inv_attrs.find('"', name_v0);
        if (name_v1 == std::string_view::npos) {
            res.calls.clear();
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            return res;
        }
        std::string fn_name = unescape_xml_attr(inv_attrs.substr(name_v0, name_v1 - name_v0));
        if (fn_name.empty()) {
            res.calls.clear();
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::InvalidToolName;
            return res;
        }
        auto [resolved_name, dschema] = resolve_declared_tool_name(std::move(fn_name), schemas);
        if (resolved_name.size() > max_name_len) {
            res.calls.clear();
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::InvalidToolName;
            return res;
        }

        const std::size_t inv_close = inner.find(kCloseInvoke, inv_tag_end + 1);
        if (inv_close == std::string_view::npos) {
            res.calls.clear();
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            return res;
        }

        const std::string_view inv_body =
            inner.substr(inv_tag_end + 1, inv_close - (inv_tag_end + 1));
        nlohmann::ordered_json args = nlohmann::ordered_json::object();

        std::size_t ppos = 0;
        while (ppos < inv_body.size()) {
            const std::size_t pstart = inv_body.find(kOpenParam, ppos);
            if (pstart == std::string_view::npos) break;
            const std::size_t ptag_end = inv_body.find('>', pstart + kOpenParam.size());
            if (ptag_end == std::string_view::npos) {
                res.calls.clear();
                res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
                return res;
            }
            const std::string_view pattrs = inv_body.substr(
                pstart + kOpenParam.size(), ptag_end - (pstart + kOpenParam.size()));
            const std::size_t pk = pattrs.find("name=\"");
            if (pk == std::string_view::npos) {
                res.calls.clear();
                res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
                return res;
            }
            const std::size_t pv0 = pk + 6;
            const std::size_t pv1 = pattrs.find('"', pv0);
            if (pv1 == std::string_view::npos) {
                res.calls.clear();
                res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
                return res;
            }
            const std::string pname = unescape_xml_attr(pattrs.substr(pv0, pv1 - pv0));
            const std::size_t pclose = inv_body.find(kCloseParam, ptag_end + 1);
            if (pclose == std::string_view::npos) {
                res.calls.clear();
                res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
                return res;
            }
            const std::string_view pval =
                inv_body.substr(ptag_end + 1, pclose - (ptag_end + 1));

            std::string_view expected_type;
            if (dschema) {
                auto pit = dschema->parameters.find(pname);
                if (pit != dschema->parameters.end()) expected_type = pit->second.type;
            }
            args[pname] =
                parse_param_value(pval, expected_type, res.diagnostics.schema_mismatch_arguments);
            ppos = pclose + kCloseParam.size();
        }

        res.calls.push_back(GeneratedToolCall{std::move(resolved_name), args.dump()});
        ++res.diagnostics.structured_call_count;
        pos = inv_close + kCloseInvoke.size();
    }

    if (res.calls.empty()) {
        res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    }
    return res;
}

} // namespace mengine::text
