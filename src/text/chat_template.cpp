#include "text/chat_template.h"

#include <nlohmann/json.hpp>

#include <ctime>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace mengine::text {
namespace {

std::string read_file_text(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open chat template: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string role_name(ChatRole r) {
    switch (r) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    return "user";
}

// Muse Glimmer 1.5 chat_template.jinja accepts: "low" (8), "medium" (32), "high" (256), "xhigh" (512).
std::string map_reasoning_effort(const PromptOptions& opts) {
    if (opts.reasoning_effort.has_value()) {
        switch (*opts.reasoning_effort) {
        case ReasoningEffort::None:
        case ReasoningEffort::Minimal:
        case ReasoningEffort::Low:
            return "low";
        case ReasoningEffort::Medium:
            return "medium";
        case ReasoningEffort::High:
            return "high";
        case ReasoningEffort::XHigh:
        case ReasoningEffort::Max:
            return "xhigh";
        }
    }
    if (opts.enable_thinking.has_value() && !*opts.enable_thinking) {
        return "low";
    }
    return "xhigh";
}

nlohmann::ordered_json parse_tool_arguments_dict(const std::string& args_json) {
    if (args_json.empty()) return nlohmann::ordered_json::object();
    try {
        auto parsed = nlohmann::ordered_json::parse(args_json);
        if (parsed.is_object()) return parsed;
    } catch (...) {
    }
    return nlohmann::ordered_json::object();
}

} // namespace

ChatTemplate ChatTemplate::load(const std::filesystem::path& model_dir,
                                const std::filesystem::path& override_path) {
    const auto path = override_path.empty() ? (model_dir / "chat_template.jinja") : override_path;
    std::string src = read_file_text(path);
    return ChatTemplate(JinjaTemplate(std::move(src), path.string()));
}

TemplateOutput ChatTemplate::render(const PromptInput& input,
                                    const std::function<void()>& checkpoint) const {
    nlohmann::ordered_json ctx = nlohmann::ordered_json::object();

    nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
    for (const auto& m : input.messages) {
        nlohmann::ordered_json jm = nlohmann::ordered_json::object();
        jm["role"]                = role_name(m.role);

        if (!m.parts.empty()) {
            nlohmann::ordered_json parts = nlohmann::ordered_json::array();
            for (const auto& p : m.parts) {
                if (p.kind == MessagePart::Kind::Text) {
                    parts.push_back({{"type", "text"}, {"text", p.text}});
                } else if (p.kind == MessagePart::Kind::ImageUrl) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "Image inputs are not enabled in mengine text v1 yet");
                }
            }
            jm["content"] = std::move(parts);
        } else {
            jm["content"] = m.content;
        }

        if (!m.reasoning_content.empty()) {
            jm["reasoning_content"] = m.reasoning_content;
        }
        if (!m.tool_call_id.empty()) {
            jm["tool_call_id"] = m.tool_call_id;
        }
        if (!m.name.empty()) {
            jm["name"] = m.name;
        }
        if (!m.tool_calls.empty()) {
            nlohmann::ordered_json tcs = nlohmann::ordered_json::array();
            for (const auto& tc : m.tool_calls) {
                nlohmann::ordered_json fn = nlohmann::ordered_json::object();
                fn["name"]                = tc.name;
                fn["arguments"]           = parse_tool_arguments_dict(tc.arguments_json);
                nlohmann::ordered_json jtc = nlohmann::ordered_json::object();
                if (!tc.id.empty()) jtc["id"] = tc.id;
                jtc["type"]     = "function";
                jtc["function"] = std::move(fn);
                tcs.push_back(std::move(jtc));
            }
            jm["tool_calls"] = std::move(tcs);
        }
        msgs.push_back(std::move(jm));
    }

    ctx["messages"]              = std::move(msgs);
    ctx["bos_token"]             = "<|begin_of_text|>";
    ctx["eos_token"]             = "<|end_of_text|>";
    ctx["add_generation_prompt"] = true;
    ctx["reasoning_effort"]      = map_reasoning_effort(input.options);

    if (!input.options.tool_jsons.empty()) {
        nlohmann::ordered_json tools = nlohmann::ordered_json::array();
        for (const auto& tj : input.options.tool_jsons) {
            try {
                tools.push_back(nlohmann::ordered_json::parse(tj));
            } catch (const std::exception& e) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string("invalid tool JSON: ") + e.what());
            }
        }
        ctx["tools"] = std::move(tools);
    }

    if (!input.options.chat_template_kwargs_json.empty()) {
        try {
            const auto extra = nlohmann::ordered_json::parse(input.options.chat_template_kwargs_json);
            if (!extra.is_object()) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "chat_template_kwargs must be a JSON object");
            }
            for (const auto& item : extra.items()) {
                ctx[item.key()] = item.value();
            }
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("invalid chat_template_kwargs: ") + e.what());
        }
    }

    static const std::vector<std::string> kControlVars = {"bos_token", "eos_token"};
    TemplateRenderOptions ropts{};
    ropts.timestamp         = std::time(nullptr);
    ropts.checkpoint        = checkpoint;
    ropts.control_variables = kControlVars;
    return template_.render(ctx, ropts);
}

} // namespace mengine::text
