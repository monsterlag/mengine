#include "serve/http_server.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mengine::serve {
namespace {

using json = nlohmann::json;

std::int64_t unix_now() { return static_cast<std::int64_t>(std::time(nullptr)); }

std::string make_id(std::string_view prefix, std::uint64_t seq) {
    std::ostringstream ss;
    ss << prefix << std::hex << unix_now() << "_" << seq;
    return ss.str();
}

int http_status_for_error(RequestErrorKind kind) {
    switch (kind) {
    case RequestErrorKind::InvalidRequest:
    case RequestErrorKind::ContextLengthExceeded:
    case RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        return 400;
    case RequestErrorKind::Overloaded:
        return 429;
    case RequestErrorKind::QueueTimeout:
        return 503;
    case RequestErrorKind::Cancelled:
        return 499;
    case RequestErrorKind::Unavailable:
        return 503;
    }
    return 500;
}

void write_openai_error(httplib::Response& res, int status, std::string_view type,
                        std::string_view message) {
    res.status = status;
    json body  = {{"error", {{"message", message}, {"type", type}, {"param", nullptr}, {"code", nullptr}}}};
    res.set_content(body.dump(), "application/json");
}

void write_anthropic_error(httplib::Response& res, int status, std::string_view type,
                           std::string_view message) {
    res.status = status;
    json body  = {{"type", "error"}, {"error", {{"type", type}, {"message", message}}}};
    res.set_content(body.dump(), "application/json");
}

std::string openai_finish_reason(FinishReason fr, bool has_tool_calls) {
    if (has_tool_calls && (fr == FinishReason::StopToken || fr == FinishReason::None)) {
        return "tool_calls";
    }
    switch (fr) {
    case FinishReason::OutputLimit:
    case FinishReason::ContextCapacity:
        return "length";
    case FinishReason::StopToken:
    case FinishReason::StopString:
    case FinishReason::Cancelled:
    case FinishReason::None:
        return "stop";
    }
    return "stop";
}

std::string anthropic_stop_reason(FinishReason fr, bool has_tool_calls) {
    if (has_tool_calls && (fr == FinishReason::StopToken || fr == FinishReason::None)) {
        return "tool_use";
    }
    switch (fr) {
    case FinishReason::OutputLimit:
    case FinishReason::ContextCapacity:
        return "max_tokens";
    case FinishReason::StopString:
        return "stop_sequence";
    case FinishReason::StopToken:
    case FinishReason::Cancelled:
    case FinishReason::None:
        return "end_turn";
    }
    return "end_turn";
}

bool parse_kv_disk_cache_flag(const json& body) {
    if (!body.contains("kv_disk_cache") || body["kv_disk_cache"].is_null()) return true;
    if (!body["kv_disk_cache"].is_boolean()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "kv_disk_cache must be a boolean");
    }
    return body["kv_disk_cache"].get<bool>();
}

bool is_tool_choice_none(const json& body) {
    if (!body.contains("tool_choice")) return false;
    const auto& tc = body["tool_choice"];
    if (tc.is_string()) return tc.get<std::string>() == "none";
    if (tc.is_object()) return tc.value("type", std::string{}) == "none";
    return false;
}

ChatRole parse_role(std::string_view r) {
    if (r == "system") return ChatRole::System;
    if (r == "developer") return ChatRole::Developer;
    if (r == "user") return ChatRole::User;
    if (r == "assistant") return ChatRole::Assistant;
    if (r == "tool") return ChatRole::Tool;
    throw RequestError(RequestErrorKind::InvalidRequest, "unsupported message role: " + std::string(r));
}

std::string extract_openai_image_url(const json& part) {
    if (part.contains("image_url")) {
        const auto& iu = part["image_url"];
        if (iu.is_string()) return iu.get<std::string>();
        if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
            return iu["url"].get<std::string>();
        }
    }
    if (part.contains("url") && part["url"].is_string()) {
        return part["url"].get<std::string>();
    }
    throw RequestError(RequestErrorKind::InvalidRequest,
                       "image_url content part requires a string url");
}

std::string extract_anthropic_image_uri(const json& blk) {
    if (!blk.contains("source") || !blk["source"].is_object()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "Anthropic image block requires a source object");
    }
    const auto& src       = blk["source"];
    const std::string st  = src.value("type", std::string{});
    if (st == "base64") {
        const std::string media = src.value("media_type", std::string("image/png"));
        if (!src.contains("data") || !src["data"].is_string() || src["data"].get<std::string>().empty()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "Anthropic base64 image source requires non-empty string data");
        }
        return "data:" + media + ";base64," + src["data"].get<std::string>();
    }
    if (st == "url" && src.contains("url") && src["url"].is_string()) {
        return src["url"].get<std::string>();
    }
    throw RequestError(RequestErrorKind::InvalidRequest,
                       "Anthropic image source type must be 'base64' (or data URI 'url')");
}

void parse_openai_content(const json& c, ChatMessage& out) {
    if (c.is_null()) return;
    if (c.is_string()) {
        out.content = c.get<std::string>();
        return;
    }
    if (c.is_array()) {
        for (const auto& part : c) {
            if (!part.is_object()) continue;
            const std::string t = part.value("type", std::string{});
            if (t == "text" || t == "input_text" || t == "output_text") {
                out.parts.push_back(MessagePart{MessagePart::Kind::Text, part.value("text", std::string{}), {}});
            } else if (t == "image_url" || t == "input_image" || t == "image") {
                out.parts.push_back(MessagePart{MessagePart::Kind::ImageUrl, {}, extract_openai_image_url(part)});
            }
        }
        return;
    }
    throw RequestError(RequestErrorKind::InvalidRequest, "message content must be string or array");
}

struct ParsedOpenAiReq {
    PromptInput prompt;
    RequestOptions options;
    bool stream        = false;
    bool include_usage = false;
    std::string model;
};

ParsedOpenAiReq parse_openai_chat_request(const json& body, const ServeOptions& srv) {
    if (!body.is_object()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "request body must be a JSON object");
    }
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "messages must be a non-empty array");
    }

    ParsedOpenAiReq req{};
    req.model  = body.value("model", srv.model_id);
    req.stream = body.value("stream", false);
    if (body.contains("stream_options") && body["stream_options"].is_object()) {
        req.include_usage = body["stream_options"].value("include_usage", false);
    }

    for (const auto& jm : body["messages"]) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            throw RequestError(RequestErrorKind::InvalidRequest, "each message requires string role");
        }
        ChatMessage m{};
        m.role = parse_role(jm["role"].get<std::string>());
        if (jm.contains("content")) parse_openai_content(jm["content"], m);
        if (jm.contains("reasoning_content") && jm["reasoning_content"].is_string()) {
            m.reasoning_content = jm["reasoning_content"].get<std::string>();
        } else if (jm.contains("reasoning") && jm["reasoning"].is_string()) {
            m.reasoning_content = jm["reasoning"].get<std::string>();
        }
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) {
            m.tool_call_id = jm["tool_call_id"].get<std::string>();
        }
        if (jm.contains("name") && jm["name"].is_string()) {
            m.name = jm["name"].get<std::string>();
        }
        if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
            for (const auto& jtc : jm["tool_calls"]) {
                if (!jtc.is_object() || !jtc.contains("function") || !jtc["function"].is_object())
                    continue;
                const auto& fn = jtc["function"];
                ToolCall tc{};
                tc.id   = jtc.value("id", std::string{});
                tc.name = fn.value("name", std::string{});
                if (fn.contains("arguments")) {
                    tc.arguments_json = fn["arguments"].is_string()
                                            ? fn["arguments"].get<std::string>()
                                            : fn["arguments"].dump();
                }
                m.tool_calls.push_back(std::move(tc));
            }
        }
        req.prompt.messages.push_back(std::move(m));
    }

    if (!is_tool_choice_none(body) && body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            req.prompt.options.tool_jsons.push_back(t.dump());
        }
    }

    req.prompt.options.reasoning_effort = srv.default_reasoning_effort;
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        auto eff = parse_reasoning_effort(body["reasoning_effort"].get<std::string>());
        if (!eff) throw RequestError(RequestErrorKind::InvalidRequest, "invalid reasoning_effort");
        req.prompt.options.reasoning_effort = *eff;
    }

    json extra_kwargs = json::object();
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        extra_kwargs = body["chat_template_kwargs"];
    }
    if (body.contains("response_format") && body["response_format"].is_object()) {
        extra_kwargs["response_format"] = body["response_format"];
    }
    if (!extra_kwargs.empty()) {
        req.prompt.options.chat_template_kwargs_json = extra_kwargs.dump();
    }

    // Sampling layered: model defaults -> server CLI overrides -> request body fields.
    auto& samp = req.options.execution.sampling;
    samp       = srv.sampling_overrides;
    if (!srv.greedy) {
        if (body.contains("temperature") && body["temperature"].is_number())
            samp.temperature = body["temperature"].get<float>();
        if (body.contains("top_p") && body["top_p"].is_number())
            samp.top_p = body["top_p"].get<float>();
        if (body.contains("top_k") && body["top_k"].is_number_integer())
            samp.top_k = std::clamp(body["top_k"].get<std::int32_t>(), 1, 64);
        if (body.contains("min_p") && body["min_p"].is_number())
            samp.min_p = body["min_p"].get<float>();
    }
    if (body.contains("presence_penalty") && body["presence_penalty"].is_number())
        samp.presence_penalty = body["presence_penalty"].get<float>();
    if (body.contains("frequency_penalty") && body["frequency_penalty"].is_number())
        samp.frequency_penalty = body["frequency_penalty"].get<float>();
    if (body.contains("seed") && body["seed"].is_number_integer())
        samp.seed = static_cast<std::uint64_t>(body["seed"].get<std::int64_t>());

    int max_tok = srv.default_max_tokens;
    if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
        max_tok = body["max_completion_tokens"].get<int>();
    } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
        max_tok = body["max_tokens"].get<int>();
    }
    if (max_tok <= 0) throw RequestError(RequestErrorKind::InvalidRequest, "max_tokens must be > 0");
    req.options.execution.requested_output_tokens = static_cast<std::uint32_t>(max_tok);

    req.options.execution.thinking.budget = srv.default_thinking_budget;
    if (body.contains("thinking_budget") && !body["thinking_budget"].is_null()) {
        if (!body["thinking_budget"].is_number_integer()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "thinking_budget must be a non-negative integer");
        }
        const int b = body["thinking_budget"].get<int>();
        if (b < 0) {
            throw RequestError(RequestErrorKind::InvalidRequest, "thinking_budget must be >= 0");
        }
        req.options.execution.thinking.budget = static_cast<std::uint32_t>(b);
    }

    if (body.contains("stop")) {
        if (body["stop"].is_string()) {
            req.options.stop.strings.push_back(StopString{body["stop"].get<std::string>()});
        } else if (body["stop"].is_array()) {
            for (const auto& s : body["stop"]) {
                if (s.is_string()) req.options.stop.strings.push_back(StopString{s.get<std::string>()});
            }
        }
    }

    req.options.execution.allow_disk_kv_cache = parse_kv_disk_cache_flag(body);
    return req;
}

struct ParsedAnthropicReq {
    PromptInput prompt;
    RequestOptions options;
    bool stream = false;
    std::string model;
};

ParsedAnthropicReq parse_anthropic_request(const json& body, const ServeOptions& srv,
                                           bool require_max_tokens) {
    if (!body.is_object()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "request body must be a JSON object");
    }
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "messages must be a non-empty array");
    }

    ParsedAnthropicReq req{};
    req.model  = body.value("model", srv.model_id);
    req.stream = body.value("stream", false);

    // Optional top-level system prompt (string or array of text blocks).
    if (body.contains("system") && !body["system"].is_null()) {
        std::string sys_text;
        if (body["system"].is_string()) {
            sys_text = body["system"].get<std::string>();
        } else if (body["system"].is_array()) {
            for (const auto& blk : body["system"]) {
                if (blk.is_object() && blk.value("type", std::string{}) == "text") {
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += blk.value("text", std::string{});
                }
            }
        }
        if (!sys_text.empty()) {
            req.prompt.messages.push_back(ChatMessage{ChatRole::System, std::move(sys_text)});
        }
    }

    // Track tool_use id -> tool name so tool_result messages populate ChatMessage::name cleanly.
    std::unordered_map<std::string, std::string> tool_id_to_name;

    for (const auto& jm : body["messages"]) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            throw RequestError(RequestErrorKind::InvalidRequest, "message missing string role");
        }
        const std::string role_str = jm["role"].get<std::string>();
        const auto& content        = jm.at("content");
        if (content.is_string()) {
            req.prompt.messages.push_back(
                ChatMessage{parse_role(role_str), content.get<std::string>()});
            continue;
        }
        if (!content.is_array()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "Anthropic message content must be string or block array");
        }

        if (role_str == "assistant") {
            ChatMessage m{};
            m.role = ChatRole::Assistant;
            for (const auto& blk : content) {
                if (!blk.is_object()) continue;
                const std::string bt = blk.value("type", std::string{});
                if (bt == "thinking") {
                    if (!m.reasoning_content.empty()) m.reasoning_content += "\n";
                    m.reasoning_content += blk.value("thinking", std::string{});
                } else if (bt == "text") {
                    m.content += blk.value("text", std::string{});
                } else if (bt == "tool_use") {
                    ToolCall tc{};
                    tc.id   = blk.value("id", std::string{});
                    tc.name = blk.value("name", std::string{});
                    tc.arguments_json =
                        blk.contains("input") ? blk["input"].dump() : std::string("{}");
                    if (!tc.id.empty() && !tc.name.empty()) tool_id_to_name[tc.id] = tc.name;
                    m.tool_calls.push_back(std::move(tc));
                }
            }
            req.prompt.messages.push_back(std::move(m));
        } else if (role_str == "user") {
            std::vector<MessagePart> user_parts;
            auto flush_user = [&]() {
                if (user_parts.empty()) return;
                ChatMessage um{};
                um.role = ChatRole::User;
                bool has_image = false;
                for (const auto& p : user_parts) {
                    if (p.kind == MessagePart::Kind::ImageUrl) has_image = true;
                }
                if (has_image) {
                    um.parts = std::move(user_parts);
                } else {
                    for (const auto& p : user_parts) um.content += p.text;
                    user_parts.clear();
                }
                req.prompt.messages.push_back(std::move(um));
                user_parts.clear();
            };
            for (const auto& blk : content) {
                if (!blk.is_object()) continue;
                const std::string bt = blk.value("type", std::string{});
                if (bt == "tool_result") {
                    flush_user();
                    ChatMessage tm{};
                    tm.role         = ChatRole::Tool;
                    tm.tool_call_id = blk.value("tool_use_id", std::string{});
                    auto it         = tool_id_to_name.find(tm.tool_call_id);
                    if (it != tool_id_to_name.end()) tm.name = it->second;
                    if (blk.contains("content")) {
                        if (blk["content"].is_string()) {
                            tm.content = blk["content"].get<std::string>();
                        } else if (blk["content"].is_array()) {
                            bool tool_has_img = false;
                            std::vector<MessagePart> tparts;
                            for (const auto& p : blk["content"]) {
                                if (!p.is_object()) continue;
                                const std::string pt = p.value("type", std::string{});
                                if (pt == "text") {
                                    tparts.push_back(
                                        MessagePart{MessagePart::Kind::Text, p.value("text", std::string{}), {}});
                                } else if (pt == "image") {
                                    tool_has_img = true;
                                    tparts.push_back(MessagePart{
                                        MessagePart::Kind::ImageUrl, {}, extract_anthropic_image_uri(p)});
                                }
                            }
                            if (tool_has_img) {
                                tm.parts = std::move(tparts);
                            } else {
                                for (const auto& p : tparts) tm.content += p.text;
                            }
                        }
                    }
                    req.prompt.messages.push_back(std::move(tm));
                } else if (bt == "text") {
                    user_parts.push_back(
                        MessagePart{MessagePart::Kind::Text, blk.value("text", std::string{}), {}});
                } else if (bt == "image") {
                    user_parts.push_back(MessagePart{
                        MessagePart::Kind::ImageUrl, {}, extract_anthropic_image_uri(blk)});
                }
            }
            flush_user();
        }
    }

    // Translate Anthropic tools ({name, description, input_schema}) -> OpenAI tool JSONs.
    if (!is_tool_choice_none(body) && body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (!t.is_object() || !t.contains("name")) continue;
            json fn = {{"name", t["name"]},
                       {"description", t.value("description", std::string{})},
                       {"parameters", t.contains("input_schema") ? t["input_schema"] : json::object()}};
            json wrapped = {{"type", "function"}, {"function", std::move(fn)}};
            req.prompt.options.tool_jsons.push_back(wrapped.dump());
        }
    }

    // Thinking & effort options.
    req.prompt.options.reasoning_effort   = srv.default_reasoning_effort;
    req.options.execution.thinking.budget = srv.default_thinking_budget;
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string tt = body["thinking"].value("type", std::string{});
        if (tt == "disabled") {
            req.prompt.options.enable_thinking  = false;
            req.prompt.options.reasoning_effort = ReasoningEffort::Low;
        } else if (tt == "enabled") {
            req.prompt.options.enable_thinking = true;
            if (body["thinking"].contains("budget_tokens") &&
                !body["thinking"]["budget_tokens"].is_null()) {
                if (!body["thinking"]["budget_tokens"].is_number_integer()) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "thinking.budget_tokens must be a positive integer");
                }
                const int b = body["thinking"]["budget_tokens"].get<int>();
                if (b <= 0) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "thinking.budget_tokens must be > 0");
                }
                req.options.execution.thinking.budget = static_cast<std::uint32_t>(b);
            }
        }
    }
    if (body.contains("output_config") && body["output_config"].is_object() &&
        body["output_config"].contains("effort") && body["output_config"]["effort"].is_string()) {
        if (auto eff = parse_reasoning_effort(body["output_config"]["effort"].get<std::string>())) {
            req.prompt.options.reasoning_effort = *eff;
        }
    }

    auto& samp = req.options.execution.sampling;
    samp       = srv.sampling_overrides;
    if (!srv.greedy) {
        if (body.contains("temperature") && body["temperature"].is_number())
            samp.temperature = body["temperature"].get<float>();
        if (body.contains("top_p") && body["top_p"].is_number())
            samp.top_p = body["top_p"].get<float>();
        if (body.contains("top_k") && body["top_k"].is_number_integer())
            samp.top_k = std::clamp(body["top_k"].get<std::int32_t>(), 1, 64);
    }

    int max_tok = srv.default_max_tokens;
    if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
        max_tok = body["max_tokens"].get<int>();
    } else if (require_max_tokens) {
        throw RequestError(RequestErrorKind::InvalidRequest, "max_tokens is required");
    }
    if (max_tok <= 0) throw RequestError(RequestErrorKind::InvalidRequest, "max_tokens must be > 0");
    req.options.execution.requested_output_tokens = static_cast<std::uint32_t>(max_tok);

    if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
        for (const auto& s : body["stop_sequences"]) {
            if (s.is_string()) req.options.stop.strings.push_back(StopString{s.get<std::string>()});
        }
    }

    req.options.execution.allow_disk_kv_cache = parse_kv_disk_cache_flag(body);
    return req;
}

} // namespace

HttpServer::HttpServer(ServeOptions options) : options_(std::move(options)) {
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::~HttpServer() { stop(); }

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(Engine& engine) {
    engine_ = &engine;
    if (options_.log_stats_interval_ms > 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this]() { run_stats_reporter(); });
    }
}

bool HttpServer::listen() { return server_.listen_after_bind(); }

void HttpServer::stop() {
    server_.stop();
    stop_stats_reporter();
}

void HttpServer::stop_stats_reporter() {
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_all();
    if (stats_thread_.joinable()) stats_thread_.join();
}

void HttpServer::run_stats_reporter() {
    std::uint64_t last_reqs = 0;
    while (true) {
        std::unique_lock<std::mutex> lk(stats_mu_);
        if (stats_cv_.wait_for(lk, std::chrono::milliseconds(options_.log_stats_interval_ms),
                               [this]() { return stats_stopping_; })) {
            return;
        }
        lk.unlock();
        if (!engine_) continue;
        const auto st = engine_->runtime_stats();
        if (st.requests == last_reqs && !st.active_request) continue;
        last_reqs = st.requests;
        const double pp_tps =
            st.prefill_seconds > 0 ? double(st.computed_prefill_tokens) / st.prefill_seconds : 0.0;
        const double tg_tps =
            st.decode_seconds > 0 ? double(st.committed_decode_tokens) / st.decode_seconds : 0.0;
        spdlog::info(
            "stats: reqs={} active={} wait={} prefill={}tok ({:.0f}t/s) reused={}tok "
            "decode={}tok ({:.1f}t/s) dflash={:.2f}tok/rnd",
            st.requests, int(st.active_request), st.waiting_requests, st.computed_prefill_tokens,
            pp_tps, st.reused_prompt_tokens, st.committed_decode_tokens, tg_tps,
            st.accepted_tokens_per_round_dflash);
    }
}

void HttpServer::apply_cors(const httplib::Request& req, httplib::Response& res) const {
    if (!options_.enable_cors) return;
    res.set_header("Access-Control-Allow-Origin", "*");
    const std::string req_hdrs = req.get_header_value("Access-Control-Request-Headers");
    bool safe_hdrs             = !req_hdrs.empty();
    for (unsigned char c : req_hdrs) {
        if (c < 0x20 || c == 0x7f) {
            safe_hdrs = false;
            break;
        }
    }
    if (safe_hdrs) {
        res.set_header("Access-Control-Allow-Headers", req_hdrs);
        res.set_header("Vary", "Access-Control-Request-Headers");
    } else {
        res.set_header("Access-Control-Allow-Headers",
                       "Authorization, Content-Type, x-api-key, anthropic-version");
    }
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

bool HttpServer::check_auth(const httplib::Request& req, httplib::Response& res,
                            bool anthropic) const {
    if (options_.api_key.empty()) return true;
    if (const auto auth = req.get_header_value("Authorization"); !auth.empty()) {
        if (auth == "Bearer " + options_.api_key) return true;
    }
    if (const auto xkey = req.get_header_value("x-api-key"); xkey == options_.api_key) {
        return true;
    }
    if (anthropic) {
        write_anthropic_error(res, 401, "authentication_error", "invalid API key");
    } else {
        write_openai_error(res, 401, "authentication_error", "invalid API key");
    }
    return false;
}

void HttpServer::register_routes() {
    server_.Options(R"(/.*)", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        res.status = 204;
    });
    server_.Get("/health", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        handle_health(req, res);
    });
    server_.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        handle_metrics(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        handle_openai_chat(req, res);
    });
    server_.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        apply_cors(req, res);
        handle_anthropic_messages(req, res);
    });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     apply_cors(req, res);
                     handle_anthropic_count_tokens(req, res);
                 });
}

void HttpServer::handle_health(const httplib::Request&, httplib::Response& res) const {
    if (!engine_ || !engine_->is_available()) {
        res.status = 503;
        res.set_content(json({{"status", "loading"}}).dump(), "application/json");
        return;
    }
    const auto mem = engine_->memory_summary();
    const auto st  = engine_->runtime_stats();
    json body      = {
        {"status", "ok"},
        {"model", options_.model_id},
        {"max_context", mem.max_context},
        {"kv_cache", kv_cache_storage_name(mem.kv_cache)},
        {"vision", mem.vision_weight_bytes > 0},
        {"requests", st.requests},
        {"waiting_requests", st.waiting_requests},
        {"active_request", st.active_request},
    };
    res.status = 200;
    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_metrics(const httplib::Request&, httplib::Response& res) const {
    if (!engine_ || !engine_->is_available()) {
        res.status = 503;
        res.set_content("# engine loading\n", "text/plain; version=0.0.4; charset=utf-8");
        return;
    }
    const auto mem = engine_->memory_summary();
    const auto st  = engine_->runtime_stats();

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.setf(std::ios::fixed);
    out.precision(6);

    auto emit_counter = [&](const char* name, const char* help, auto val) {
        out << "# HELP " << name << ' ' << help << '\n'
            << "# TYPE " << name << " counter\n"
            << name << ' ' << val << '\n';
    };
    auto emit_gauge = [&](const char* name, const char* help, auto val) {
        out << "# HELP " << name << ' ' << help << '\n'
            << "# TYPE " << name << " gauge\n"
            << name << ' ' << val << '\n';
    };

    emit_counter("mengine_requests_total", "Total completed requests.", st.requests);
    emit_gauge("mengine_requests_active", "Currently executing requests (0 or 1).",
               st.active_request ? 1 : 0);
    emit_gauge("mengine_requests_waiting", "Requests waiting in the FIFO queue.",
               st.waiting_requests);
    emit_counter("mengine_prefill_tokens_total", "Total computed prompt prefill tokens.",
                 st.computed_prefill_tokens);
    emit_counter("mengine_reused_prompt_tokens_total",
                 "Total prompt tokens reused from prefix caches.", st.reused_prompt_tokens);
    emit_counter("mengine_decode_tokens_total", "Total committed output tokens.",
                 st.committed_decode_tokens);
    emit_counter("mengine_decode_steps_total", "Total decode/verify steps executed.",
                 st.decode_steps);
    emit_counter("mengine_prefill_seconds_total", "Cumulative prompt prefill seconds.",
                 st.prefill_seconds);
    emit_counter("mengine_decode_seconds_total", "Cumulative decode seconds.", st.decode_seconds);
    emit_counter("mengine_dflash_rounds_total", "Total DFlash-2 speculative rounds.",
                 st.dflash_rounds);
    emit_counter("mengine_dflash_drafted_tokens_total", "Total DFlash-2 drafted tokens.",
                 st.dflash_drafted_tokens);
    emit_counter("mengine_dflash_accepted_tokens_total", "Total DFlash-2 accepted draft tokens.",
                 st.dflash_accepted_tokens);
    emit_counter("mengine_lookup_rounds_total", "Total prompt-lookup speculative rounds.",
                 st.lookup_rounds);
    emit_counter("mengine_lookup_drafted_tokens_total", "Total prompt-lookup drafted tokens.",
                 st.lookup_drafted_tokens);
    emit_counter("mengine_lookup_accepted_tokens_total",
                 "Total prompt-lookup accepted draft tokens.", st.lookup_accepted_tokens);
    emit_counter("mengine_snapshot_restores_total", "Total prefix snapshot/branch/disk restores.",
                 st.snapshot_restores);

    emit_gauge("mengine_max_context_tokens", "Configured maximum context length in tokens.",
               mem.max_context);
    emit_gauge("mengine_vram_target_bytes", "Target backbone weight bytes in VRAM.",
               mem.target_weight_bytes);
    emit_gauge("mengine_vram_dflash_bytes", "DFlash drafter weight bytes in VRAM.",
               mem.dflash_weight_bytes);
    emit_gauge("mengine_vram_vision_bytes", "Vision encoder weight bytes in VRAM.",
               mem.vision_weight_bytes);
    emit_gauge("mengine_vram_state_bytes", "Mapped KV/ring state bytes in VRAM.", mem.state_bytes);
    emit_gauge("mengine_vram_workspace_bytes", "Scratch workspace bytes in VRAM.",
               mem.workspace_bytes);
    emit_gauge("mengine_host_pinned_bytes", "Pinned linear snapshot bytes in host RAM.",
               mem.host_pinned_bytes);
    emit_gauge("mengine_snapshot_slots", "Configured linear pinned snapshot slots.",
               mem.snapshot_slots);
    emit_gauge("mengine_snapshot_occupied", "Occupied linear pinned snapshot slots.",
               mem.snapshot_occupied);
    emit_gauge("mengine_ram_branch_budget_bytes", "Configured RAM parked-branch budget in bytes.",
               mem.ram_branch_budget_bytes);
    emit_gauge("mengine_ram_branch_bytes", "Current RAM parked-branch occupancy in bytes.",
               mem.ram_branch_bytes);
    emit_gauge("mengine_ram_branch_max", "Configured maximum RAM parked branches.",
               mem.ram_branch_max);
    emit_gauge("mengine_ram_branch_count", "Current number of parked RAM branches.",
               mem.ram_branch_count);
    emit_gauge("mengine_disk_kv_capacity_bytes", "Configured disk KV cache capacity in bytes.",
               mem.disk_kv_max_bytes);
    emit_gauge("mengine_disk_kv_bytes", "Current disk KV cache occupancy in bytes.",
               mem.disk_kv_bytes);
    emit_gauge("mengine_disk_kv_entries", "Current number of disk KV cache entries.",
               mem.disk_kv_entries);

    res.status = 200;
    res.set_content(out.str(), "text/plain; version=0.0.4; charset=utf-8");
}

void HttpServer::handle_models(const httplib::Request& req, httplib::Response& res) const {
    if (!check_auth(req, res, false)) return;
    json model_obj = {{"id", options_.model_id},
                      {"object", "model"},
                      {"created", unix_now()},
                      {"owned_by", "meta"}};
    json body      = {{"object", "list"}, {"data", json::array({model_obj})}};
    res.status     = 200;
    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    if (!check_auth(req, res, false)) return;
    json model_obj = {{"id", options_.model_id},
                      {"object", "model"},
                      {"created", unix_now()},
                      {"owned_by", "meta"}};
    res.status     = 200;
    res.set_content(model_obj.dump(), "application/json");
}

void HttpServer::handle_openai_chat(const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res, false)) return;
    if (!engine_ || !engine_->is_available()) {
        write_openai_error(res, 503, "server_error", "engine not ready");
        return;
    }

    const std::uint64_t seq = ++req_seq_;
    const std::string cid   = make_id("chatcmpl-", seq);
    const std::int64_t created = unix_now();

    try {
        const json body = json::parse(req.body);
        auto parsed     = parse_openai_chat_request(body, options_);
        auto prepared   = engine_->prepare(std::move(parsed.prompt));

        if (!parsed.stream) {
            auto result = engine_->generate(std::move(prepared), std::move(parsed.options));
            json msg    = {{"role", "assistant"}, {"content", result.content.empty() && !result.tool_calls.empty() ? json(nullptr) : json(result.content)}};
            if (!result.reasoning.empty()) msg["reasoning_content"] = result.reasoning;
            if (!result.tool_calls.empty()) {
                json tcs = json::array();
                for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
                    tcs.push_back({
                        {"id", make_id("call_", seq * 100 + i)},
                        {"type", "function"},
                        {"function",
                         {{"name", result.tool_calls[i].name},
                          {"arguments", result.tool_calls[i].arguments_json}}},
                    });
                }
                msg["tool_calls"] = std::move(tcs);
            }
            const std::string fr = openai_finish_reason(result.finish_reason, !result.tool_calls.empty());
            json out = {
                {"id", cid},
                {"object", "chat.completion"},
                {"created", created},
                {"model", options_.model_id},
                {"choices",
                 json::array({{{"index", 0}, {"message", std::move(msg)}, {"finish_reason", fr}}})},
                {"usage",
                 {{"prompt_tokens", result.prompt.prompt_tokens},
                  {"completion_tokens", result.generated_token_ids.size()},
                  {"total_tokens", result.prompt.prompt_tokens + result.generated_token_ids.size()},
                  {"prompt_tokens_details", {{"cached_tokens", result.reused_prompt_tokens}}}}},
            };
            res.status = 200;
            res.set_content(out.dump(), "application/json");
            return;
        }

        // Streaming OpenAI SSE
        auto handle = std::make_shared<GenerationHandle>(
            engine_->submit(std::move(prepared), std::move(parsed.options),
                            OutputConsumerMode::Streaming));
        const std::string model_id = options_.model_id;
        const bool include_usage   = parsed.include_usage;

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [handle, cid, created, model_id, seq, include_usage](std::size_t, httplib::DataSink& ds) {
                std::atomic<bool> broken{false};
                auto send_chunk = [&](const json& j) {
                    const std::string line = "data: " + j.dump() + "\n\n";
                    if (!ds.write(line.data(), line.size())) broken.store(true);
                };

                // Initial role delta
                send_chunk({{"id", cid},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", model_id},
                            {"choices",
                             json::array({{{"index", 0},
                                           {"delta", {{"role", "assistant"}, {"content", ""}}},
                                           {"finish_reason", nullptr}}})}});

                struct SseSink final : OutputSink {
                    std::function<void(const json&)> emit;
                    std::string cid;
                    std::int64_t created;
                    std::string model_id;
                    void start(GenerationStart) override {}
                    void progress(PromptProgress) override {}
                    void timing(GenerationTimingObservation) override {}
                    void publish(OutputDelta d) override {
                        json delta = json::object();
                        if (d.channel == OutputChannel::Reasoning) {
                            delta["reasoning_content"] = d.text;
                        } else {
                            delta["content"] = d.text;
                        }
                        emit({{"id", cid},
                              {"object", "chat.completion.chunk"},
                              {"created", created},
                              {"model", model_id},
                              {"choices",
                               json::array({{{"index", 0},
                                             {"delta", std::move(delta)},
                                             {"finish_reason", nullptr}}})}});
                    }
                };

                SseSink sink;
                sink.emit     = send_chunk;
                sink.cid      = cid;
                sink.created  = created;
                sink.model_id = model_id;

                try {
                    auto result =
                        handle->wait(&sink, CancellationView([&]() { return broken.load(); }));
                    if (!broken.load()) {
                        for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
                            send_chunk({
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", model_id},
                                {"choices",
                                 json::array({{{"index", 0},
                                               {"delta",
                                                {{"tool_calls",
                                                  json::array(
                                                      {{{"index", i},
                                                        {"id", make_id("call_", seq * 100 + i)},
                                                        {"type", "function"},
                                                        {"function",
                                                         {{"name", result.tool_calls[i].name},
                                                          {"arguments",
                                                           result.tool_calls[i].arguments_json}}}}})}}},
                                               {"finish_reason", nullptr}}})},
                            });
                        }
                        const std::string fr =
                            openai_finish_reason(result.finish_reason, !result.tool_calls.empty());
                        send_chunk({{"id", cid},
                                    {"object", "chat.completion.chunk"},
                                    {"created", created},
                                    {"model", model_id},
                                    {"choices",
                                     json::array({{{"index", 0},
                                                   {"delta", json::object()},
                                                   {"finish_reason", fr}}})}});
                        if (include_usage) {
                            send_chunk({
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", model_id},
                                {"choices", json::array()},
                                {"usage",
                                 {{"prompt_tokens", result.prompt.prompt_tokens},
                                  {"completion_tokens", result.generated_token_ids.size()},
                                  {"total_tokens",
                                   result.prompt.prompt_tokens + result.generated_token_ids.size()},
                                  {"prompt_tokens_details",
                                   {{"cached_tokens", result.reused_prompt_tokens}}}}},
                            });
                        }
                        const std::string done = "data: [DONE]\n\n";
                        ds.write(done.data(), done.size());
                    }
                } catch (...) {
                }
                ds.done();
                return false;
            });
    } catch (const RequestError& e) {
        write_openai_error(res, http_status_for_error(e.kind()), "invalid_request_error", e.what());
    } catch (const std::exception& e) {
        write_openai_error(res, 400, "invalid_request_error", e.what());
    }
}

void HttpServer::handle_anthropic_count_tokens(const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res, true)) return;
    if (!engine_ || !engine_->is_available()) {
        write_anthropic_error(res, 503, "overloaded_error", "engine not ready");
        return;
    }
    try {
        const json body = json::parse(req.body);
        auto parsed     = parse_anthropic_request(body, options_, /*require_max_tokens=*/false);
        const auto n    = engine_->count_tokens(std::move(parsed.prompt));
        res.status      = 200;
        res.set_content(json({{"input_tokens", n}}).dump(), "application/json");
    } catch (const RequestError& e) {
        write_anthropic_error(res, http_status_for_error(e.kind()), "invalid_request_error", e.what());
    } catch (const std::exception& e) {
        write_anthropic_error(res, 400, "invalid_request_error", e.what());
    }
}

void HttpServer::handle_anthropic_messages(const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, res, true)) return;
    if (!engine_ || !engine_->is_available()) {
        write_anthropic_error(res, 503, "overloaded_error", "engine not ready");
        return;
    }

    const std::uint64_t seq = ++req_seq_;
    const std::string mid   = make_id("msg_", seq);

    try {
        const json body = json::parse(req.body);
        auto parsed     = parse_anthropic_request(body, options_, /*require_max_tokens=*/true);
        auto prepared   = engine_->prepare(std::move(parsed.prompt));

        if (!parsed.stream) {
            auto result  = engine_->generate(std::move(prepared), std::move(parsed.options));
            json content = json::array();
            if (!result.reasoning.empty()) {
                content.push_back({{"type", "thinking"}, {"thinking", result.reasoning}});
            }
            if (!result.content.empty()) {
                content.push_back({{"type", "text"}, {"text", result.content}});
            }
            for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
                json input_obj = json::object();
                try {
                    input_obj = json::parse(result.tool_calls[i].arguments_json);
                } catch (...) {
                }
                content.push_back({
                    {"type", "tool_use"},
                    {"id", make_id("toolu_", seq * 100 + i)},
                    {"name", result.tool_calls[i].name},
                    {"input", std::move(input_obj)},
                });
            }
            const std::string sr =
                anthropic_stop_reason(result.finish_reason, !result.tool_calls.empty());
            json out = {
                {"id", mid},
                {"type", "message"},
                {"role", "assistant"},
                {"model", options_.model_id},
                {"content", std::move(content)},
                {"stop_reason", sr},
                {"stop_sequence",
                 result.matched_stop_string ? json(*result.matched_stop_string) : json(nullptr)},
                {"usage",
                 {{"input_tokens", result.prompt.prompt_tokens},
                  {"output_tokens", result.generated_token_ids.size()},
                  {"cache_read_input_tokens", result.reused_prompt_tokens}}},
            };
            res.status = 200;
            res.set_content(out.dump(), "application/json");
            return;
        }

        // Streaming Anthropic Messages SSE
        const std::uint32_t prompt_toks = prepared.summary().prompt_tokens;
        auto handle = std::make_shared<GenerationHandle>(
            engine_->submit(std::move(prepared), std::move(parsed.options),
                            OutputConsumerMode::Streaming));
        const std::string model_id = options_.model_id;

        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider(
            "text/event-stream",
            [handle, mid, model_id, prompt_toks, seq](std::size_t, httplib::DataSink& ds) {
                std::atomic<bool> broken{false};
                auto send_ev = [&](std::string_view ev, const json& j) {
                    const std::string s = "event: " + std::string(ev) + "\ndata: " + j.dump() + "\n\n";
                    if (!ds.write(s.data(), s.size())) broken.store(true);
                };

                struct AnthSink final : OutputSink {
                    std::function<void(std::string_view, const json&)> emit;
                    std::string mid, model_id;
                    std::uint32_t prompt_toks = 0;
                    bool started              = false;
                    int block_idx             = -1;
                    int open_kind             = 0; // 0=none, 1=thinking, 2=text

                    void ensure_started(std::uint32_t reused) {
                        if (started) return;
                        started = true;
                        emit("message_start",
                             {{"type", "message_start"},
                              {"message",
                               {{"id", mid},
                                {"type", "message"},
                                {"role", "assistant"},
                                {"model", model_id},
                                {"content", json::array()},
                                {"stop_reason", nullptr},
                                {"stop_sequence", nullptr},
                                {"usage",
                                 {{"input_tokens", prompt_toks},
                                  {"output_tokens", 0},
                                  {"cache_read_input_tokens", reused}}}}}});
                    }

                    void close_block() {
                        if (open_kind == 0) return;
                        emit("content_block_stop",
                             {{"type", "content_block_stop"}, {"index", block_idx}});
                        open_kind = 0;
                    }

                    void start(GenerationStart s) override { ensure_started(s.reused_prompt_tokens); }
                    void progress(PromptProgress) override {}
                    void timing(GenerationTimingObservation) override {}
                    void publish(OutputDelta d) override {
                        ensure_started(0);
                        const int want = (d.channel == OutputChannel::Reasoning) ? 1 : 2;
                        if (open_kind != want) {
                            close_block();
                            ++block_idx;
                            open_kind = want;
                            if (want == 1) {
                                emit("content_block_start",
                                     {{"type", "content_block_start"},
                                      {"index", block_idx},
                                      {"content_block", {{"type", "thinking"}, {"thinking", ""}}}});
                            } else {
                                emit("content_block_start",
                                     {{"type", "content_block_start"},
                                      {"index", block_idx},
                                      {"content_block", {{"type", "text"}, {"text", ""}}}});
                            }
                        }
                        if (want == 1) {
                            emit("content_block_delta",
                                 {{"type", "content_block_delta"},
                                  {"index", block_idx},
                                  {"delta", {{"type", "thinking_delta"}, {"thinking", d.text}}}});
                        } else {
                            emit("content_block_delta",
                                 {{"type", "content_block_delta"},
                                  {"index", block_idx},
                                  {"delta", {{"type", "text_delta"}, {"text", d.text}}}});
                        }
                    }
                };

                AnthSink sink;
                sink.emit        = send_ev;
                sink.mid         = mid;
                sink.model_id    = model_id;
                sink.prompt_toks = prompt_toks;

                try {
                    auto result =
                        handle->wait(&sink, CancellationView([&]() { return broken.load(); }));
                    if (!broken.load()) {
                        sink.ensure_started(result.reused_prompt_tokens);
                        sink.close_block();
                        for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
                            const int idx = ++sink.block_idx;
                            send_ev("content_block_start",
                                    {{"type", "content_block_start"},
                                     {"index", idx},
                                     {"content_block",
                                      {{"type", "tool_use"},
                                       {"id", make_id("toolu_", seq * 100 + i)},
                                       {"name", result.tool_calls[i].name},
                                       {"input", json::object()}}}});
                            send_ev("content_block_delta",
                                    {{"type", "content_block_delta"},
                                     {"index", idx},
                                     {"delta",
                                      {{"type", "input_json_delta"},
                                       {"partial_json", result.tool_calls[i].arguments_json}}}});
                            send_ev("content_block_stop",
                                    {{"type", "content_block_stop"}, {"index", idx}});
                        }
                        const std::string sr =
                            anthropic_stop_reason(result.finish_reason, !result.tool_calls.empty());
                        send_ev("message_delta",
                                {{"type", "message_delta"},
                                 {"delta",
                                  {{"stop_reason", sr},
                                   {"stop_sequence",
                                    result.matched_stop_string ? json(*result.matched_stop_string)
                                                               : json(nullptr)}}},
                                 {"usage", {{"output_tokens", result.generated_token_ids.size()}}}});
                        send_ev("message_stop", {{"type", "message_stop"}});
                    }
                } catch (...) {
                }
                ds.done();
                return false;
            });
    } catch (const RequestError& e) {
        write_anthropic_error(res, http_status_for_error(e.kind()), "invalid_request_error", e.what());
    } catch (const std::exception& e) {
        write_anthropic_error(res, 400, "invalid_request_error", e.what());
    }
}

} // namespace mengine::serve
