// mengine CLI: single-prompt, JSON messages file, or interactive multi-turn chat
// for Meta Muse Glimmer 1.5 (30B dense NVFP4 + DFlash-2).

#include "mengine/engine.h"
#include "serve/cli_common.h"
#include "text/image_processor.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using json = nlohmann::json;

struct CliOptions {
    bool help_requested = false;
    mengine::EngineOptions engine;
    std::string prompt;
    std::string system_prompt;
    std::vector<std::filesystem::path> images;
    std::filesystem::path messages_path;
    bool interactive        = false;
    std::uint32_t max_new   = 2048;
    bool raw_output         = false;
    bool print_token_ids    = false;
    bool stats              = false;
    bool show_thinking      = true;
    std::optional<bool> enable_thinking;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<mengine::ReasoningEffort> reasoning_effort;
    std::vector<mengine::TokenId> stop_token_ids;
    std::vector<mengine::StopString> stop_strings;
    mengine::SamplingOverrides sampling;
    bool greedy                     = false;
    mengine::serve::LogLevel log_level = mengine::serve::LogLevel::Warning;
};

std::uint32_t parse_u32(const char* text, const char* label, bool allow_zero = false) {
    const std::uint64_t value = mengine::serve::parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " --model-dir PATH [--prompt TEXT | --messages FILE | --interactive] [options]\n"
           "\nRequest:\n"
           "  -p, --prompt TEXT         one user message (omit to start interactive chat)\n"
           "  --image PATH              attach an image file (PNG/JPEG/WebP/BMP/GIF, repeatable)\n"
           "  --system TEXT             optional system prompt\n"
           "  --messages FILE           OpenAI-style messages JSON (array or {messages,tools})\n"
           "  -i, --interactive         interactive multi-turn chat REPL\n"
           "  --max-new N               output token limit (default 2048)\n"
           "  --reasoning-effort low|medium|high|xhigh|off\n"
           "  --no-thinking             alias for --reasoning-effort low with hidden reasoning\n"
           "  --hide-thinking           do not print model reasoning to stderr\n"
           "  --thinking-budget N       cap model thinking tokens\n"
           "  --stop TEXT               content stop string (repeatable)\n"
           "  --reasoning-stop TEXT     reasoning stop string (repeatable)\n"
           "  --stop-token-id N         extra stop token id (repeatable)\n"
           "  --greedy                  temperature 0 (exact argmax)\n"
           "  --raw-output              disable recipient/tool parsing; publish raw text\n"
           "  --print-token-ids         print generated token ids to stderr\n"
           "  --stats                   print timing, throughput, speculation, and VRAM stats\n"
           "  --log-level trace|debug|info|warning|error|critical|off (default warning)\n"
           "\nEngine:\n" +
           mengine::serve::engine_flags_usage() + "\nSampling overrides:\n" +
           mengine::serve::sampling_flags_usage() +
           "\nStreams content to stdout and reasoning/diagnostics to stderr.\n"
           "Exit codes: 0 ok, 1 error, 2 startup resource error.\n";
}

CliOptions parse_cli_options(int argc, char** argv) {
    CliOptions o;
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
        if (mengine::serve::parse_engine_flag(arg, val, o.engine) ||
            mengine::serve::parse_sampling_flag(arg, val, o.sampling)) {
            continue;
        }
        if (arg == "--prompt" || arg == "-p") {
            o.prompt = val("--prompt");
        } else if (arg == "--image") {
            o.images.emplace_back(val("--image"));
        } else if (arg == "--system") {
            o.system_prompt = val("--system");
        } else if (arg == "--messages") {
            o.messages_path = val("--messages");
        } else if (arg == "--interactive" || arg == "-i") {
            o.interactive = true;
        } else if (arg == "--max-new") {
            o.max_new = parse_u32(val("--max-new"), "max-new");
        } else if (arg == "--raw-output") {
            o.raw_output = true;
        } else if (arg == "--print-token-ids") {
            o.print_token_ids = true;
        } else if (arg == "--stats") {
            o.stats = true;
        } else if (arg == "--hide-thinking") {
            o.show_thinking = false;
        } else if (arg == "--no-thinking") {
            o.enable_thinking  = false;
            o.reasoning_effort = mengine::ReasoningEffort::Low;
        } else if (arg == "--thinking-budget") {
            o.thinking_budget = parse_u32(val("--thinking-budget"), "thinking-budget");
        } else if (arg == "--reasoning-effort") {
            const auto parsed = mengine::parse_reasoning_effort(val("--reasoning-effort"));
            if (!parsed) throw std::invalid_argument("invalid --reasoning-effort");
            o.reasoning_effort = *parsed;
        } else if (arg == "--stop-token-id") {
            const std::uint32_t tok = parse_u32(val("--stop-token-id"), "stop-token-id", true);
            o.stop_token_ids.push_back(static_cast<mengine::TokenId>(tok));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = val(arg == "--stop" ? "--stop" : "--reasoning-stop");
            if (text.empty()) throw std::invalid_argument("stop string must not be empty");
            o.stop_strings.push_back(mengine::StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? mengine::OutputChannel::Content
                                           : mengine::OutputChannel::Reasoning,
            });
        } else if (arg == "--greedy") {
            o.greedy = true;
        } else if (arg == "--log-level") {
            o.log_level = mengine::serve::parse_log_level(val("--log-level"));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    mengine::serve::validate_engine_options(o.engine);
    if (o.prompt.empty() && o.messages_path.empty() && o.images.empty()) {
        o.interactive = true;
    }
    if (!o.images.empty() && o.prompt.empty() && o.messages_path.empty() && !o.interactive) {
        o.prompt = "Describe this image.";
    }
    if (!o.prompt.empty() && !o.messages_path.empty()) {
        throw std::invalid_argument("pass at most one of --prompt or --messages");
    }
    if (o.greedy) o.sampling.temperature = 0.0F;
    return o;
}

mengine::ChatRole parse_role(std::string_view r) {
    if (r == "system") return mengine::ChatRole::System;
    if (r == "developer") return mengine::ChatRole::Developer;
    if (r == "assistant") return mengine::ChatRole::Assistant;
    if (r == "tool") return mengine::ChatRole::Tool;
    return mengine::ChatRole::User;
}

mengine::PromptInput load_messages_file(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open messages file: " + path.string());
    const json root = json::parse(f);
    mengine::PromptInput input;
    const json* msgs = nullptr;
    if (root.is_array()) {
        msgs = &root;
    } else if (root.is_object() && root.contains("messages") && root["messages"].is_array()) {
        msgs = &root["messages"];
        if (root.contains("tools") && root["tools"].is_array()) {
            for (const auto& t : root["tools"]) input.options.tool_jsons.push_back(t.dump());
        }
    } else {
        throw std::invalid_argument("messages file must be a JSON array or object with 'messages'");
    }
    for (const auto& m : *msgs) {
        mengine::ChatMessage cm;
        cm.role = parse_role(m.value("role", "user"));
        if (m.contains("content") && m["content"].is_string()) {
            cm.content = m["content"].get<std::string>();
        } else if (m.contains("content") && m["content"].is_array()) {
            bool has_img = false;
            std::vector<mengine::MessagePart> parts;
            for (const auto& part : m["content"]) {
                if (!part.is_object()) continue;
                const std::string t = part.value("type", "");
                if (t == "text" || t == "input_text") {
                    parts.push_back(
                        {mengine::MessagePart::Kind::Text, part.value("text", ""), {}});
                } else if (t == "image_url" || t == "input_image" || t == "image") {
                    has_img = true;
                    std::string url;
                    if (part.contains("image_url")) {
                        const auto& iu = part["image_url"];
                        url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
                    } else if (part.contains("url") && part["url"].is_string()) {
                        url = part["url"].get<std::string>();
                    }
                    parts.push_back({mengine::MessagePart::Kind::ImageUrl, {}, std::move(url)});
                }
            }
            if (has_img) {
                cm.parts = std::move(parts);
            } else {
                for (const auto& p : parts) cm.content += p.text;
            }
        }
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            cm.reasoning_content = m["reasoning_content"].get<std::string>();
        }
        if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
            cm.tool_call_id = m["tool_call_id"].get<std::string>();
        }
        if (m.contains("name") && m["name"].is_string()) {
            cm.name = m["name"].get<std::string>();
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
            for (const auto& tc : m["tool_calls"]) {
                mengine::ToolCall call;
                call.id = tc.value("id", "");
                if (tc.contains("function") && tc["function"].is_object()) {
                    call.name           = tc["function"].value("name", "");
                    call.arguments_json = tc["function"].value("arguments", "{}");
                }
                cm.tool_calls.push_back(std::move(call));
            }
        }
        input.messages.push_back(std::move(cm));
    }
    return input;
}

class StreamingSink final : public mengine::OutputSink {
public:
    explicit StreamingSink(bool show_thinking) : show_thinking_(show_thinking) {}

    void start(mengine::GenerationStart) override {}
    void progress(mengine::PromptProgress) override {}
    void timing(mengine::GenerationTimingObservation) override {}

    void publish(mengine::OutputDelta delta) override {
        if (delta.text.empty()) return;
        if (delta.channel == mengine::OutputChannel::Reasoning) {
            if (!show_thinking_) return;
            if (!reasoning_header_) {
                std::cerr << "\033[2m<thought>\n";
                reasoning_header_ = true;
            }
            std::cerr << delta.text << std::flush;
            reasoning_ends_nl_ = (delta.text.back() == '\n');
        } else {
            if (reasoning_header_ && !reasoning_closed_) {
                if (!reasoning_ends_nl_) std::cerr << '\n';
                std::cerr << "</thought>\033[0m\n" << std::flush;
                reasoning_closed_ = true;
            }
            std::cout << delta.text << std::flush;
            content_seen_    = true;
            content_ends_nl_ = (delta.text.back() == '\n');
        }
    }

    void finish(bool ok = true) {
        if (finished_) return;
        finished_ = true;
        if (reasoning_header_ && !reasoning_closed_) {
            if (!reasoning_ends_nl_) std::cerr << '\n';
            std::cerr << "</thought>\033[0m\n" << std::flush;
            reasoning_closed_ = true;
        }
        if ((ok && !content_seen_) || (content_seen_ && !content_ends_nl_)) {
            std::cout << '\n';
        }
        std::cout.flush();
    }

private:
    bool show_thinking_     = true;
    bool reasoning_header_  = false;
    bool reasoning_closed_  = false;
    bool reasoning_ends_nl_ = false;
    bool content_seen_      = false;
    bool content_ends_nl_   = false;
    bool finished_          = false;
};

void print_metric(std::string_view label, std::string_view value) {
    std::cerr << std::left << std::setw(28) << label << value << '\n';
}

std::string fmt_rate(double tokens, double seconds) {
    if (tokens <= 0.0 || seconds <= 0.0) return "n/a";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << (tokens / seconds) << " tok/s";
    return oss.str();
}

std::string fmt_sec(double s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << s << " s";
    return oss.str();
}

std::string fmt_gib(std::uint64_t b) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (double(b) / double(1ULL << 30)) << " GiB";
    return oss.str();
}

const char* finish_name(mengine::FinishReason r) {
    switch (r) {
    case mengine::FinishReason::None: return "none";
    case mengine::FinishReason::OutputLimit: return "output-limit";
    case mengine::FinishReason::ContextCapacity: return "context-capacity";
    case mengine::FinishReason::StopToken: return "stop-token";
    case mengine::FinishReason::StopString: return "stop-string";
    case mengine::FinishReason::Cancelled: return "cancelled";
    }
    return "unknown";
}

void print_stats(const mengine::GenerationResult& result,
                 const mengine::ResolvedSamplingParameters& samp,
                 const mengine::MemorySummary& mem) {
    const std::size_t gen      = result.generated_token_ids.size();
    const std::size_t decoded  = gen > 0 ? gen - 1 : 0;
    const std::size_t prefilled = result.prompt.prompt_tokens - result.reused_prompt_tokens;

    std::cerr << "\n--- mengine stats ---\n";
    if (samp.temperature <= 0.0F) {
        print_metric("sampling", "greedy (temperature 0)");
    } else {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << "temp=" << samp.temperature
            << " top_p=" << samp.top_p << " top_k=" << samp.top_k << " min_p=" << samp.min_p
            << " seed=" << samp.seed;
        print_metric("sampling", oss.str());
    }
    print_metric("finish reason", finish_name(result.finish_reason));
    print_metric("prompt tokens", std::to_string(result.prompt.prompt_tokens));
    print_metric("reused prompt tokens", std::to_string(result.reused_prompt_tokens));
    print_metric("generated tokens", std::to_string(gen));
    print_metric("reasoning tokens", std::to_string(result.reasoning_tokens));
    print_metric("prefill", fmt_sec(result.timings.prefill_seconds) + " (" +
                                fmt_rate(double(prefilled), result.timings.prefill_seconds) + ")");
    print_metric("decode", fmt_sec(result.timings.decode_seconds) + " (" +
                               fmt_rate(double(decoded), result.timings.decode_seconds) + ")");
    print_metric("total", fmt_sec(result.timings.total_seconds));

    const auto& sp = result.speculative;
    print_metric("speculation", std::string(mengine::speculative_backend_name(sp.backend)));
    if (sp.rounds > 0) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << (1.0 + double(sp.accepted_tokens) / double(sp.rounds)) << " tok/round ("
            << sp.accepted_tokens << "/" << sp.drafted_tokens << ", dflash=" << sp.dflash_rounds
            << " lookup=" << sp.lookup_rounds << ")";
        print_metric("spec acceptance", oss.str());
    }
    print_metric("target weights (vram)", fmt_gib(mem.target_weight_bytes));
    if (mem.dflash_weight_bytes > 0) {
        print_metric("dflash-2 weights (vram)", fmt_gib(mem.dflash_weight_bytes));
    }
    if (mem.vision_weight_bytes > 0) {
        print_metric("vision weights (vram)", fmt_gib(mem.vision_weight_bytes));
    }
    print_metric("state+kv (vram)", fmt_gib(mem.state_bytes));
    print_metric("workspace (vram)", fmt_gib(mem.workspace_bytes));
}

mengine::RequestOptions make_request_options(const CliOptions& cli) {
    mengine::RequestOptions req;
    req.execution.sampling                = cli.sampling;
    req.execution.requested_output_tokens = cli.max_new;
    req.execution.thinking.budget         = cli.thinking_budget;
    req.stop.token_ids                    = cli.stop_token_ids;
    req.stop.strings                      = cli.stop_strings;
    req.output.raw                        = cli.raw_output;
    return req;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions cli;
    try {
        cli = parse_cli_options(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "mengine: " << e.what() << '\n' << usage_text(argv[0]);
        return 1;
    }
    if (cli.help_requested) {
        std::cout << usage_text(argv[0]);
        return 0;
    }
    mengine::serve::configure_logging(cli.log_level);

    try {
        mengine::Engine engine(cli.engine);
        const auto load = engine.load_summary();
        const auto mem  = engine.memory_summary();
        spdlog::info(
            "loaded {} in {:.2f}s (target {:.2f} GiB + dflash {:.2f} GiB + vision {:.2f} GiB)",
            load.model_name, load.load_seconds,
            double(mem.target_weight_bytes) / double(1ULL << 30),
            double(mem.dflash_weight_bytes) / double(1ULL << 30),
            double(mem.vision_weight_bytes) / double(1ULL << 30));

        if (!cli.interactive) {
            mengine::PromptInput input;
            if (!cli.messages_path.empty()) {
                input = load_messages_file(cli.messages_path);
            } else {
                if (!cli.system_prompt.empty()) {
                    input.messages.push_back(
                        {.role = mengine::ChatRole::System, .content = cli.system_prompt});
                }
                mengine::ChatMessage um{.role = mengine::ChatRole::User};
                if (!cli.images.empty()) {
                    for (const auto& img_path : cli.images) {
                        um.parts.push_back({mengine::MessagePart::Kind::ImageUrl,
                                            {},
                                            mengine::text::load_image_file_as_data_uri(img_path)});
                    }
                    if (!cli.prompt.empty()) {
                        um.parts.push_back({mengine::MessagePart::Kind::Text, cli.prompt, {}});
                    }
                } else {
                    um.content = cli.prompt;
                }
                input.messages.push_back(std::move(um));
            }
            if (cli.enable_thinking) input.options.enable_thinking = cli.enable_thinking;
            if (cli.reasoning_effort) input.options.reasoning_effort = cli.reasoning_effort;

            auto prompt = engine.prepare(std::move(input));
            StreamingSink sink(cli.show_thinking);
            auto handle = engine.submit(std::move(prompt), make_request_options(cli),
                                        mengine::OutputConsumerMode::Streaming);
            const auto samp = handle.resolved_sampling();
            mengine::GenerationResult result;
            try {
                result = handle.wait(&sink);
                sink.finish(true);
            } catch (...) {
                sink.finish(false);
                throw;
            }
            if (!result.tool_calls.empty()) {
                std::cerr << "\n[tool_calls]\n";
                for (const auto& tc : result.tool_calls) {
                    std::cerr << "  " << tc.name << "(" << tc.arguments_json << ")\n";
                }
            }
            if (cli.print_token_ids) {
                std::cerr << "generated ids:";
                for (const auto id : result.generated_token_ids) std::cerr << ' ' << id;
                std::cerr << '\n';
            }
            if (cli.stats) {
                print_stats(result, samp, engine.memory_summary());
            }
            return 0;
        }

        // Interactive multi-turn REPL (leverages SessionStore zero-copy prefix cache!)
        std::cerr << "mengine interactive chat (" << load.model_name
                  << "). Type /clear to reset, /quit or Ctrl-D to exit.\n";
        mengine::PromptInput conv;
        if (!cli.system_prompt.empty()) {
            conv.messages.push_back(
                {.role = mengine::ChatRole::System, .content = cli.system_prompt});
        }
        if (cli.enable_thinking) conv.options.enable_thinking = cli.enable_thinking;
        if (cli.reasoning_effort) conv.options.reasoning_effort = cli.reasoning_effort;

        std::string line;
        while (true) {
            std::cerr << "\n> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            if (line.empty()) continue;
            if (line == "/quit" || line == "/exit") break;
            if (line == "/clear" || line == "/reset") {
                conv.messages.clear();
                if (!cli.system_prompt.empty()) {
                    conv.messages.push_back(
                        {.role = mengine::ChatRole::System, .content = cli.system_prompt});
                }
                std::cerr << "[conversation cleared]\n";
                continue;
            }
            conv.messages.push_back({.role = mengine::ChatRole::User, .content = line});
            auto prompt = engine.prepare(conv);
            StreamingSink sink(cli.show_thinking);
            auto handle = engine.submit(std::move(prompt), make_request_options(cli),
                                        mengine::OutputConsumerMode::Streaming);
            const auto samp = handle.resolved_sampling();
            mengine::GenerationResult result;
            try {
                result = handle.wait(&sink);
                sink.finish(true);
            } catch (...) {
                sink.finish(false);
                throw;
            }
            conv.messages.push_back({
                .role              = mengine::ChatRole::Assistant,
                .content           = result.content,
                .reasoning_content = result.reasoning,
            });
            if (cli.stats) {
                print_stats(result, samp, engine.memory_summary());
            }
        }
        return 0;
    } catch (const mengine::StartupError& e) {
        spdlog::critical("startup failed: {}", e.what());
        return e.exit_code();
    } catch (const std::exception& e) {
        spdlog::error("{}", e.what());
        return 1;
    }
}
