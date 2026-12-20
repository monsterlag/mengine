// Unit & parity tests for mengine::text (o200k_base Tokenizer, Muse Glimmer 1.5 ChatTemplate,
// ATEM tool-call parser, and recipient-framed OutputSession).

#include "core/model_dims.h"
#include "text/chat_template.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_model_dir() {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("MENGINE_MODEL_DIR"); env && *env) {
        candidates.emplace_back(env);
    }
    candidates.emplace_back("models/Muse-Glimmer-1.5-30B-NVFP4-Abliterated");
    candidates.emplace_back("models/Muse-Glimmer-1.5-30B-NVFP4");
    candidates.emplace_back("../models/Muse-Glimmer-1.5-30B-NVFP4-Abliterated");
    candidates.emplace_back("../models/Muse-Glimmer-1.5-30B-NVFP4");
    candidates.emplace_back("/mnt/data/muse-glimmer-1.5/model-abliterated");
    candidates.emplace_back("/mnt/data/muse-glimmer-1.5/model");
    for (const auto& dir : candidates) {
        if (fs::is_regular_file(dir / "tokenizer.json")) return dir;
    }
    return {};
}

int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

struct CollectingSink : mengine::OutputSink {
    std::string content;
    std::string reasoning;
    void start(mengine::GenerationStart) override {}
    void progress(mengine::PromptProgress) override {}
    void timing(mengine::GenerationTimingObservation) override {}
    void publish(mengine::OutputDelta delta) override {
        if (delta.channel == mengine::OutputChannel::Content) content += delta.text;
        else reasoning += delta.text;
    }
};

} // namespace

int main() {
    using namespace mengine;
    using namespace mengine::text;

    const std::filesystem::path model_dir = find_model_dir();
    if (model_dir.empty()) {
        std::printf("SKIP: no Muse Glimmer 1.5 tokenizer found (set MENGINE_MODEL_DIR to run)\n");
        return 0;
    }
    auto fe                               = TextFrontend::load(model_dir);
    const Tokenizer& tok                  = fe.tokenizer();
    std::printf("Loaded tokenizer: vocab=%d\n", tok.vocab_size());
    expect(tok.vocab_size() == dims::kVocab, "vocab_size == 202048");

    // 1. Round-trip tests across diverse Unicode, code, whitespace, contractions, and special tokens
    const std::vector<std::string> cases = {
        "Hello, world!",
        "I'm don't WON'T we're they've I'll he'd",
        "   leading spaces   and  trailing   \n\n\r\n  tabs\t\t1234567890",
        "camelCase PascalCase SCREAMING_SNAKE_CASE foo123bar",
        "Café naïve résumé — 日本語テスト 🚀🔥✨ e\xCC\x81",
        "int main() { return 0; } // C++20 -> template<typename T>",
        "{\"key\": [1, 2.5, true, null, \"hello\\nworld\"]}",
        "<|begin_of_text|><|start|>user<|message|>Hi!<|eot|><|start|>assistant",
    };

    for (std::size_t i = 0; i < cases.size(); ++i) {
        const bool special = (i + 1 == cases.size());
        auto ids           = tok.encode(cases[i], special);
        auto dec           = tok.decode(ids, false);
        expect(dec == cases[i], ("roundtrip case " + std::to_string(i)).c_str());
        if (i == 0 || i == 1 || i == 4 || special) {
            std::printf("case %zu (%zu toks):", i, ids.size());
            for (TokenId id : ids) std::printf(" %d", id);
            std::printf("\n");
        }
    }

    // 2. ChatTemplate rendering with system, user, assistant reasoning + ATEM tool call + tool output + tools
    PromptInput pi{};
    pi.messages.push_back({ChatRole::System, "Be concise."});
    pi.messages.push_back({ChatRole::User, "What is the weather in Tokyo?"});
    ChatMessage asst{};
    asst.role              = ChatRole::Assistant;
    asst.reasoning_content = "I should call get_weather.";
    asst.content           = "Checking weather now.";
    asst.tool_calls.push_back({"call_1", "get_weather", "{\"city\": \"Tokyo\", \"days\": 3}"});
    pi.messages.push_back(asst);
    ChatMessage tool_msg{};
    tool_msg.role         = ChatRole::Tool;
    tool_msg.tool_call_id = "call_1";
    tool_msg.content      = "{\"temp_c\": 21}";
    pi.messages.push_back(tool_msg);

    pi.options.reasoning_effort = ReasoningEffort::Medium;
    pi.options.tool_jsons.push_back(R"({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather forecast",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                },
                "required": ["city"]
            }
        }
    })");

    auto prep = fe.prepare(pi);
    std::printf("Rendered chat template: %u prompt tokens\n", prep.summary.prompt_tokens);
    expect(prep.summary.prompt_tokens > 100, "rendered prompt non-trivial");
    expect(prep.token_ids.front() == dims::kBosToken, "starts with BOS");
    expect(prep.token_ids.back() != dims::kEotToken, "ends with generation prompt");

    // 3. OutputSession streaming test: to=self -> to=commentary -> to=get_weather -> to=user -> <|eot|>
    const std::string sim_out =
        " to=self<|message|>Thinking about Tokyo weather.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Let me check.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=user<|message|>It is 21C in Tokyo.<|eot|>";

    auto sim_ids = tok.encode(sim_out, /*recognize_special=*/true);
    CollectingSink sink;
    StopPolicy sp{};
    OutputOptions oo{};
    OutputSession sess(tok, {dims::kEosToken, dims::kEotToken}, sp, oo, prep.tool_schemas, &sink);
    bool stopped = false;
    for (TokenId id : sim_ids) {
        if (sess.push_token(id)) {
            stopped = true;
            break;
        }
    }
    auto res = sess.finish(FinishReason::OutputLimit);
    expect(stopped && res.finish_reason == FinishReason::StopToken, "stopped on <|eot|>");
    expect(res.reasoning == "Thinking about Tokyo weather.", "reasoning extracted cleanly");
    expect(res.content == "Let me check.It is 21C in Tokyo.", "content streamed cleanly");
    expect(sink.reasoning == res.reasoning && sink.content == res.content, "streaming sink matches");
    expect(res.tool_calls.size() == 1, "parsed 1 ATEM tool call");
    if (res.tool_calls.size() == 1) {
        std::printf("Parsed ATEM tool call: name=%s args=%s\n", res.tool_calls[0].name.c_str(),
                    res.tool_calls[0].arguments_json.c_str());
        expect(res.tool_calls[0].name == "get_weather", "tool call name");
        expect(res.tool_calls[0].arguments_json == "{\"city\":\"Tokyo\",\"days\":3}",
               "tool call typed JSON arguments");
    }

    if (g_fail == 0) {
        std::printf("ALL TEXT TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "%d text tests FAILED!\n", g_fail);
    return 1;
}
