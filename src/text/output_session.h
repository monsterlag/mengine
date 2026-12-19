#pragma once

// Streaming Muse Glimmer 1.5 recipient-framed output session:
//   - Parses `to=self<|message|>...<|eom|>` -> OutputChannel::Reasoning
//   - Parses `to=commentary<|message|>...<|eom|>` / `to=user<|message|>...<|eot|>` -> OutputChannel::Content
//   - Parses `to=<tool><|message|><atem:function_calls>...</atem:function_calls><|eom|>` -> GeneratedToolCall
//   - Supports raw mode, stop tokens, stop strings (with holdback), and thinking-budget state queries.

#include "mengine/types.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace mengine::text {

struct OutputSessionResult {
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
};

class OutputSession {
public:
    OutputSession(const Tokenizer& tokenizer, const std::vector<TokenId>& model_eos_tokens,
                  const StopPolicy& stop_policy, const OutputOptions& output_options,
                  const ToolSchemaMap& tool_schemas, OutputSink* sink);

    // Feeds one generated token. Returns true if generation should STOP (stop token or stop string).
    bool push_token(TokenId id);

    // Flushes any buffered trailing text / pending tool-call block and returns the aggregated result.
    OutputSessionResult finish(FinishReason fallback_reason);

    [[nodiscard]] bool in_reasoning() const noexcept {
        return !raw_ && phase_ == Phase::Body && block_kind_ == BlockKind::Reasoning;
    }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }

    // Forces exit from reasoning block after injecting `<|eom|><|start|>assistant to=user<|message|>`.
    void force_enter_user_content();

private:
    enum class Phase : std::uint8_t { Header, Body };
    enum class BlockKind : std::uint8_t { Content, Reasoning, ToolCall };

    void finish_current_block();
    bool emit_channel_text(OutputChannel ch, std::string_view text);
    void flush_channel_holdback(OutputChannel ch);
    void publish_delta(OutputChannel ch, std::string text);
    bool is_stop_token(TokenId id) const noexcept;

    const Tokenizer& tok_;
    StopPolicy stop_;
    OutputOptions opts_;
    const ToolSchemaMap& schemas_;
    OutputSink* sink_ = nullptr;

    bool raw_ = false;
    std::unordered_set<TokenId> stop_tokens_;
    std::size_t max_stop_len_content_   = 0;
    std::size_t max_stop_len_reasoning_ = 0;

    Phase phase_          = Phase::Header;
    BlockKind block_kind_ = BlockKind::Content;
    std::string header_buf_;
    std::string tool_buf_;
    std::string hold_content_;
    std::string hold_reasoning_;

    Tokenizer::StreamDecoder decoder_;
    std::string content_;
    std::string reasoning_;
    std::vector<GeneratedToolCall> tool_calls_;
    ToolCallParseDiagnostics tool_diag_;
    std::uint32_t reasoning_tokens_ = 0;
    FinishReason stop_reason_       = FinishReason::None;
    std::optional<std::string> matched_stop_string_;
};

} // namespace mengine::text
