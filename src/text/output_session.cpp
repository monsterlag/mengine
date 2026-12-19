#include "text/output_session.h"

#include "core/model_dims.h"

#include <algorithm>
#include <cctype>

namespace mengine::text {
namespace {

std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::string extract_recipient(std::string_view header) {
    const std::size_t pos = header.rfind("to=");
    if (pos == std::string_view::npos) return {};
    return std::string(trim_ascii(header.substr(pos + 3)));
}

} // namespace

OutputSession::OutputSession(const Tokenizer& tokenizer,
                             const std::vector<TokenId>& model_eos_tokens,
                             const StopPolicy& stop_policy, const OutputOptions& output_options,
                             const ToolSchemaMap& tool_schemas, OutputSink* sink)
    : tok_(tokenizer),
      stop_(stop_policy),
      opts_(output_options),
      schemas_(tool_schemas),
      sink_(sink),
      raw_(output_options.raw),
      decoder_(tokenizer, !output_options.preserve_special_tokens) {
    if (stop_.include_model_defaults) {
        for (TokenId id : model_eos_tokens) stop_tokens_.insert(id);
    }
    for (TokenId id : stop_.token_ids) stop_tokens_.insert(id);

    for (const auto& ss : stop_.strings) {
        if (ss.text.empty()) continue;
        if (ss.channel == OutputChannel::Content) {
            max_stop_len_content_ = std::max(max_stop_len_content_, ss.text.size());
        } else {
            max_stop_len_reasoning_ = std::max(max_stop_len_reasoning_, ss.text.size());
        }
    }

    if (raw_) {
        phase_      = Phase::Body;
        block_kind_ = BlockKind::Content;
    }
}

bool OutputSession::is_stop_token(TokenId id) const noexcept {
    return stop_tokens_.find(id) != stop_tokens_.end();
}

void OutputSession::publish_delta(OutputChannel ch, std::string text) {
    if (text.empty()) return;
    if (ch == OutputChannel::Content) {
        content_ += text;
    } else {
        reasoning_ += text;
    }
    if (sink_ != nullptr) {
        sink_->publish(OutputDelta{ch, std::move(text)});
    }
}

bool OutputSession::emit_channel_text(OutputChannel ch, std::string_view text) {
    if (text.empty()) return false;
    std::string& hold       = (ch == OutputChannel::Content) ? hold_content_ : hold_reasoning_;
    const std::size_t max_l = (ch == OutputChannel::Content) ? max_stop_len_content_
                                                             : max_stop_len_reasoning_;
    if (max_l == 0) {
        publish_delta(ch, std::string(text));
        return false;
    }

    hold.append(text);

    // Search for earliest stop string match on this channel.
    std::size_t best_pos   = std::string::npos;
    const StopString* best = nullptr;
    for (const auto& ss : stop_.strings) {
        if (ss.channel != ch || ss.text.empty()) continue;
        const std::size_t p = hold.find(ss.text);
        if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
            best_pos = p;
            best     = &ss;
        }
    }

    if (best != nullptr) {
        const std::size_t emit_len = best->include_in_output ? (best_pos + best->text.size()) : best_pos;
        if (emit_len > 0) {
            publish_delta(ch, hold.substr(0, emit_len));
        }
        hold.clear();
        matched_stop_string_ = best->text;
        stop_reason_         = FinishReason::StopString;
        return true;
    }

    const std::size_t keep = max_l - 1;
    if (hold.size() > keep) {
        const std::size_t emit_n = hold.size() - keep;
        publish_delta(ch, hold.substr(0, emit_n));
        hold.erase(0, emit_n);
    }
    return false;
}

void OutputSession::flush_channel_holdback(OutputChannel ch) {
    std::string& hold = (ch == OutputChannel::Content) ? hold_content_ : hold_reasoning_;
    if (!hold.empty()) {
        publish_delta(ch, std::move(hold));
        hold.clear();
    }
}

void OutputSession::finish_current_block() {
    if (phase_ != Phase::Body) return;
    const std::string tail = decoder_.flush();
    if (block_kind_ == BlockKind::ToolCall) {
        tool_buf_.append(tail);
        auto parsed = parse_atem_tool_calls(tool_buf_, schemas_, opts_.tool_name_max_length);
        tool_diag_.marker_seen = tool_diag_.marker_seen || parsed.diagnostics.marker_seen;
        tool_diag_.structured_call_count += parsed.diagnostics.structured_call_count;
        tool_diag_.schema_mismatch_arguments += parsed.diagnostics.schema_mismatch_arguments;
        if (!parsed.calls.empty()) {
            for (auto& c : parsed.calls) tool_calls_.push_back(std::move(c));
        } else {
            if (parsed.diagnostics.fallback_reason != ToolCallParseFallbackReason::None) {
                tool_diag_.fallback_reason = parsed.diagnostics.fallback_reason;
            }
            if (!tool_buf_.empty()) {
                (void)emit_channel_text(OutputChannel::Content, tool_buf_);
                flush_channel_holdback(OutputChannel::Content);
            }
        }
        tool_buf_.clear();
    } else if (block_kind_ == BlockKind::Reasoning) {
        if (!tail.empty()) (void)emit_channel_text(OutputChannel::Reasoning, tail);
        flush_channel_holdback(OutputChannel::Reasoning);
    } else {
        if (!tail.empty()) (void)emit_channel_text(OutputChannel::Content, tail);
        flush_channel_holdback(OutputChannel::Content);
    }
}

void OutputSession::force_enter_user_content() {
    finish_current_block();
    header_buf_.clear();
    phase_      = Phase::Body;
    block_kind_ = BlockKind::Content;
}

bool OutputSession::push_token(TokenId id) {
    if (stop_reason_ != FinishReason::None) return true;

    if (is_stop_token(id)) {
        if (raw_ && stop_.publish_stop_token) {
            const std::string piece = decoder_.push(id);
            if (!piece.empty()) publish_delta(OutputChannel::Content, piece);
        }
        stop_reason_ = FinishReason::StopToken;
        return true;
    }

    if (raw_) {
        const std::string piece = decoder_.push(id);
        return emit_channel_text(OutputChannel::Content, piece);
    }

    // Structured Muse Glimmer 1.5 recipient framing:
    if (id == dims::kEomToken) {
        finish_current_block();
        header_buf_.clear();
        phase_ = Phase::Header;
        return false;
    }

    if (phase_ == Phase::Header) {
        if (id == dims::kStartToken) {
            header_buf_.clear();
            return false;
        }
        if (id == dims::kMessageToken) {
            const std::string recipient = extract_recipient(header_buf_);
            header_buf_.clear();
            phase_ = Phase::Body;
            decoder_.reset();
            if (recipient == "self") {
                block_kind_ = BlockKind::Reasoning;
            } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
                block_kind_ = BlockKind::Content;
            } else {
                block_kind_ = BlockKind::ToolCall;
                tool_buf_.clear();
            }
            return false;
        }

        if (!tok_.is_special(id)) {
            header_buf_.append(tok_.token_bytes(id));
        }
        // Defensive fallback if the model emits plain text without recipient framing.
        if (header_buf_.size() > 256) {
            phase_      = Phase::Body;
            block_kind_ = BlockKind::Content;
            std::string fb = std::move(header_buf_);
            header_buf_.clear();
            return emit_channel_text(OutputChannel::Content, fb);
        }
        return false;
    }

    // Phase::Body
    const std::string piece = decoder_.push(id);
    if (block_kind_ == BlockKind::Reasoning) {
        ++reasoning_tokens_;
        return emit_channel_text(OutputChannel::Reasoning, piece);
    }
    if (block_kind_ == BlockKind::ToolCall) {
        tool_buf_.append(piece);
        return false;
    }

    // Even in Content blocks, handle fallback ATEM tool call if model forgot `to=<tool_name>`.
    return emit_channel_text(OutputChannel::Content, piece);
}

OutputSessionResult OutputSession::finish(FinishReason fallback_reason) {
    if (!raw_ && phase_ == Phase::Header && !header_buf_.empty()) {
        // Incomplete header without <|message|>: drop stray `to=...` preamble if nothing followed.
        if (header_buf_.find("to=") == std::string::npos) {
            (void)emit_channel_text(OutputChannel::Content, header_buf_);
        }
        header_buf_.clear();
    }
    finish_current_block();
    flush_channel_holdback(OutputChannel::Content);
    flush_channel_holdback(OutputChannel::Reasoning);

    // If no tool calls were parsed from dedicated tool blocks, check if content itself contains an ATEM block.
    if (!raw_ && tool_calls_.empty() && content_.find("<atem:function_calls>") != std::string::npos) {
        auto parsed = parse_atem_tool_calls(content_, schemas_, opts_.tool_name_max_length);
        if (!parsed.calls.empty()) {
            tool_diag_  = parsed.diagnostics;
            tool_calls_ = std::move(parsed.calls);
            const std::size_t open_p = content_.find("<atem:function_calls>");
            const std::size_t end_p  = content_.find("</atem:function_calls>", open_p);
            if (end_p != std::string::npos) {
                content_.erase(open_p, (end_p + 22) - open_p);
            }
        }
    }

    OutputSessionResult out{};
    out.content             = std::move(content_);
    out.reasoning           = std::move(reasoning_);
    out.tool_calls          = std::move(tool_calls_);
    out.tool_call_parse     = tool_diag_;
    out.reasoning_tokens    = reasoning_tokens_;
    out.finish_reason       = (stop_reason_ != FinishReason::None) ? stop_reason_ : fallback_reason;
    out.matched_stop_string = std::move(matched_stop_string_);
    return out;
}

} // namespace mengine::text
