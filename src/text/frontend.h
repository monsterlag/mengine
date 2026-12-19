#pragma once

// Text frontend: combines Muse Glimmer 1.5 Tokenizer + ChatTemplate + ToolSchemaMap.

#include "mengine/types.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <filesystem>
#include <vector>

namespace mengine::text {

struct PreparedText {
    PromptSummary summary;
    PromptPreparationStats stats;
    std::vector<TokenId> token_ids;
    ToolSchemaMap tool_schemas;
    bool allow_prefix_reuse = true;
};

class TextFrontend {
public:
    static TextFrontend load(const std::filesystem::path& model_dir,
                             const std::filesystem::path& chat_template_override = {});

    [[nodiscard]] PreparedText prepare(const PromptInput& input,
                                       const PreparationControl& control = {}) const;

    [[nodiscard]] PreparedText prepare_tokens(std::vector<TokenId> token_ids,
                                              bool allow_prefix_reuse = true) const;

    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;

    [[nodiscard]] const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    [[nodiscard]] const ChatTemplate& chat_template() const noexcept { return chat_template_; }

private:
    TextFrontend(Tokenizer tok, ChatTemplate tmpl)
        : tokenizer_(std::move(tok)), chat_template_(std::move(tmpl)) {}

    Tokenizer tokenizer_;
    ChatTemplate chat_template_;
};

} // namespace mengine::text
