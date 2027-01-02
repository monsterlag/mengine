#pragma once

// Text frontend: combines Muse Glimmer 1.5 Tokenizer + ChatTemplate + ToolSchemaMap.

#include "mengine/types.h"
#include "text/chat_template.h"
#include "text/image_processor.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace mengine::text {

struct PreparedImageSpan {
    std::int32_t token_offset = 0; // index of first <|patch|> token in token_ids
    std::int32_t num_tokens   = 0; // (grid_h / 2) * (grid_w / 2)
    ProcessedImage image;
};

struct PreparedText {
    PromptSummary summary;
    PromptPreparationStats stats;
    std::vector<TokenId> token_ids;
    // Vision-safe prefix-cache sequence: identical to token_ids except <|patch|> positions hold
    // deterministic negative hashes of (image content_hash, grid_h, grid_w, patch_index) so
    // different images of identical size never collide on KV prefix reuse.
    std::vector<TokenId> cache_key_ids;
    std::vector<PreparedImageSpan> image_spans;
    ToolSchemaMap tool_schemas;
    bool allow_prefix_reuse = true;
};

class TextFrontend {
public:
    static TextFrontend load(const std::filesystem::path& model_dir,
                             const std::filesystem::path& chat_template_override = {});

    [[nodiscard]] PreparedText prepare(const PromptInput& input,
                                       const PreparationControl& control = {},
                                       bool allow_vision                 = true) const;

    // Lightweight token count: inspects image headers without full pixel decode or patchification.
    [[nodiscard]] std::uint32_t count_tokens(const PromptInput& input,
                                             const PreparationControl& control = {},
                                             bool allow_vision                 = true) const;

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
