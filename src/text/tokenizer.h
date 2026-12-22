#pragma once

// Exact Muse Glimmer 1.5 o200k_base BPE tokenizer loaded directly from tokenizer.json:
//   - normalizer: null (NO NFC!)
//   - pre_tokenizer: exact 7-branch o200k_base Unicode splitter + GPT-2 ByteLevel
//   - BPE: 200,000 base vocab + 439,802 merges (array pairs), ignore_merges = true
//   - added_tokens: 2,048 special tokens (IDs 200000..202047) with literal_spans protection
//   - streaming UTF-8 incremental decoder with exact incomplete-sequence buffering

#include "mengine/types.h"
#include "text/byte_span.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mengine::text {

class Tokenizer {
public:
    static Tokenizer load(const std::filesystem::path& model_dir);

    // Encodes text into token IDs (does NOT prepend BOS automatically; chat_template emits BOS).
    // `literal_spans`: byte ranges in `text` that must NOT be split into special/added tokens.
    [[nodiscard]] std::vector<TokenId>
    encode(std::string_view text, bool recognize_special = true,
           std::span<const ByteSpan> literal_spans = {},
           const std::function<void()>& checkpoint = {}) const;

    // Decodes token IDs into UTF-8 text.
    [[nodiscard]] std::string decode(std::span<const TokenId> tokens,
                                     bool skip_special_tokens = false) const;

    // Returns the raw bytes for a single token (or special token string if special).
    [[nodiscard]] std::string_view token_bytes(TokenId id) const noexcept;
    [[nodiscard]] bool is_special(TokenId id) const noexcept;
    [[nodiscard]] std::optional<TokenId> special_token_id(std::string_view text) const noexcept;
    [[nodiscard]] std::int32_t vocab_size() const noexcept {
        return static_cast<std::int32_t>(id_to_bytes_.size());
    }

    // Streaming UTF-8 decoder: buffers incomplete multibyte sequences until valid UTF-8 completes.
    class StreamDecoder {
    public:
        explicit StreamDecoder(const Tokenizer& tok, bool skip_special = true)
            : tok_(tok), skip_special_(skip_special) {}

        std::string push(TokenId id);
        std::string flush();
        void reset() { pending_.clear(); }

    private:
        const Tokenizer& tok_;
        bool skip_special_ = true;
        std::string pending_;
    };

private:
    struct StringHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    struct TrieNode {
        std::unordered_map<unsigned char, std::uint32_t> next;
        TokenId token_id = -1;
    };

    void encode_ordinary_piece(std::string_view piece, std::vector<TokenId>& out) const;
    void encode_ordinary_span(std::string_view text, std::vector<TokenId>& out,
                              const std::function<void()>& checkpoint) const;

    bool ignore_merges_ = true;
    std::vector<std::string> id_to_bytes_;
    std::vector<std::uint8_t> is_special_;
    std::unordered_map<std::string, TokenId, StringHash, std::equal_to<>> vocab_bytes_;
    std::unordered_map<std::string, TokenId, StringHash, std::equal_to<>> special_to_id_;
    // Merge rank keyed by (uint64_t(left_id) << 32) | uint32_t(right_id) -> {rank, merged_id}
    struct MergeResult {
        std::uint32_t rank = 0;
        TokenId merged_id  = -1;
    };
    std::unordered_map<std::uint64_t, MergeResult> merges_;
    std::vector<TrieNode> special_trie_;
    std::array<bool, 256> special_first_byte_{};
    TokenId byte_token_ids_[256]{};
};

} // namespace mengine::text
