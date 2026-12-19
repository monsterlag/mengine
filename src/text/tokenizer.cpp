#include "text/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mengine::text {
namespace {

using unicode_internal::CodepointSpan;
using unicode_internal::is_letter;
using unicode_internal::is_lower_letter;
using unicode_internal::is_mark;
using unicode_internal::is_mod_or_other_letter;
using unicode_internal::is_number;
using unicode_internal::is_upper_or_title_letter;
using unicode_internal::is_whitespace;

// GPT-2 ByteLevel byte <-> Unicode codepoint table (used by HuggingFace ByteLevel BPE).
struct ByteLevelTables {
    std::array<std::int32_t, 256> byte_to_cp{};
    std::unordered_map<std::int32_t, std::uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;

        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const std::int32_t cp = direct[b] ? b : (256 + extra++);
            byte_to_cp[b]         = cp;
            cp_to_byte[cp]        = static_cast<std::uint8_t>(b);
        }
    }
};

const ByteLevelTables& byte_level_tables() {
    static const ByteLevelTables t;
    return t;
}

// Converts a ByteLevel UTF-8 token string from tokenizer.json directly into raw bytes!
// Working in raw bytes means zero UTF-8 re-encoding during encode() and O(1) decode!
std::string decode_bytelevel_token(std::string_view token_utf8) {
    const auto& tbl = byte_level_tables();
    auto cps        = unicode_internal::utf8_codepoints(token_utf8, "tokenizer vocab token");
    std::string raw;
    raw.reserve(cps.size());
    for (const auto& cp : cps) {
        auto it = tbl.cp_to_byte.find(cp.value);
        if (it == tbl.cp_to_byte.end()) {
            throw std::runtime_error("non-ByteLevel codepoint in tokenizer.json BPE vocab");
        }
        raw.push_back(static_cast<char>(it->second));
    }
    return raw;
}

// ------------------------------------------------------------------ Exact o200k_base Pre-Tokenizer
// Pattern:
//   1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   3: \p{N}{1,3}
//   4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5: \s*[\r\n]+
//   6: \s+(?!\S)
//   7: \s+

inline bool is_U(std::int32_t cp) noexcept {
    return is_upper_or_title_letter(cp) || is_mod_or_other_letter(cp) || is_mark(cp);
}
inline bool is_l(std::int32_t cp) noexcept {
    return is_lower_letter(cp) || is_mod_or_other_letter(cp) || is_mark(cp);
}
inline bool is_word_prefix(std::int32_t cp) noexcept {
    return cp != '\r' && cp != '\n' && !is_letter(cp) && !is_number(cp);
}

inline std::int32_t ascii_lower(std::int32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
}

// Matches (?i:'s|'t|'re|'ve|'m|'ll|'d) at cps[pos], returns new index (or pos if no match).
std::size_t match_contraction(const std::vector<CodepointSpan>& cps, std::size_t pos) noexcept {
    const std::size_t n = cps.size();
    if (pos + 1 >= n || cps[pos].value != '\'') return pos;
    const std::int32_t c1 = ascii_lower(cps[pos + 1].value);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
    if (pos + 2 < n) {
        const std::int32_t c2 = ascii_lower(cps[pos + 2].value);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return pos + 3;
        }
    }
    return pos;
}

// Greedy U* l+ starting at `start`; returns end > start or 0 if no match.
std::size_t match_Ustar_lplus(const std::vector<CodepointSpan>& cps, std::size_t start) noexcept {
    const std::size_t n = cps.size();
    std::size_t j       = start;
    while (j < n && is_U(cps[j].value)) ++j;
    if (j < n && is_l(cps[j].value)) {
        // Must be LL since LM/LO/M were already consumed by U*. Consume all remaining l chars.
        while (j < n && is_l(cps[j].value)) ++j;
        return j;
    }
    // Backtrack over U* to find the rightmost char that also belongs to l (LM/LO/M).
    for (std::size_t k = j; k > start; --k) {
        if (is_l(cps[k - 1].value)) {
            return k;
        }
    }
    return 0;
}

// Greedy U+ l* starting at `start`; returns end > start or 0 if no match.
std::size_t match_Uplus_lstar(const std::vector<CodepointSpan>& cps, std::size_t start) noexcept {
    const std::size_t n = cps.size();
    if (start >= n || !is_U(cps[start].value)) return 0;
    std::size_t j = start + 1;
    while (j < n && is_U(cps[j].value)) ++j;
    while (j < n && is_l(cps[j].value)) ++j;
    return j;
}

std::size_t next_o200k_piece(const std::vector<CodepointSpan>& cps, std::size_t i) noexcept {
    const std::size_t n = cps.size();
    const std::int32_t c0 = cps[i].value;

    // Alt 1: [^\r\n\p{L}\p{N}]? U* l+ C?
    if (is_word_prefix(c0) && i + 1 < n) {
        if (const std::size_t e = match_Ustar_lplus(cps, i + 1); e > 0) {
            return match_contraction(cps, e);
        }
    }
    if (const std::size_t e = match_Ustar_lplus(cps, i); e > 0) {
        return match_contraction(cps, e);
    }

    // Alt 2: [^\r\n\p{L}\p{N}]? U+ l* C?
    if (is_word_prefix(c0) && i + 1 < n) {
        if (const std::size_t e = match_Uplus_lstar(cps, i + 1); e > 0) {
            return match_contraction(cps, e);
        }
    }
    if (const std::size_t e = match_Uplus_lstar(cps, i); e > 0) {
        return match_contraction(cps, e);
    }

    // Alt 3: \p{N}{1,3}
    if (is_number(c0)) {
        std::size_t j = i + 1;
        while (j < n && j < i + 3 && is_number(cps[j].value)) ++j;
        return j;
    }

    // Alt 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
    {
        std::size_t start = i;
        if (c0 == ' ' && i + 1 < n) {
            const std::int32_t c1 = cps[i + 1].value;
            if (!is_whitespace(c1) && !is_letter(c1) && !is_number(c1)) {
                start = i + 1;
            }
        }
        const std::int32_t cs = cps[start].value;
        if (!is_whitespace(cs) && !is_letter(cs) && !is_number(cs)) {
            std::size_t j = start + 1;
            while (j < n) {
                const std::int32_t cj = cps[j].value;
                if (is_whitespace(cj) || is_letter(cj) || is_number(cj)) break;
                ++j;
            }
            while (j < n && (cps[j].value == '\r' || cps[j].value == '\n' || cps[j].value == '/')) {
                ++j;
            }
            return j;
        }
    }

    // Alt 5: \s*[\r\n]+
    if (is_whitespace(c0)) {
        std::size_t j        = i;
        std::size_t last_eol = 0;
        while (j < n && is_whitespace(cps[j].value)) {
            if (cps[j].value == '\r' || cps[j].value == '\n') {
                last_eol = j + 1;
            }
            ++j;
        }
        if (last_eol > i) {
            return last_eol;
        }
        // Alt 6: \s+(?!\S)
        if (j == n) return n;
        if (j - 1 > i) return j - 1;
        // Alt 7: \s+ (single whitespace before \S)
        return j;
    }

    return i + 1;
}

std::size_t utf8_valid_prefix_len(std::string_view s) noexcept {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        std::size_t need = 0;
        if (b0 < 0x80) {
            need = 1;
        } else if ((b0 & 0xE0) == 0xC0) {
            need = 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            need = 3;
        } else if ((b0 & 0xF8) == 0xF0) {
            need = 4;
        } else {
            // Invalid lead byte: emit up to and including it so decoder never stalls.
            ++i;
            continue;
        }
        if (i + need > n) {
            // Incomplete multibyte sequence at tail — wait for more bytes.
            break;
        }
        bool ok = true;
        for (std::size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                ok = false;
                break;
            }
        }
        i += ok ? need : 1;
    }
    return i;
}

} // namespace

Tokenizer Tokenizer::load(const std::filesystem::path& model_dir) {
    const auto path = model_dir / "tokenizer.json";
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open tokenizer.json: " + path.string());
    }
    const nlohmann::json j = nlohmann::json::parse(in);
    const auto& model      = j.at("model");
    if (model.value("type", std::string{}) != "BPE") {
        throw std::runtime_error("unsupported tokenizer model type (expected BPE)");
    }

    Tokenizer tok;
    tok.ignore_merges_ = model.value("ignore_merges", true);
    tok.special_trie_.emplace_back(); // root node 0

    // 1. Determine max token ID across base vocab + added_tokens.
    std::int32_t max_id = -1;
    const auto& vocab   = model.at("vocab");
    for (const auto& [k, v] : vocab.items()) {
        max_id = std::max(max_id, v.get<std::int32_t>());
    }
    if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& at : j["added_tokens"]) {
            max_id = std::max(max_id, at.at("id").get<std::int32_t>());
        }
    }
    if (max_id < 0) throw std::runtime_error("empty tokenizer vocabulary");

    const std::size_t n_vocab = static_cast<std::size_t>(max_id + 1);
    tok.id_to_bytes_.resize(n_vocab);
    tok.is_special_.assign(n_vocab, 0);
    tok.vocab_bytes_.reserve(n_vocab * 2);

    // 2. Populate base BPE vocabulary (converting GPT-2 ByteLevel Unicode -> exact raw bytes).
    for (const auto& [k, v] : vocab.items()) {
        const TokenId id = v.get<TokenId>();
        std::string raw  = decode_bytelevel_token(k);
        tok.vocab_bytes_.emplace(raw, id);
        tok.id_to_bytes_[std::size_t(id)] = std::move(raw);
    }

    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        auto it = tok.vocab_bytes_.find(s);
        if (it == tok.vocab_bytes_.end()) {
            throw std::runtime_error("missing single-byte token in tokenizer vocab");
        }
        tok.byte_token_ids_[b] = it->second;
    }

    // 3. Populate BPE merge table (supports both ["a", "b"] array format and "a b" string format).
    const auto& merges = model.at("merges");
    tok.merges_.reserve(merges.size() * 2);
    std::uint32_t rank = 0;
    for (const auto& entry : merges) {
        std::string a_u8, b_u8;
        if (entry.is_array() && entry.size() == 2) {
            a_u8 = entry[0].get<std::string>();
            b_u8 = entry[1].get<std::string>();
        } else if (entry.is_string()) {
            const std::string s = entry.get<std::string>();
            const auto sp       = s.find(' ');
            if (sp == std::string::npos) continue;
            a_u8 = s.substr(0, sp);
            b_u8 = s.substr(sp + 1);
        } else {
            continue;
        }
        const std::string a = decode_bytelevel_token(a_u8);
        const std::string b = decode_bytelevel_token(b_u8);
        const auto ita      = tok.vocab_bytes_.find(a);
        const auto itb      = tok.vocab_bytes_.find(b);
        if (ita == tok.vocab_bytes_.end() || itb == tok.vocab_bytes_.end()) {
            ++rank;
            continue;
        }
        std::string merged = a;
        merged += b;
        const auto itm = tok.vocab_bytes_.find(merged);
        if (itm != tok.vocab_bytes_.end()) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(ita->second)) << 32) |
                static_cast<std::uint32_t>(itb->second);
            tok.merges_.emplace(key, MergeResult{rank, itm->second});
        }
        ++rank;
    }

    // 4. Populate added/special tokens & build Trie for O(L) leftmost-longest matching.
    if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& at : j["added_tokens"]) {
            const TokenId id          = at.at("id").get<TokenId>();
            const std::string content = at.at("content").get<std::string>();
            const bool special        = at.value("special", true);
            tok.id_to_bytes_[std::size_t(id)] = content;
            tok.is_special_[std::size_t(id)]  = special ? 1 : 0;
            tok.special_to_id_.emplace(content, id);

            if (!content.empty()) {
                tok.special_first_byte_[static_cast<unsigned char>(content[0])] = true;
                std::uint32_t node = 0;
                for (char ch : content) {
                    const unsigned char uc = static_cast<unsigned char>(ch);
                    auto it                = tok.special_trie_[node].next.find(uc);
                    if (it == tok.special_trie_[node].next.end()) {
                        const std::uint32_t next_id =
                            static_cast<std::uint32_t>(tok.special_trie_.size());
                        tok.special_trie_[node].next.emplace(uc, next_id);
                        tok.special_trie_.emplace_back();
                        node = next_id;
                    } else {
                        node = it->second;
                    }
                }
                tok.special_trie_[node].token_id = id;
            }
        }
    }

    return tok;
}

void Tokenizer::encode_ordinary_piece(std::string_view piece, std::vector<TokenId>& out) const {
    if (piece.empty()) return;

    // ignore_merges = true (Muse Glimmer 1.5 tokenizer.json): exact vocab match short-circuits BPE!
    if (ignore_merges_) {
        auto it = vocab_bytes_.find(piece);
        if (it != vocab_bytes_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    if (piece.size() == 1) {
        out.push_back(byte_token_ids_[static_cast<unsigned char>(piece[0])]);
        return;
    }

    // Standard BPE over symbol IDs (doubly-linked list over small vector; pieces are almost always < 32 bytes).
    struct Sym {
        TokenId id = -1;
        int prev   = -1;
        int next   = -1;
    };
    const int n = static_cast<int>(piece.size());
    std::vector<Sym> syms(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        syms[std::size_t(i)] = Sym{byte_token_ids_[static_cast<unsigned char>(piece[std::size_t(i)])],
                                   i - 1, (i + 1 < n) ? (i + 1) : -1};
    }

    while (true) {
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        int best_pos            = -1;
        TokenId best_merged     = -1;

        for (int i = 0; i >= 0; i = syms[std::size_t(i)].next) {
            const int nxt = syms[std::size_t(i)].next;
            if (nxt < 0) break;
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(syms[std::size_t(i)].id))
                 << 32) |
                static_cast<std::uint32_t>(syms[std::size_t(nxt)].id);
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank   = it->second.rank;
                best_pos    = i;
                best_merged = it->second.merged_id;
            }
        }
        if (best_pos < 0) break;

        // Merge all non-overlapping adjacent occurrences of the winning pair left-to-right (exact HF BPE).
        const TokenId left_id  = syms[std::size_t(best_pos)].id;
        const TokenId right_id = syms[std::size_t(syms[std::size_t(best_pos)].next)].id;
        for (int i = best_pos; i >= 0; i = syms[std::size_t(i)].next) {
            const int nxt = syms[std::size_t(i)].next;
            if (nxt < 0) break;
            if (syms[std::size_t(i)].id == left_id && syms[std::size_t(nxt)].id == right_id) {
                syms[std::size_t(i)].id = best_merged;
                const int nn            = syms[std::size_t(nxt)].next;
                syms[std::size_t(i)].next = nn;
                if (nn >= 0) syms[std::size_t(nn)].prev = i;
            }
        }
    }

    for (int i = 0; i >= 0; i = syms[std::size_t(i)].next) {
        out.push_back(syms[std::size_t(i)].id);
    }
}

void Tokenizer::encode_ordinary_span(std::string_view text, std::vector<TokenId>& out,
                                     const std::function<void()>& checkpoint) const {
    if (text.empty()) return;
    // Note: Muse Glimmer 1.5 tokenizer.json has normalizer: null (NO NFC!).
    const auto cps = unicode_internal::utf8_codepoints(text, "tokenizer input");
    std::size_t i  = 0;
    std::size_t steps = 0;
    while (i < cps.size()) {
        if (checkpoint && ((++steps & 1023) == 0)) checkpoint();
        const std::size_t j         = next_o200k_piece(cps, i);
        const std::size_t byte_beg  = cps[i].offset;
        const std::size_t byte_end  = (j < cps.size()) ? cps[j].offset : text.size();
        encode_ordinary_piece(text.substr(byte_beg, byte_end - byte_beg), out);
        i = j;
    }
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, bool recognize_special,
                                       std::span<const ByteSpan> literal_spans,
                                       const std::function<void()>& checkpoint) const {
    std::vector<TokenId> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 8);

    if (!recognize_special || special_trie_.size() <= 1) {
        encode_ordinary_span(text, out, checkpoint);
        return out;
    }

    std::size_t pos   = 0;
    std::size_t plain = 0;
    while (pos < text.size()) {
        const unsigned char b = static_cast<unsigned char>(text[pos]);
        if (special_first_byte_[b]) {
            std::uint32_t node    = 0;
            TokenId best_id       = -1;
            std::size_t best_end  = 0;
            std::size_t scan      = pos;
            while (scan < text.size()) {
                auto it = special_trie_[node].next.find(static_cast<unsigned char>(text[scan]));
                if (it == special_trie_[node].next.end()) break;
                node = it->second;
                ++scan;
                if (special_trie_[node].token_id >= 0) {
                    best_id  = special_trie_[node].token_id;
                    best_end = scan;
                }
            }
            if (best_id >= 0 && !overlaps(literal_spans, pos, best_end)) {
                if (pos > plain) {
                    encode_ordinary_span(text.substr(plain, pos - plain), out, checkpoint);
                }
                out.push_back(best_id);
                pos   = best_end;
                plain = pos;
                continue;
            }
        }
        ++pos;
    }
    if (text.size() > plain) {
        encode_ordinary_span(text.substr(plain), out, checkpoint);
    }
    return out;
}

std::string Tokenizer::decode(std::span<const TokenId> tokens, bool skip_special_tokens) const {
    std::string out;
    out.reserve(tokens.size() * 4);
    for (TokenId id : tokens) {
        if (id < 0 || std::size_t(id) >= id_to_bytes_.size()) continue;
        if (skip_special_tokens && is_special_[std::size_t(id)]) continue;
        out.append(id_to_bytes_[std::size_t(id)]);
    }
    return out;
}

std::string_view Tokenizer::token_bytes(TokenId id) const noexcept {
    if (id < 0 || std::size_t(id) >= id_to_bytes_.size()) return {};
    return id_to_bytes_[std::size_t(id)];
}

bool Tokenizer::is_special(TokenId id) const noexcept {
    if (id < 0 || std::size_t(id) >= is_special_.size()) return false;
    return is_special_[std::size_t(id)] != 0;
}

std::optional<TokenId> Tokenizer::special_token_id(std::string_view text) const noexcept {
    auto it = special_to_id_.find(text);
    if (it == special_to_id_.end()) return std::nullopt;
    return it->second;
}

std::string Tokenizer::StreamDecoder::push(TokenId id) {
    if (skip_special_ && tok_.is_special(id)) {
        return flush();
    }
    pending_.append(tok_.token_bytes(id));
    const std::size_t ok = utf8_valid_prefix_len(pending_);
    if (ok == 0) return {};
    std::string emit = pending_.substr(0, ok);
    pending_.erase(0, ok);
    return emit;
}

std::string Tokenizer::StreamDecoder::flush() {
    std::string emit = std::move(pending_);
    pending_.clear();
    return emit;
}

} // namespace mengine::text
