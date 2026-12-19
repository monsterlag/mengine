// Derived from qwengine:src/text/unicode.h (Apache-2.0). See NOTICE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mengine::text::unicode_internal {

struct CodepointSpan {
    std::int32_t value = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
};

std::string normalize_nfc(std::string_view text);
CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context);
std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);

bool is_letter(std::int32_t codepoint) noexcept;
bool is_lower_letter(std::int32_t codepoint) noexcept;
bool is_upper_or_title_letter(std::int32_t codepoint) noexcept;
bool is_mod_or_other_letter(std::int32_t codepoint) noexcept;
bool is_mark(std::int32_t codepoint) noexcept;
bool is_number(std::int32_t codepoint) noexcept;
bool is_whitespace(std::int32_t codepoint) noexcept;

} // namespace mengine::text::unicode_internal

namespace ninfer::text {
namespace unicode_internal = ::mengine::text::unicode_internal;
} // namespace ninfer::text
