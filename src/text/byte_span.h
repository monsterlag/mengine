// Derived from qwengine:src/text/byte_span.h (Apache-2.0). See NOTICE.
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

namespace mengine::text {

struct ByteSpan {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

inline bool overlaps(std::span<const ByteSpan> spans, std::size_t begin, std::size_t end) {
    const auto it =
        std::lower_bound(spans.begin(), spans.end(), begin,
                         [](ByteSpan span, std::size_t pos) { return span.end <= pos; });
    return begin < end && it != spans.end() && it->begin < end;
}

} // namespace mengine::text
