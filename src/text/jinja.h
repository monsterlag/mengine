// Derived from qwengine:src/text/jinja.h (Apache-2.0). See NOTICE.
#pragma once

#include "text/byte_span.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mengine::text {

struct TemplateInputRegion {
    std::string pointer;
    std::uint32_t tag = 0;
};

struct TemplateOutputRegion {
    std::uint32_t tag = 0;
    std::size_t begin = 0;
    std::size_t end   = 0;
    std::optional<std::size_t> source_offset;
};

struct TemplateRenderOptions {
    std::time_t timestamp = std::time(nullptr);
    std::function<void()> checkpoint;
    std::span<const TemplateInputRegion> regions;
    std::span<const std::string> control_variables;
};

struct TemplateOutput {
    std::string text;
    std::vector<ByteSpan> literal_spans;
    std::vector<TemplateOutputRegion> regions;
};

class JinjaTemplate {
public:
    explicit JinjaTemplate(std::string source, std::string source_name);
    TemplateOutput render(const nlohmann::ordered_json& context,
                          const TemplateRenderOptions& options = {}) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace mengine::text
