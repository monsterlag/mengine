#pragma once

// Muse Glimmer 1.5 chat template renderer (backed by vendored llama-jinja).

#include "mengine/types.h"
#include "text/jinja.h"

#include <filesystem>
#include <functional>
#include <string>

namespace mengine::text {

class ChatTemplate {
public:
    static ChatTemplate load(const std::filesystem::path& model_dir,
                             const std::filesystem::path& override_path = {});

    [[nodiscard]] TemplateOutput render(const PromptInput& input,
                                        const std::function<void()>& checkpoint = {}) const;

private:
    explicit ChatTemplate(JinjaTemplate tmpl) : template_(std::move(tmpl)) {}
    JinjaTemplate template_;
};

} // namespace mengine::text
