#include "text/frontend.h"

#include <chrono>

namespace mengine::text {
namespace {

void check_control(const PreparationControl& control) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "request cancelled during preparation");
    }
    if (control.deadline != std::chrono::steady_clock::time_point{} &&
        std::chrono::steady_clock::now() > control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout, "request timed out during preparation");
    }
}

} // namespace

TextFrontend TextFrontend::load(const std::filesystem::path& model_dir,
                                const std::filesystem::path& chat_template_override) {
    return TextFrontend(Tokenizer::load(model_dir),
                        ChatTemplate::load(model_dir, chat_template_override));
}

PreparedText TextFrontend::prepare(const PromptInput& input,
                                   const PreparationControl& control) const {
    const auto t0 = std::chrono::steady_clock::now();
    auto cp       = [&]() { check_control(control); };
    cp();

    const TemplateOutput rendered = chat_template_.render(input, cp);
    const auto t1                 = std::chrono::steady_clock::now();

    std::vector<TokenId> ids =
        tokenizer_.encode(rendered.text, /*recognize_special=*/true, rendered.literal_spans, cp);
    const auto t2 = std::chrono::steady_clock::now();

    PreparedText out{};
    out.summary.starts_in_reasoning = false; // Muse Glimmer emits explicit `to=self` header
    out.summary.prompt_tokens       = static_cast<std::uint32_t>(ids.size());
    out.stats.render_seconds        = std::chrono::duration<double>(t1 - t0).count();
    out.stats.tokenize_seconds      = std::chrono::duration<double>(t2 - t1).count();
    out.stats.seconds               = std::chrono::duration<double>(t2 - t0).count();
    out.token_ids                   = std::move(ids);
    out.tool_schemas                = build_tool_schema_map(input.options.tool_jsons);
    out.allow_prefix_reuse          = true;
    return out;
}

PreparedText TextFrontend::prepare_tokens(std::vector<TokenId> token_ids,
                                          bool allow_prefix_reuse) const {
    PreparedText out{};
    out.summary.prompt_tokens = static_cast<std::uint32_t>(token_ids.size());
    out.token_ids             = std::move(token_ids);
    out.allow_prefix_reuse    = allow_prefix_reuse;
    return out;
}

std::vector<TokenId> TextFrontend::tokenize_text(std::string_view text) const {
    return tokenizer_.encode(text, /*recognize_special=*/false);
}

} // namespace mengine::text
