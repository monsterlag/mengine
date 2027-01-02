#include "text/frontend.h"

#include "core/model_dims.h"

#include <chrono>
#include <stdexcept>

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

// Deterministic negative token key for a visual patch token so KV prefix matching never aliases
// distinct images of the same dimensions, while multi-turn reuse of the same image hits 100%.
TokenId image_cache_key_token(std::uint64_t content_hash, std::int32_t grid_h, std::int32_t grid_w,
                              std::int32_t patch_idx) noexcept {
    std::uint64_t h = content_hash ^ (std::uint64_t(grid_h) << 48) ^ (std::uint64_t(grid_w) << 32) ^
                      (std::uint64_t(patch_idx) * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    // Set sign bit so result is strictly negative (never collides with non-negative TokenId >= 0).
    const std::uint32_t neg = static_cast<std::uint32_t>(h) | 0x80000000U;
    return static_cast<TokenId>(neg);
}

} // namespace

TextFrontend TextFrontend::load(const std::filesystem::path& model_dir,
                                const std::filesystem::path& chat_template_override) {
    return TextFrontend(Tokenizer::load(model_dir),
                        ChatTemplate::load(model_dir, chat_template_override));
}

PreparedText TextFrontend::prepare(const PromptInput& input,
                                   const PreparationControl& control, bool allow_vision) const {
    const auto t0 = std::chrono::steady_clock::now();
    auto cp       = [&]() { check_control(control); };
    cp();

    // Collect attached image URLs in message/part order before template rendering.
    std::vector<std::string_view> image_urls;
    for (const auto& m : input.messages) {
        for (const auto& p : m.parts) {
            if (p.kind == MessagePart::Kind::ImageUrl) {
                image_urls.push_back(p.image_url);
            }
        }
    }
    if (!image_urls.empty() && !allow_vision) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "vision encoder is disabled or unavailable in this checkpoint "
                           "(restart without --no-vision)");
    }

    const TemplateOutput rendered = chat_template_.render(input, cp);
    const auto t1                 = std::chrono::steady_clock::now();

    std::vector<TokenId> ids =
        tokenizer_.encode(rendered.text, /*recognize_special=*/true, rendered.literal_spans, cp);

    PreparedText out{};
    std::vector<TokenId> cache_keys;
    std::uint32_t total_image_tokens = 0;

    if (!image_urls.empty()) {
        std::vector<ProcessedImage> images;
        images.reserve(image_urls.size());
        for (std::string_view url : image_urls) {
            cp();
            try {
                images.push_back(process_image_url(url));
            } catch (const RequestError&) {
                throw;
            } catch (const std::exception& e) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string("invalid image input: ") + e.what());
            }
        }

        std::size_t extra_tokens = 0;
        for (const auto& img : images) {
            // Each placeholder <|patch|> expands to <|image_start|> + N*<|patch|> + <|image_end|>.
            extra_tokens += static_cast<std::size_t>(img.num_image_tokens()) + 1U;
        }
        std::vector<TokenId> expanded;
        expanded.reserve(ids.size() + extra_tokens);
        cache_keys.reserve(ids.size() + extra_tokens);
        out.image_spans.reserve(images.size());

        std::size_t img_idx = 0;
        for (const TokenId id : ids) {
            if (id == dims::kImageToken) {
                if (img_idx >= images.size()) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "template emitted more image placeholders than attached images");
                }
                ProcessedImage& img     = images[img_idx++];
                const std::int32_t ntok = img.num_image_tokens();
                expanded.push_back(dims::kImageStartToken);
                cache_keys.push_back(dims::kImageStartToken);
                const std::int32_t span_off = static_cast<std::int32_t>(expanded.size());
                for (std::int32_t j = 0; j < ntok; ++j) {
                    expanded.push_back(dims::kImageToken);
                    cache_keys.push_back(
                        image_cache_key_token(img.content_hash, img.grid_h, img.grid_w, j));
                }
                expanded.push_back(dims::kImageEndToken);
                cache_keys.push_back(dims::kImageEndToken);
                total_image_tokens += static_cast<std::uint32_t>(ntok);
                out.image_spans.push_back(
                    PreparedImageSpan{span_off, ntok, std::move(img)});
            } else {
                expanded.push_back(id);
                cache_keys.push_back(id);
            }
        }
        if (img_idx != images.size()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "attached image count does not match template image placeholders");
        }
        ids = std::move(expanded);
    } else {
        cache_keys = ids;
    }

    const auto t2 = std::chrono::steady_clock::now();

    out.summary.starts_in_reasoning = false; // Muse Glimmer emits explicit `to=self` header
    out.summary.prompt_tokens       = static_cast<std::uint32_t>(ids.size());
    out.summary.image_count         = static_cast<std::uint32_t>(out.image_spans.size());
    out.summary.image_tokens        = total_image_tokens;
    out.stats.render_seconds        = std::chrono::duration<double>(t1 - t0).count();
    out.stats.tokenize_seconds      = std::chrono::duration<double>(t2 - t1).count();
    out.stats.seconds               = std::chrono::duration<double>(t2 - t0).count();
    out.token_ids                   = std::move(ids);
    out.cache_key_ids               = std::move(cache_keys);
    out.tool_schemas                = build_tool_schema_map(input.options.tool_jsons);
    out.allow_prefix_reuse          = true;
    return out;
}

std::uint32_t TextFrontend::count_tokens(const PromptInput& input,
                                         const PreparationControl& control,
                                         bool allow_vision) const {
    auto cp = [&]() { check_control(control); };
    cp();

    std::vector<std::string_view> image_urls;
    for (const auto& m : input.messages) {
        for (const auto& p : m.parts) {
            if (p.kind == MessagePart::Kind::ImageUrl) {
                image_urls.push_back(p.image_url);
            }
        }
    }
    if (!image_urls.empty() && !allow_vision) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "vision encoder is disabled or unavailable in this checkpoint "
                           "(restart without --no-vision)");
    }

    const TemplateOutput rendered  = chat_template_.render(input, cp);
    const std::vector<TokenId> ids =
        tokenizer_.encode(rendered.text, /*recognize_special=*/true, rendered.literal_spans, cp);

    if (image_urls.empty()) {
        return static_cast<std::uint32_t>(ids.size());
    }

    std::size_t placeholders = 0;
    for (const TokenId id : ids) {
        if (id == dims::kImageToken) ++placeholders;
    }
    if (placeholders != image_urls.size()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           placeholders > image_urls.size()
                               ? "template emitted more image placeholders than attached images"
                               : "attached image count does not match template image placeholders");
    }

    // Each placeholder <|patch|> expands to <|image_start|> + N*<|patch|> + <|image_end|> (+N+1 net).
    std::size_t total = ids.size();
    for (std::string_view url : image_urls) {
        cp();
        try {
            const std::int32_t ntok = count_image_tokens_url(url);
            total += static_cast<std::size_t>(ntok) + 1U;
        } catch (const RequestError&) {
            throw;
        } catch (const std::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("invalid image input: ") + e.what());
        }
    }
    return static_cast<std::uint32_t>(total);
}

PreparedText TextFrontend::prepare_tokens(std::vector<TokenId> token_ids,
                                          bool allow_prefix_reuse) const {
    PreparedText out{};
    out.summary.prompt_tokens = static_cast<std::uint32_t>(token_ids.size());
    out.cache_key_ids         = token_ids;
    out.token_ids             = std::move(token_ids);
    out.allow_prefix_reuse    = allow_prefix_reuse;
    return out;
}

std::vector<TokenId> TextFrontend::tokenize_text(std::string_view text) const {
    return tokenizer_.encode(text, /*recognize_special=*/false);
}

} // namespace mengine::text
