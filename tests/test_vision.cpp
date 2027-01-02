// Unit tests for Muse Glimmer 1.5 native vision preprocessing, token expansion, vision-safe
// prefix cache keys, and optional live GPU VisionEncoder parity dump.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "model/config.h"
#include "model/vision_encoder.h"
#include "text/frontend.h"
#include "text/image_processor.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++g_failures;
    }
}

float bf16_to_float(std::uint16_t bits) {
    std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f         = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Writes a minimal uncompressed 24-bit BMP image in memory (RGB -> BGR bottom-up).
std::vector<std::uint8_t> make_bmp(int width, int height,
                                   std::uint8_t r0, std::uint8_t g0, std::uint8_t b0,
                                   bool gradient = false) {
    const int row_bytes   = ((width * 3 + 3) / 4) * 4;
    const int pixel_bytes = row_bytes * height;
    const int file_size   = 54 + pixel_bytes;
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(file_size), 0);

    auto put16 = [&](int off, std::uint16_t v) {
        buf[std::size_t(off)]     = static_cast<std::uint8_t>(v & 0xFF);
        buf[std::size_t(off + 1)] = static_cast<std::uint8_t>((v >> 8) & 0xFF);
    };
    auto put32 = [&](int off, std::uint32_t v) {
        buf[std::size_t(off)]     = static_cast<std::uint8_t>(v & 0xFF);
        buf[std::size_t(off + 1)] = static_cast<std::uint8_t>((v >> 8) & 0xFF);
        buf[std::size_t(off + 2)] = static_cast<std::uint8_t>((v >> 16) & 0xFF);
        buf[std::size_t(off + 3)] = static_cast<std::uint8_t>((v >> 24) & 0xFF);
    };

    buf[0] = 'B';
    buf[1] = 'M';
    put32(2, static_cast<std::uint32_t>(file_size));
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<std::uint32_t>(width));
    put32(22, static_cast<std::uint32_t>(height));
    put16(26, 1);
    put16(28, 24);
    put32(34, static_cast<std::uint32_t>(pixel_bytes));

    for (int y = 0; y < height; ++y) {
        const int bmp_y = height - 1 - y;
        for (int x = 0; x < width; ++x) {
            std::uint8_t r = r0, g = g0, b = b0;
            if (gradient) {
                r = static_cast<std::uint8_t>((x * 255) / std::max(1, width - 1));
                g = static_cast<std::uint8_t>((y * 255) / std::max(1, height - 1));
                b = static_cast<std::uint8_t>(((x + y) * 127) / std::max(1, width + height - 2));
            }
            const int off            = 54 + bmp_y * row_bytes + x * 3;
            buf[std::size_t(off)]     = b;
            buf[std::size_t(off + 1)] = g;
            buf[std::size_t(off + 2)] = r;
        }
    }
    return buf;
}

std::string to_base64_data_uri(const std::vector<std::uint8_t>& data) {
    static constexpr char kAlpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out = "data:image/bmp;base64,";
    std::size_t i   = 0;
    while (i + 3 <= data.size()) {
        const std::uint32_t v = (std::uint32_t(data[i]) << 16) |
                                (std::uint32_t(data[i + 1]) << 8) | std::uint32_t(data[i + 2]);
        out.push_back(kAlpha[(v >> 18) & 63]);
        out.push_back(kAlpha[(v >> 12) & 63]);
        out.push_back(kAlpha[(v >> 6) & 63]);
        out.push_back(kAlpha[v & 63]);
        i += 3;
    }
    if (i < data.size()) {
        const std::uint32_t b0 = data[i];
        const std::uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0;
        const std::uint32_t v  = (b0 << 16) | (b1 << 8);
        out.push_back(kAlpha[(v >> 18) & 63]);
        out.push_back(kAlpha[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kAlpha[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

void test_smart_resize() {
    using mengine::text::smart_resize;

    // Exact multiple of 28
    auto d1 = smart_resize(280, 280);
    check(d1.height == 280 && d1.width == 280, "smart_resize 280x280");

    // Small image -> clamped to at least 28x28
    auto d2 = smart_resize(10, 10);
    check(d2.height == 28 && d2.width == 28, "smart_resize 10x10 -> 28x28");

    // Non-square 480x640 (aspect ratio 0.75) -> 17*28=476, 23*28=644 (17/23=0.739 vs 18/24=0.75!)
    // Wait: ideal_h = 480/28 = 17.1428, ideal_w = 640/28 = 22.8571 -> cands {17,18}x{22,23}:
    // 17/22=0.7727 (err 0.0227), 17/23=0.7391 (err 0.0109), 18/22=0.818, 18/23=0.7826 -> 17x23 = 476x644!
    auto d3 = smart_resize(480, 640);
    check(d3.height == 476 && d3.width == 644, "smart_resize 480x640 -> 476x644");

    // Huge 4000x3000 -> must satisfy (h/28)*(w/28) <= 4096
    auto d4 = smart_resize(3000, 4000);
    check((d4.height % 28) == 0 && (d4.width % 28) == 0, "smart_resize 3000x4000 multiple of 28");
    check((d4.height / 28) * (d4.width / 28) <= 4096, "smart_resize 3000x4000 <= 4096 tokens");
    check((d4.height / 28) * (d4.width / 28) >= 3900, "smart_resize 3000x4000 uses budget");

    // Very wide 200x3000
    auto d5 = smart_resize(200, 3000);
    check((d5.height % 28) == 0 && (d5.width % 28) == 0, "smart_resize 200x3000 multiple of 28");
    check((d5.height / 28) * (d5.width / 28) <= 4096, "smart_resize 200x3000 <= 4096 tokens");
}

void test_patchify_layout() {
    // Solid color (R=255, G=128, B=0) in exact 56x84 (grid_h=4, grid_w=6 -> 24 patches, 6 tokens).
    auto bmp = make_bmp(84, 56, 255, 128, 0, /*gradient=*/false);
    auto img = mengine::text::process_image_bytes(bmp.data(), bmp.size());
    check(img.grid_t == 1 && img.grid_h == 4 && img.grid_w == 6, "patchify grid 4x6");
    check(img.num_patches() == 24 && img.num_image_tokens() == 6, "patchify counts");
    check(img.patches_bf16.size() == 24U * 1176U, "patchify buffer size");

    // Verify (temporal=2, channel=3, 14, 14) layout on patch 0 and patch 23.
    const float exp_r = 1.0f;
    const float exp_g = (128.0f / 255.0f - 0.5f) / 0.5f;
    const float exp_b = -1.0f;
    for (int pidx : {0, 13, 23}) {
        const std::uint16_t* p = img.patches_bf16.data() + std::size_t(pidx) * 1176U;
        for (int t = 0; t < 2; ++t) {
            const std::uint16_t* slice = p + std::size_t(t) * 588U;
            check(std::fabs(bf16_to_float(slice[0]) - exp_r) < 0.02f, "patch R channel");
            check(std::fabs(bf16_to_float(slice[196]) - exp_g) < 0.02f, "patch G channel");
            check(std::fabs(bf16_to_float(slice[392]) - exp_b) < 0.02f, "patch B channel");
        }
        // Temporal frames t=0 and t=1 must be bit-identical.
        check(std::memcmp(p, p + 588, 588 * sizeof(std::uint16_t)) == 0, "temporal dup identical");
    }

    // Verify raster (h, w) order using gradient image (56x84 -> top-left dark, bottom-right bright).
    auto gbmp = make_bmp(84, 56, 0, 0, 0, /*gradient=*/true);
    auto gimg = mengine::text::process_image_bytes(gbmp.data(), gbmp.size());
    // Patch (h=0, w=0) = idx 0 should have small R and G; patch (h=0, w=5) = idx 5 should have large R, small G;
    // patch (h=3, w=0) = idx 18 should have small R, large G.
    const float r_tl = bf16_to_float(gimg.patches_bf16[0 * 1176 + 0]);
    const float r_tr = bf16_to_float(gimg.patches_bf16[5 * 1176 + 0]);
    const float g_tr = bf16_to_float(gimg.patches_bf16[5 * 1176 + 196]);
    const float r_bl = bf16_to_float(gimg.patches_bf16[18 * 1176 + 0]);
    const float g_bl = bf16_to_float(gimg.patches_bf16[18 * 1176 + 196]);
    check(r_tr > r_tl + 1.0f, "raster order: top-right R > top-left R");
    check(g_bl > g_tr + 1.0f, "raster order: bottom-left G > top-right G");
    check(r_bl < r_tr - 1.0f, "raster order: bottom-left R < top-right R");
}

void test_header_only_image_token_counting() {
    // 1. BMP header-only count must match full process_image_bytes() count.
    auto bmp = make_bmp(84, 56, 255, 128, 0, /*gradient=*/false);
    const std::int32_t n_bmp = mengine::text::count_image_tokens_bytes(bmp.data(), bmp.size());
    check(n_bmp == 6, "header-only BMP 84x56 == 6 tokens");
    const std::string uri = to_base64_data_uri(bmp);
    check(mengine::text::count_image_tokens_url(uri) == 6, "header-only data URI BMP == 6 tokens");

    auto put32 = [](std::vector<std::uint8_t>& b, std::size_t off, std::uint32_t v) {
        b[off]     = static_cast<std::uint8_t>(v & 0xffu);
        b[off + 1] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
        b[off + 2] = static_cast<std::uint8_t>((v >> 16) & 0xffu);
        b[off + 3] = static_cast<std::uint8_t>((v >> 24) & 0xffu);
    };

    // 2. Minimal VP8L WebP header (280x280 -> 10*10 = 100 tokens).
    {
        std::vector<std::uint8_t> webp(26, 0);
        std::memcpy(webp.data(), "RIFF", 4);
        put32(webp, 4, 18); // 4 ("WEBP") + 8 ("VP8L"+len) + 6 payload
        std::memcpy(webp.data() + 8, "WEBP", 4);
        std::memcpy(webp.data() + 12, "VP8L", 4);
        put32(webp, 16, 6);
        webp[20] = 0x2f;
        const std::uint32_t bits = (280u - 1u) | ((280u - 1u) << 14);
        put32(webp, 21, bits);
        check(mengine::text::count_image_tokens_bytes(webp.data(), webp.size()) == 100,
              "header-only VP8L WebP 280x280 == 100 tokens");
    }

    // 3. Minimal VP8X still WebP (84x56 -> 6 tokens) with trailing VP8L chunk.
    {
        std::vector<std::uint8_t> webp(44, 0);
        std::memcpy(webp.data(), "RIFF", 4);
        put32(webp, 4, 36);
        std::memcpy(webp.data() + 8, "WEBP", 4);
        std::memcpy(webp.data() + 12, "VP8X", 4);
        put32(webp, 16, 10);
        webp[20] = 0x00; // still image (no ANIM bit)
        // canvas width-1 = 83, height-1 = 55 (24-bit LE)
        webp[24] = 83;
        webp[27] = 55;
        std::memcpy(webp.data() + 30, "VP8L", 4);
        put32(webp, 34, 6);
        webp[38] = 0x2f;
        check(mengine::text::count_image_tokens_bytes(webp.data(), webp.size()) == 6,
              "header-only VP8X still WebP 84x56 == 6 tokens");

        // Animated VP8X (ANIM flag 0x02) must be rejected.
        webp[20] = 0x02;
        bool rejected_anim = false;
        try {
            (void)mengine::text::count_image_tokens_bytes(webp.data(), webp.size());
        } catch (const std::invalid_argument&) {
            rejected_anim = true;
        }
        check(rejected_anim, "animated VP8X WebP rejected");

        // Frameless VP8X (no VP8/VP8L chunk) must be rejected.
        std::vector<std::uint8_t> frameless(30, 0);
        std::memcpy(frameless.data(), "RIFF", 4);
        put32(frameless, 4, 22);
        std::memcpy(frameless.data() + 8, "WEBP", 4);
        std::memcpy(frameless.data() + 12, "VP8X", 4);
        put32(frameless, 16, 10);
        frameless[24] = 83;
        frameless[27] = 55;
        bool rejected_frameless = false;
        try {
            (void)mengine::text::count_image_tokens_bytes(frameless.data(), frameless.size());
        } catch (const std::invalid_argument&) {
            rejected_frameless = true;
        }
        check(rejected_frameless, "frameless VP8X WebP rejected");
    }
}

void test_frontend_vision_prefix_keys() {
    // Only runs if a local Muse Glimmer checkpoint is available (for tokenizer + chat_template).
    std::filesystem::path model_dir;
    if (const char* env = std::getenv("MENGINE_MODEL_DIR"); env && *env) {
        if (std::filesystem::exists(std::filesystem::path(env) / "tokenizer.json")) {
            model_dir = env;
        }
    }
    if (model_dir.empty()) {
        for (const char* cand : {"/mnt/data/muse-glimmer-1.5/model-abliterated",
                                 "/mnt/data/muse-glimmer-1.5/model"}) {
            if (std::filesystem::exists(std::filesystem::path(cand) / "tokenizer.json")) {
                model_dir = cand;
                break;
            }
        }
    }
    if (model_dir.empty()) {
        std::cout << "Skipping frontend vision test (no local checkpoint found)\n";
        return;
    }

    auto fe = mengine::text::TextFrontend::load(model_dir);

    auto bmp_red  = make_bmp(84, 56, 255, 0, 0);
    auto bmp_blue = make_bmp(84, 56, 0, 0, 255);
    const std::string uri_red  = to_base64_data_uri(bmp_red);
    const std::string uri_blue = to_base64_data_uri(bmp_blue);

    auto make_prompt = [&](const std::string& uri, const std::string& q) {
        mengine::PromptInput in;
        mengine::ChatMessage um{.role = mengine::ChatRole::User};
        um.parts.push_back({mengine::MessagePart::Kind::ImageUrl, {}, uri});
        um.parts.push_back({mengine::MessagePart::Kind::Text, q, {}});
        in.messages.push_back(std::move(um));
        return fe.prepare(in);
    };

    auto p_red1 = make_prompt(uri_red, "What color is this?");
    auto p_red2 = make_prompt(uri_red, "What color is this?");
    auto p_blue = make_prompt(uri_blue, "What color is this?");

    check(p_red1.summary.image_count == 1, "frontend image_count == 1");
    check(p_red1.summary.image_tokens == 6, "frontend image_tokens == 6");
    check(p_red1.image_spans.size() == 1 && p_red1.image_spans[0].num_tokens == 6,
          "frontend image_spans count");

    const std::int32_t off = p_red1.image_spans[0].token_offset;
    check(off > 0 && p_red1.token_ids[std::size_t(off - 1)] == mengine::dims::kImageStartToken,
          "<|image_start|> precedes patch span");
    check(p_red1.token_ids[std::size_t(off + 6)] == mengine::dims::kImageEndToken,
          "<|image_end|> follows patch span");
    for (int j = 0; j < 6; ++j) {
        check(p_red1.token_ids[std::size_t(off + j)] == mengine::dims::kImageToken,
              "patch token is <|patch|>");
        check(p_red1.cache_key_ids[std::size_t(off + j)] < 0,
              "cache_key_ids uses negative sentinel for patch");
    }

    // Crucial vision-safe prefix caching checks:
    check(p_red1.token_ids == p_blue.token_ids, "same-size images have identical token_ids");
    check(p_red1.cache_key_ids == p_red2.cache_key_ids,
          "same image produces identical cache_key_ids");
    check(p_red1.cache_key_ids != p_blue.cache_key_ids,
          "different images of identical size produce DIFFERENT cache_key_ids");
    check(p_red1.cache_key_ids[std::size_t(off)] != p_blue.cache_key_ids[std::size_t(off)],
          "divergence occurs at very first patch token");

    // Lightweight count_tokens must match full prepare() exactly, and allow_vision=false must
    // reject before decoding even malformed image payloads.
    {
        mengine::PromptInput in;
        mengine::ChatMessage um{.role = mengine::ChatRole::User};
        um.parts.push_back({mengine::MessagePart::Kind::ImageUrl, {}, uri_red});
        um.parts.push_back({mengine::MessagePart::Kind::Text, "What color is this?", {}});
        in.messages.push_back(std::move(um));
        check(fe.count_tokens(in) == p_red1.summary.prompt_tokens,
              "lightweight count_tokens matches prepare().summary.prompt_tokens");

        mengine::PromptInput bad;
        mengine::ChatMessage bm{.role = mengine::ChatRole::User};
        bm.parts.push_back(
            {mengine::MessagePart::Kind::ImageUrl, {}, "data:image/png;base64,not-valid"});
        bad.messages.push_back(std::move(bm));
        bool prep_rejected = false;
        try {
            (void)fe.prepare(bad, {}, /*allow_vision=*/false);
        } catch (const mengine::RequestError& e) {
            prep_rejected = (e.kind() == mengine::RequestErrorKind::InvalidRequest &&
                             std::string(e.what()).find("--no-vision") != std::string::npos);
        }
        check(prep_rejected, "prepare(allow_vision=false) rejects before image decode");

        bool count_rejected = false;
        try {
            (void)fe.count_tokens(bad, {}, /*allow_vision=*/false);
        } catch (const mengine::RequestError& e) {
            count_rejected = (e.kind() == mengine::RequestErrorKind::InvalidRequest &&
                              std::string(e.what()).find("--no-vision") != std::string::npos);
        }
        check(count_rejected, "count_tokens(allow_vision=false) rejects before image decode");
    }
}

int dump_vision_embeddings(const std::filesystem::path& model_dir,
                           const std::filesystem::path& image_path,
                           const std::filesystem::path& out_bin) {
    mengine::DeviceContext dev(0);
    auto cfg = mengine::model::ModelConfig::load(model_dir);
    auto enc = mengine::model::VisionEncoder::try_load(model_dir, dev,
                                                       cfg.vision_use_ij_pos_encoding);
    if (!enc) {
        std::cerr << "VisionEncoder::try_load returned nullptr\n";
        return 1;
    }

    std::ifstream in(image_path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open image: " + image_path.string());
    const std::streamoff sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(sz));
    in.read(reinterpret_cast<char*>(raw.data()), sz);

    const auto t_prep0 = std::chrono::steady_clock::now();
    auto img           = mengine::text::process_image_bytes(raw.data(), raw.size());
    const double prep_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prep0)
            .count();

    const std::int32_t n_tok = img.num_image_tokens();
    const std::size_t out_bytes =
        static_cast<std::size_t>(n_tok) * mengine::dims::kHidden * sizeof(__nv_bfloat16);
    mengine::DeviceBuffer out_dev(out_bytes);

    // Warmup + timed run (pass content_hash=0 so timing measures full ViT pass, not LRU hit).
    enc->encode_image(img.patches_bf16.data(), img.grid_h, img.grid_w,
                      static_cast<__nv_bfloat16*>(out_dev.p), dev.stream, 0);
    dev.synchronize();

    const auto t0 = std::chrono::steady_clock::now();
    enc->encode_image(img.patches_bf16.data(), img.grid_h, img.grid_w,
                      static_cast<__nv_bfloat16*>(out_dev.p), dev.stream, 0);
    dev.synchronize();
    const double enc_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<std::uint16_t> out_host(static_cast<std::size_t>(n_tok) * mengine::dims::kHidden);
    out_dev.copy_to_host(out_host.data(), out_bytes);

    std::ofstream out(out_bin, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + out_bin.string());
    const std::int32_t hdr[4] = {img.grid_h, img.grid_w, n_tok, mengine::dims::kHidden};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(img.patches_bf16.data()),
              static_cast<std::streamsize>(img.patches_bf16.size() * sizeof(std::uint16_t)));
    out.write(reinterpret_cast<const char*>(out_host.data()),
              static_cast<std::streamsize>(out_host.size() * sizeof(std::uint16_t)));

    std::cout << "DUMP OK: grid=" << img.grid_h << "x" << img.grid_w << " (" << img.num_patches()
              << " patches -> " << n_tok << " tokens), prep=" << prep_ms << " ms, encode="
              << enc_ms << " ms -> " << out_bin.string() << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path model_dir, dump_image, out_bin;
        for (int i = 1; i < argc; ++i) {
            std::string_view a(argv[i]);
            if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--dump-image" && i + 1 < argc) dump_image = argv[++i];
            else if (a == "--out-bin" && i + 1 < argc) out_bin = argv[++i];
        }
        if (!dump_image.empty()) {
            if (model_dir.empty() || out_bin.empty()) {
                std::cerr << "--dump-image requires --model-dir and --out-bin\n";
                return 1;
            }
            return dump_vision_embeddings(model_dir, dump_image, out_bin);
        }

        test_smart_resize();
        test_patchify_layout();
        test_header_only_image_token_counting();
        test_frontend_vision_prefix_keys();
        if (g_failures > 0) {
            std::cerr << g_failures << " vision test(s) FAILED\n";
            return 1;
        }
        std::cout << "test_vision PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_vision exception: " << e.what() << '\n';
        return 1;
    }
}
