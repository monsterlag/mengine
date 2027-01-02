#include "text/image_processor.h"

#include "core/model_dims.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define RTLD_LAZY 0
#define RTLD_LOCAL 0
static void* dlopen(const char*, int) { return LoadLibraryA("libwebp.dll"); }
static void* dlsym(void* h, const char* s) {
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h), s));
}
#else
#include <dlfcn.h>
#endif
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mengine::text {
namespace {

inline std::uint16_t float_to_bf16_rn(float x) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t lsb          = (u >> 16) & 1u;
    const std::uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + rounding_bias) >> 16);
}

std::uint64_t hash_bytes_fnv1a(const std::uint8_t* data, std::size_t size) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<std::uint64_t>(size);
    h *= 1099511628211ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

std::vector<std::uint8_t> base64_decode(std::string_view input, std::size_t max_bytes) {
    static constexpr std::array<std::int8_t, 256> kTable = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[std::size_t(c)] = static_cast<std::int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[std::size_t(c)] = static_cast<std::int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[std::size_t(c)] = static_cast<std::int8_t>(52 + c - '0');
        t[std::size_t('+')] = 62;
        t[std::size_t('/')] = 63;
        t[std::size_t('-')] = 62;
        t[std::size_t('_')] = 63;
        return t;
    }();

    std::vector<std::uint8_t> out;
    out.reserve((input.size() / 4) * 3 + 3);
    std::uint32_t buf = 0;
    int bits          = 0;
    for (unsigned char ch : input) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') break;
        const std::int8_t val = kTable[ch];
        if (val < 0) {
            throw std::invalid_argument("invalid base64 character in image data URI");
        }
        buf = (buf << 6) | static_cast<std::uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_bytes) {
                throw std::invalid_argument("decoded image exceeds maximum size limit");
            }
            out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    if (out.empty()) {
        throw std::invalid_argument("empty image data URI payload");
    }
    return out;
}

std::string base64_encode(const std::uint8_t* data, std::size_t size) {
    static constexpr char kAlpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((size + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 3 <= size) {
        const std::uint32_t v = (std::uint32_t(data[i]) << 16) |
                                (std::uint32_t(data[i + 1]) << 8) | std::uint32_t(data[i + 2]);
        out.push_back(kAlpha[(v >> 18) & 63]);
        out.push_back(kAlpha[(v >> 12) & 63]);
        out.push_back(kAlpha[(v >> 6) & 63]);
        out.push_back(kAlpha[v & 63]);
        i += 3;
    }
    if (i < size) {
        const std::uint32_t b0 = data[i];
        const std::uint32_t b1 = (i + 1 < size) ? data[i + 1] : 0;
        const std::uint32_t v  = (b0 << 16) | (b1 << 8);
        out.push_back(kAlpha[(v >> 18) & 63]);
        out.push_back(kAlpha[(v >> 12) & 63]);
        out.push_back((i + 1 < size) ? kAlpha[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

bool is_webp(const std::uint8_t* data, std::size_t size) noexcept {
    return size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
}

std::uint16_t read_le16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_le24(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16);
}

std::uint32_t read_le32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

// Header-only WebP container probe (VP8, VP8L, VP8X). Rejects animated or frameless containers.
void probe_webp_dimensions(const std::uint8_t* data, std::size_t size, std::int32_t& out_w,
                           std::int32_t& out_h) {
    if (size < 20) {
        throw std::invalid_argument("truncated WebP header");
    }
    const std::uint32_t riff_len = read_le32(data + 4);
    if (riff_len < 12 || std::size_t(riff_len) + 8 > size) {
        throw std::invalid_argument("truncated WebP RIFF container");
    }
    const std::size_t riff_end = std::size_t(riff_len) + 8;
    const std::uint8_t* c0     = data + 12;
    const std::uint32_t c0_len = read_le32(c0 + 4);
    if (20 + std::size_t(c0_len) > riff_end) {
        throw std::invalid_argument("truncated WebP primary chunk");
    }

    if (std::memcmp(c0, "VP8 ", 4) == 0) {
        if (c0_len < 10) throw std::invalid_argument("truncated VP8 chunk");
        const std::uint8_t* p = c0 + 8;
        if ((p[0] & 1u) != 0 || p[3] != 0x9du || p[4] != 0x01u || p[5] != 0x2au) {
            throw std::invalid_argument("invalid VP8 keyframe header");
        }
        out_w = static_cast<std::int32_t>(read_le16(p + 6) & 0x3fffu);
        out_h = static_cast<std::int32_t>(read_le16(p + 8) & 0x3fffu);
    } else if (std::memcmp(c0, "VP8L", 4) == 0) {
        if (c0_len < 5) throw std::invalid_argument("truncated VP8L chunk");
        const std::uint8_t* p = c0 + 8;
        if (p[0] != 0x2fu) throw std::invalid_argument("invalid VP8L signature");
        const std::uint32_t bits = read_le32(p + 1);
        out_w                    = static_cast<std::int32_t>((bits & 0x3fffu) + 1u);
        out_h                    = static_cast<std::int32_t>(((bits >> 14) & 0x3fffu) + 1u);
    } else if (std::memcmp(c0, "VP8X", 4) == 0) {
        if (c0_len < 10) throw std::invalid_argument("truncated VP8X chunk");
        const std::uint8_t* p = c0 + 8;
        if ((p[0] & 0x02u) != 0) {
            throw std::invalid_argument("animated WebP images are not supported");
        }
        out_w = static_cast<std::int32_t>(read_le24(p + 4) + 1u);
        out_h = static_cast<std::int32_t>(read_le24(p + 7) + 1u);
        // Verify container actually holds a still image bitstream chunk (VP8 or VP8L).
        bool has_frame = false;
        std::size_t off = 20 + std::size_t(c0_len) + (std::size_t(c0_len) & 1u);
        while (off + 8 <= riff_end) {
            const std::uint32_t clen = read_le32(data + off + 4);
            const std::size_t next   = off + 8 + std::size_t(clen) + (std::size_t(clen) & 1u);
            if (off + 8 + std::size_t(clen) > riff_end || next <= off) break;
            if (std::memcmp(data + off, "VP8 ", 4) == 0 ||
                std::memcmp(data + off, "VP8L", 4) == 0) {
                has_frame = true;
                break;
            }
            off = next;
        }
        if (!has_frame) {
            throw std::invalid_argument("VP8X WebP container has no still image frame");
        }
    } else {
        throw std::invalid_argument("unsupported WebP chunk type");
    }

    if (out_w <= 0 || out_h <= 0) {
        throw std::invalid_argument("invalid WebP image dimensions");
    }
}

void probe_image_dimensions(const std::uint8_t* data, std::size_t size, std::int32_t& out_w,
                            std::int32_t& out_h) {
    if (!data || size == 0) {
        throw std::invalid_argument("empty image bytes");
    }
    if (is_webp(data, size)) {
        probe_webp_dimensions(data, size, out_w, out_h);
        return;
    }
    if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("image exceeds maximum size limit");
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp) || w <= 0 || h <= 0) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("failed to inspect image header: ") +
                                    (reason ? reason : "unknown error"));
    }
    out_w = w;
    out_h = h;
}

struct DecodedRgb {
    std::int32_t width  = 0;
    std::int32_t height = 0;
    std::vector<std::uint8_t> rgb; // [height * width * 3]
};

bool try_decode_webp(const std::uint8_t* data, std::size_t size, DecodedRgb& out) {
    using WebPDecodeRGBFn = std::uint8_t* (*)(const std::uint8_t*, std::size_t, int*, int*);
    using WebPFreeFn      = void (*)(void*);
    static void* lib      = []() -> void* {
        void* h = dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libwebp.so", RTLD_LAZY | RTLD_LOCAL);
        return h;
    }();
    if (!lib) return false;
    static auto decode_rgb = reinterpret_cast<WebPDecodeRGBFn>(dlsym(lib, "WebPDecodeRGB"));
    static auto webp_free  = reinterpret_cast<WebPFreeFn>(dlsym(lib, "WebPFree"));
    if (!decode_rgb || !webp_free) return false;
    int w = 0, h = 0;
    std::uint8_t* ptr = decode_rgb(data, size, &w, &h);
    if (!ptr || w <= 0 || h <= 0) {
        if (ptr) webp_free(ptr);
        return false;
    }
    out.width  = w;
    out.height = h;
    out.rgb.assign(ptr, ptr + std::size_t(w) * std::size_t(h) * 3U);
    webp_free(ptr);
    return true;
}

DecodedRgb decode_image_rgb(const std::uint8_t* data, std::size_t size) {
    if (!data || size == 0) {
        throw std::invalid_argument("empty image bytes");
    }
    DecodedRgb out;
    if (is_webp(data, size)) {
        if (try_decode_webp(data, size, out)) {
            return out;
        }
        throw std::invalid_argument(
            "WebP image decoding failed (libwebp unavailable or corrupt image)");
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, 3);
    if (!pixels || w <= 0 || h <= 0) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("failed to decode image: ") +
                                    (reason ? reason : "unknown error"));
    }
    out.width  = w;
    out.height = h;
    out.rgb.assign(pixels, pixels + std::size_t(w) * std::size_t(h) * 3U);
    stbi_image_free(pixels);
    return out;
}

// PIL-compatible Lanczos-3 filter (PILImageResampling.LANCZOS = 1).
inline double sinc_filter(double x) noexcept {
    if (x == 0.0) return 1.0;
    const double px = 3.14159265358979323846 * x;
    return std::sin(px) / px;
}

inline float lanczos3_filter(double x) noexcept {
    x = std::fabs(x);
    if (x >= 3.0) return 0.0f;
    return static_cast<float>(sinc_filter(x) * sinc_filter(x / 3.0));
}

struct ResampleTap {
    std::int32_t start       = 0;
    std::int32_t count       = 0;
    std::size_t weight_offset = 0;
};

void build_lanczos_table(std::int32_t in_size, std::int32_t out_size,
                         std::vector<ResampleTap>& taps, std::vector<float>& weights) {
    const double scale        = double(in_size) / double(out_size);
    const double filter_scale = std::max(1.0, scale);
    const double support      = 3.0 * filter_scale;
    const double inv_scale    = 1.0 / filter_scale;
    const std::int32_t ksize  = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;

    taps.resize(std::size_t(out_size));
    weights.clear();
    weights.reserve(std::size_t(out_size) * std::size_t(ksize));

    for (std::int32_t xx = 0; xx < out_size; ++xx) {
        const double center = (double(xx) + 0.5) * scale;
        std::int32_t xmin   = std::max<std::int32_t>(0, int(std::floor(center - support)));
        std::int32_t xmax   = std::min<std::int32_t>(in_size, int(std::ceil(center + support)));
        if (xmax <= xmin) {
            xmin = std::clamp<std::int32_t>(int(center), 0, in_size - 1);
            xmax = xmin + 1;
        }
        const std::size_t off = weights.size();
        double sum            = 0.0;
        for (std::int32_t x = xmin; x < xmax; ++x) {
            const float w = lanczos3_filter((double(x) + 0.5 - center) * inv_scale);
            weights.push_back(w);
            sum += double(w);
        }
        if (sum > 0.0) {
            const float inv = static_cast<float>(1.0 / sum);
            for (std::size_t i = off; i < weights.size(); ++i) weights[i] *= inv;
        }
        taps[std::size_t(xx)] = ResampleTap{xmin, xmax - xmin, off};
    }
}

template <typename Fn>
void parallel_for_rows(std::int32_t n_rows, std::int64_t work_units, Fn&& fn) {
    if (n_rows <= 0) return;
    const unsigned hw    = std::thread::hardware_concurrency();
    std::int32_t threads = (work_units >= 65536 && n_rows >= 32)
                               ? static_cast<std::int32_t>(std::min<unsigned>(8u, std::max<unsigned>(1u, hw)))
                               : 1;
    threads              = std::min(threads, n_rows);
    if (threads <= 1) {
        fn(0, n_rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(std::size_t(threads - 1));
    const std::int32_t chunk = (n_rows + threads - 1) / threads;
    for (std::int32_t t = 1; t < threads; ++t) {
        const std::int32_t lo = t * chunk;
        const std::int32_t hi = std::min(n_rows, lo + chunk);
        if (lo < hi) pool.emplace_back([&, lo, hi] { fn(lo, hi); });
    }
    fn(0, std::min(n_rows, chunk));
    for (auto& th : pool) th.join();
}

std::vector<std::uint8_t> resize_rgb_lanczos(const std::uint8_t* src, std::int32_t in_w,
                                             std::int32_t in_h, std::int32_t out_w,
                                             std::int32_t out_h) {
    if (in_w == out_w && in_h == out_h) {
        return std::vector<std::uint8_t>(
            src, src + std::size_t(in_w) * std::size_t(in_h) * 3U);
    }

    std::vector<ResampleTap> h_taps, v_taps;
    std::vector<float> h_weights, v_weights;
    build_lanczos_table(in_w, out_w, h_taps, h_weights);
    build_lanczos_table(in_h, out_h, v_taps, v_weights);

    std::vector<float> tmp(std::size_t(in_h) * std::size_t(out_w) * 3U);
    parallel_for_rows(in_h, std::int64_t(in_h) * out_w, [&](std::int32_t y0, std::int32_t y1) {
        for (std::int32_t y = y0; y < y1; ++y) {
            const std::uint8_t* row_in = src + std::size_t(y) * std::size_t(in_w) * 3U;
            float* row_out             = tmp.data() + std::size_t(y) * std::size_t(out_w) * 3U;
            for (std::int32_t x = 0; x < out_w; ++x) {
                const ResampleTap& tap = h_taps[std::size_t(x)];
                const float* w         = h_weights.data() + tap.weight_offset;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                const std::uint8_t* p = row_in + std::size_t(tap.start) * 3U;
                for (std::int32_t k = 0; k < tap.count; ++k) {
                    const float wk = w[k];
                    r += wk * float(p[0]);
                    g += wk * float(p[1]);
                    b += wk * float(p[2]);
                    p += 3;
                }
                row_out[std::size_t(x) * 3U + 0U] = r;
                row_out[std::size_t(x) * 3U + 1U] = g;
                row_out[std::size_t(x) * 3U + 2U] = b;
            }
        }
    });

    std::vector<std::uint8_t> dst(std::size_t(out_h) * std::size_t(out_w) * 3U);
    const std::size_t row_stride = std::size_t(out_w) * 3U;
    parallel_for_rows(out_h, std::int64_t(out_h) * out_w, [&](std::int32_t y0, std::int32_t y1) {
        std::vector<float> acc(row_stride);
        for (std::int32_t y = y0; y < y1; ++y) {
            const ResampleTap& tap = v_taps[std::size_t(y)];
            const float* w         = v_weights.data() + tap.weight_offset;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (std::int32_t k = 0; k < tap.count; ++k) {
                const float wk    = w[k];
                const float* srow = tmp.data() + std::size_t(tap.start + k) * row_stride;
                for (std::size_t c = 0; c < row_stride; ++c) acc[c] += wk * srow[c];
            }
            std::uint8_t* row_out = dst.data() + std::size_t(y) * row_stride;
            for (std::size_t c = 0; c < row_stride; ++c) {
                const int v = static_cast<int>(std::lround(std::clamp(acc[c], 0.0f, 255.0f)));
                row_out[c]  = static_cast<std::uint8_t>(std::clamp(v, 0, 255));
            }
        }
    });
    return dst;
}

std::string mime_from_extension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".gif") return "image/gif";
    if (ext == ".bmp") return "image/bmp";
    return "image/png";
}

} // namespace

ResizedDims smart_resize(std::int32_t height, std::int32_t width, std::int32_t factor,
                         std::int32_t max_tokens) {
    if (height <= 0 || width <= 0 || factor <= 0 || max_tokens <= 0) {
        throw std::invalid_argument("invalid image dimensions for smart_resize");
    }

    double ideal_h = double(height) / double(factor);
    double ideal_w = double(width) / double(factor);
    const double ratio = ideal_w / ideal_h;

    if (ideal_h * ideal_w > double(max_tokens)) {
        ideal_h = std::sqrt(double(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }

    const std::int32_t h_cands[2] = {
        static_cast<std::int32_t>(std::floor(ideal_h)),
        static_cast<std::int32_t>(std::ceil(ideal_h)),
    };
    const std::int32_t w_cands[2] = {
        static_cast<std::int32_t>(std::floor(ideal_w)),
        static_cast<std::int32_t>(std::ceil(ideal_w)),
    };

    const double orig_ratio = double(height) / double(width);
    double best_err         = std::numeric_limits<double>::infinity();
    std::int32_t best_h     = 0;
    std::int32_t best_w     = 0;

    for (std::int32_t h : h_cands) {
        for (std::int32_t w : w_cands) {
            if (h >= 1 && w >= 1 && std::int64_t(h) * std::int64_t(w) <= std::int64_t(max_tokens)) {
                const double err = std::fabs(double(h) / double(w) - orig_ratio);
                if (err < best_err) {
                    best_err = err;
                    best_h   = h;
                    best_w   = w;
                }
            }
        }
    }

    if (best_h == 0 || best_w == 0) {
        best_h = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::rint(ideal_h)));
        best_w = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::rint(ideal_w)));
    }

    return ResizedDims{best_h * factor, best_w * factor};
}

ProcessedImage process_image_bytes(const std::uint8_t* data, std::size_t size,
                                   const ImageProcessOptions& options) {
    if (!data || size == 0 || size > options.max_encoded_bytes) {
        throw std::invalid_argument("image payload is empty or exceeds size limit");
    }
    const std::uint64_t content_hash = hash_bytes_fnv1a(data, size);

    struct CacheKey {
        std::uint64_t hash       = 0;
        std::size_t size         = 0;
        std::int32_t max_tokens  = 0;
        bool operator==(const CacheKey& o) const noexcept {
            return hash == o.hash && size == o.size && max_tokens == o.max_tokens;
        }
    };
    struct CacheKeyHash {
        std::size_t operator()(const CacheKey& k) const noexcept {
            return static_cast<std::size_t>(k.hash ^ (std::uint64_t(k.size) * 0x9e3779b97f4a7c15ULL) ^
                                            (std::uint64_t(k.max_tokens) << 16));
        }
    };
    struct CacheEntry {
        CacheKey key;
        ProcessedImage img;
    };
    static std::mutex cache_mu;
    static std::list<CacheEntry> cache_lru;
    static std::unordered_map<CacheKey, std::list<CacheEntry>::iterator, CacheKeyHash> cache_map;
    static constexpr std::size_t kMaxCachedImages = 16;

    const CacheKey ckey{content_hash, size, options.max_image_tokens};
    {
        std::lock_guard lock(cache_mu);
        auto it = cache_map.find(ckey);
        if (it != cache_map.end()) {
            cache_lru.splice(cache_lru.begin(), cache_lru, it->second);
            return it->second->img;
        }
    }

    const DecodedRgb decoded = decode_image_rgb(data, size);
    const std::int32_t factor = options.patch_size * options.merge_size;
    const ResizedDims dims =
        smart_resize(decoded.height, decoded.width, factor, options.max_image_tokens);
    const std::vector<std::uint8_t> resized =
        resize_rgb_lanczos(decoded.rgb.data(), decoded.width, decoded.height, dims.width,
                           dims.height);

    const std::int32_t p         = options.patch_size;
    const std::int32_t tp        = options.temporal_patch_size;
    const std::int32_t grid_h    = dims.height / p;
    const std::int32_t grid_w    = dims.width / p;
    const std::int32_t patch_dim = tp * 3 * p * p; // 1176

    ProcessedImage out;
    out.grid_t       = 1;
    out.grid_h       = grid_h;
    out.grid_w       = grid_w;
    out.content_hash = content_hash;
    out.patches_bf16.resize(std::size_t(grid_h) * std::size_t(grid_w) * std::size_t(patch_dim));

    std::array<std::uint16_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const float norm   = (float(i) * (1.0f / 255.0f) - 0.5f) / 0.5f;
        lut[std::size_t(i)] = float_to_bf16_rn(norm);
    }

    // Exact MuseGlimmerImageProcessor layout:
    //   Patches ordered in raster (grid_h, grid_w) order.
    //   Inside each patch: (temporal=2, channel=3, patch_h=14, patch_w=14).
    //   Still image duplicates the frame across temporal=0 and temporal=1.
    const std::size_t stride_y   = std::size_t(dims.width) * 3U;
    const std::size_t frame_elems = std::size_t(3 * p * p); // 588
    parallel_for_rows(grid_h, std::int64_t(grid_h) * grid_w * 256,
                      [&](std::int32_t ph0, std::int32_t ph1) {
                          for (std::int32_t ph = ph0; ph < ph1; ++ph) {
                              for (std::int32_t pw = 0; pw < grid_w; ++pw) {
                                  std::uint16_t* dst =
                                      out.patches_bf16.data() +
                                      (std::size_t(ph) * std::size_t(grid_w) + std::size_t(pw)) *
                                          std::size_t(patch_dim);
                                  const std::int32_t py0 = ph * p;
                                  const std::int32_t px0 = pw * p;
                                  std::uint16_t* p0      = dst;
                                  for (std::int32_t c = 0; c < 3; ++c) {
                                      for (std::int32_t dy = 0; dy < p; ++dy) {
                                          const std::uint8_t* row =
                                              resized.data() +
                                              std::size_t(py0 + dy) * stride_y +
                                              std::size_t(px0) * 3U + std::size_t(c);
                                          for (std::int32_t dx = 0; dx < p; ++dx) {
                                              *p0++ = lut[row[std::size_t(dx) * 3U]];
                                          }
                                      }
                                  }
                                  // Duplicate temporal slice t=0 into t=1..tp-1.
                                  for (std::int32_t t = 1; t < tp; ++t) {
                                      std::memcpy(dst + std::size_t(t) * frame_elems, dst,
                                                  frame_elems * sizeof(std::uint16_t));
                                  }
                              }
                          }
                      });

    {
        std::lock_guard lock(cache_mu);
        auto it = cache_map.find(ckey);
        if (it == cache_map.end()) {
            while (cache_lru.size() >= kMaxCachedImages) {
                cache_map.erase(cache_lru.back().key);
                cache_lru.pop_back();
            }
            cache_lru.push_front(CacheEntry{ckey, out});
            cache_map[ckey] = cache_lru.begin();
        }
    }
    return out;
}

std::vector<std::uint8_t> decode_image_data_uri(std::string_view url, std::size_t max_bytes) {
    if (url.empty()) {
        throw std::invalid_argument("image_url must not be empty");
    }
    if (url.starts_with("data:")) {
        const std::size_t comma = url.find(',');
        if (comma == std::string_view::npos) {
            throw std::invalid_argument("malformed data URI: missing comma");
        }
        const std::string_view header = url.substr(0, comma);
        if (header.find(";base64") == std::string_view::npos) {
            throw std::invalid_argument("only base64-encoded image data URIs are supported");
        }
        return base64_decode(url.substr(comma + 1), max_bytes);
    }
    throw std::invalid_argument(
        "unsupported image URL scheme (expected data:image/...;base64,...)");
}

ProcessedImage process_image_url(std::string_view url, const ImageProcessOptions& options) {
    const std::vector<std::uint8_t> bytes = decode_image_data_uri(url, options.max_encoded_bytes);
    return process_image_bytes(bytes.data(), bytes.size(), options);
}

std::int32_t count_image_tokens_bytes(const std::uint8_t* data, std::size_t size,
                                      const ImageProcessOptions& options) {
    std::int32_t w = 0, h = 0;
    probe_image_dimensions(data, size, w, h);
    const std::int32_t factor = options.patch_size * options.merge_size;
    const ResizedDims dims    = smart_resize(h, w, factor, options.max_image_tokens);
    return (dims.height / factor) * (dims.width / factor);
}

std::int32_t count_image_tokens_url(std::string_view url, const ImageProcessOptions& options) {
    const std::vector<std::uint8_t> bytes = decode_image_data_uri(url, options.max_encoded_bytes);
    return count_image_tokens_bytes(bytes.data(), bytes.size(), options);
}

std::string load_image_file_as_data_uri(const std::filesystem::path& path, std::size_t max_bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open image file: " + path.string());
    }
    const std::streamoff sz = in.tellg();
    if (sz <= 0 || std::size_t(sz) > max_bytes) {
        throw std::invalid_argument("image file is empty or exceeds size limit: " + path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        throw std::runtime_error("failed to read image file: " + path.string());
    }
    return "data:" + mime_from_extension(path) + ";base64," +
           base64_encode(bytes.data(), bytes.size());
}

} // namespace mengine::text
