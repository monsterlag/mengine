// Image preprocessing for Meta Muse Glimmer 1.5 native vision:
//   - Decodes PNG/JPEG/BMP/GIF/TGA (stb_image) and WebP (runtime libwebp) from base64 data URIs
//     or local files (CLI).
//   - Exact MuseGlimmerImageProcessor::smart_resize (factor = 28, max_image_tokens = 4096).
//   - PIL-compatible Lanczos-3 separable antialiasing resize (resample = 1).
//   - Normalizes (v / 255 - 0.5) / 0.5 and packs BF16 patches in raster (grid_h, grid_w) order
//     with per-patch layout (temporal=2, channel=3, patch_h=14, patch_w=14) = 1176 elems.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace mengine::text {

struct ImageProcessOptions {
    std::int32_t patch_size          = 14;
    std::int32_t merge_size          = 2;
    std::int32_t temporal_patch_size = 2;
    std::int32_t max_image_tokens    = 4096;
    std::size_t max_encoded_bytes    = 32ULL << 20;
};

struct ResizedDims {
    std::int32_t height = 0; // multiple of patch_size * merge_size (28)
    std::int32_t width  = 0; // multiple of patch_size * merge_size (28)
};

struct ProcessedImage {
    std::int32_t grid_t = 1;
    std::int32_t grid_h = 0; // resized_height / 14 (even)
    std::int32_t grid_w = 0; // resized_width / 14 (even)
    // BF16 raw uint16_t values, shape [grid_h * grid_w, 1176], raster (h, w) order,
    // each patch laid out as [temporal=2, channel=3, ph=14, pw=14].
    std::vector<std::uint16_t> patches_bf16;
    std::uint64_t content_hash = 0;

    [[nodiscard]] std::int32_t num_patches() const noexcept { return grid_t * grid_h * grid_w; }
    [[nodiscard]] std::int32_t num_image_tokens() const noexcept {
        return (grid_t * grid_h * grid_w) / 4;
    }
};

// Exact port of MuseGlimmerImageProcessor.smart_resize(height, width, patch_size=28, max_tokens=4096).
[[nodiscard]] ResizedDims smart_resize(std::int32_t height, std::int32_t width,
                                       std::int32_t factor = 28,
                                       std::int32_t max_tokens = 4096);

// Decodes raw encoded image bytes (PNG/JPEG/BMP/GIF/TGA/WebP) and produces Muse Glimmer 1.5 patches.
[[nodiscard]] ProcessedImage process_image_bytes(const std::uint8_t* data, std::size_t size,
                                                 const ImageProcessOptions& options = {});

// Decodes a base64 data URI ("data:image/...;base64,...") safely (no filesystem access).
[[nodiscard]] ProcessedImage process_image_url(std::string_view url,
                                               const ImageProcessOptions& options = {});

// Header-only image token count (reads PNG/JPEG/BMP/GIF/TGA/WebP dimensions without pixel decode).
[[nodiscard]] std::int32_t count_image_tokens_bytes(const std::uint8_t* data, std::size_t size,
                                                    const ImageProcessOptions& options = {});

[[nodiscard]] std::int32_t count_image_tokens_url(std::string_view url,
                                                  const ImageProcessOptions& options = {});

// Reads a local image file and encodes it as a base64 data URI (for CLI --image).
[[nodiscard]] std::string load_image_file_as_data_uri(const std::filesystem::path& path,
                                                      std::size_t max_bytes = 32ULL << 20);

} // namespace mengine::text
