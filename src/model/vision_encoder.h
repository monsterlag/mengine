#pragma once

// GPU-resident Meta Muse Glimmer 1.5 native vision encoder:
//   - 50-layer ViT (MXFP8 attn + fc2, NVFP4 fc1, BF16 norms/biases/patch/adapter/projection)
//   - ~1.61 GiB VRAM for quantized weights + 27.5 MiB reusable BF16 dequant buffer
//   - On-demand activation scratch + 128 MiB GPU LRU embedding cache
//   - Auto-loaded when vision tensors are present in the checkpoint unless --no-vision is set.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/nvfp4/nvfp4.h"
#include "kernels/vision/vision.h"
#include "model/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <unordered_map>

namespace mengine::model {

struct Mxfp8Matrix {
    const std::uint8_t* codes  = nullptr; // [N, K] FP8 E4M3FN
    const std::uint8_t* scales = nullptr; // [N, K/32] E8M0 uint8
    std::int32_t N             = 0;
    std::int32_t K             = 0;
};

class VisionEncoder {
public:
    // Attempts to load Muse Glimmer 1.5 vision weights from `model_dir`.
    // Returns nullptr if the checkpoint does not contain vision tower tensors.
    static std::unique_ptr<VisionEncoder> try_load(const std::filesystem::path& model_dir,
                                                   const DeviceContext& device,
                                                   bool use_ij_pos_encoding = true,
                                                   int read_threads         = 8);

    ~VisionEncoder() = default;
    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Encodes one preprocessed image into `out_dev` [(grid_h/2)*(grid_w/2), 6656] BF16
    // (already passed through vision_adapter, vision_projection, and perception_emb_norm).
    // `patches_bf16_host` has shape [grid_h * grid_w, 1176] raw BF16 uint16_t values.
    void encode_image(const std::uint16_t* patches_bf16_host, std::int32_t grid_h,
                      std::int32_t grid_w, __nv_bfloat16* out_dev, cudaStream_t stream,
                      std::uint64_t content_hash = 0);

    [[nodiscard]] std::size_t weight_bytes() const noexcept { return weights_buf_.bytes; }
    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return weights_buf_.bytes + dequant_buf_.bytes + cublas_ws_.bytes + scratch_buf_.bytes +
               meta_buf_.bytes + embed_cache_bytes_;
    }
    [[nodiscard]] const LoadMetrics& metrics() const noexcept { return metrics_; }

private:
    VisionEncoder() = default;

    struct Layer {
        const __nv_bfloat16* norm1_w = nullptr; // [1536]
        const __nv_bfloat16* norm1_b = nullptr; // [1536]
        Mxfp8Matrix qkv;                        // [4608, 1536] packed Q|K|V
        const __nv_bfloat16* qkv_b   = nullptr; // [4608]
        Mxfp8Matrix proj;                       // [1536, 1536]
        const __nv_bfloat16* proj_b  = nullptr; // [1536]
        const __nv_bfloat16* norm2_w = nullptr; // [1536]
        const __nv_bfloat16* norm2_b = nullptr; // [1536]
        kernels::Nvfp4Matrix fc1;               // [8960, 1536]
        const __nv_bfloat16* fc1_b   = nullptr; // [8960]
        Mxfp8Matrix fc2;                        // [1536, 8960]
        const __nv_bfloat16* fc2_b   = nullptr; // [1536]
    };

    void ensure_scratch(std::int32_t max_patches);
    void ensure_grid_meta(std::int32_t grid_h, std::int32_t grid_w, cudaStream_t stream);

    bool use_ij_pos_encoding_ = true;
    LoadMetrics metrics_{};

    DeviceBuffer weights_buf_;
    DeviceBuffer dequant_buf_; // [8960, 1536] BF16 reusable dequant scratch (27.5 MiB)
    DeviceBuffer cublas_ws_;   // 32 MiB cuBLASLt workspace
    kernels::VisionCublas cublas_;

    // Non-layer BF16 weights
    const __nv_bfloat16* patch_embed_w_ = nullptr; // [1536, 1176]
    const __nv_bfloat16* pos_embed_w_   = nullptr; // [1024, 1536]
    const __nv_bfloat16* ln_pre_w_      = nullptr; // [1536]
    const __nv_bfloat16* ln_pre_b_      = nullptr; // [1536]
    const __nv_bfloat16* ln_post_w_     = nullptr; // [1536]
    const __nv_bfloat16* ln_post_b_     = nullptr; // [1536]
    const __nv_bfloat16* adapter_fc1_w_ = nullptr; // [4096, 6144]
    const __nv_bfloat16* adapter_fc2_w_ = nullptr; // [4096, 4096]
    const __nv_bfloat16* vision_proj_w_ = nullptr; // [6656, 4096]

    std::array<Layer, dims::kVisionLayers> layers_{};

    // Dynamic per-image activation scratch
    DeviceBuffer scratch_buf_;
    std::int32_t scratch_cap_patches_ = 0;
    __nv_bfloat16* ws_x_              = nullptr; // [cap, 1536]
    __nv_bfloat16* ws_norm_           = nullptr; // [cap, 1536]
    __nv_bfloat16* ws_tmp_            = nullptr; // [cap, 1536]
    __nv_bfloat16* ws_wide_           = nullptr; // [cap, 9216]

    // Cached per-(grid_h, grid_w) window/tile device metadata
    DeviceBuffer meta_buf_;
    std::int32_t meta_grid_h_                   = 0;
    std::int32_t meta_grid_w_                   = 0;
    const std::int32_t* d_window_index_         = nullptr;
    const std::int32_t* d_inv_window_index_     = nullptr;
    const std::int32_t* d_pos_xy_               = nullptr;
    const kernels::VisionAttnTile* d_win_tiles_ = nullptr;
    const kernels::VisionAttnTile* d_full_tiles_ = nullptr;
    std::int32_t num_win_tiles_                 = 0;
    std::int32_t num_full_tiles_                = 0;

    // Bounded GPU LRU cache of encoded image embeddings keyed by (content_hash, grid_h, grid_w).
    struct EmbedCacheKey {
        std::uint64_t hash  = 0;
        std::int32_t grid_h = 0;
        std::int32_t grid_w = 0;
        bool operator==(const EmbedCacheKey& o) const noexcept {
            return hash == o.hash && grid_h == o.grid_h && grid_w == o.grid_w;
        }
    };
    struct EmbedCacheKeyHash {
        std::size_t operator()(const EmbedCacheKey& k) const noexcept {
            return static_cast<std::size_t>(k.hash ^ (std::uint64_t(k.grid_h) << 32) ^
                                            std::uint64_t(k.grid_w));
        }
    };
    struct EmbedCacheEntry {
        EmbedCacheKey key;
        DeviceBuffer buf;
    };
    static constexpr std::size_t kEmbedCacheMaxBytes   = 128ULL << 20;
    static constexpr std::size_t kEmbedCacheMaxEntries = 8;
    std::list<EmbedCacheEntry> embed_lru_;
    std::unordered_map<EmbedCacheKey, std::list<EmbedCacheEntry>::iterator, EmbedCacheKeyHash>
        embed_index_;
    std::size_t embed_cache_bytes_ = 0;
};

} // namespace mengine::model
