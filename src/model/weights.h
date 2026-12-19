#pragma once

// GPU-resident text backbone weights for Meta Muse Glimmer 1.5 (30B dense NVFP4).
// All 52 layers live permanently in VRAM (~14.6 GiB total):
//   - embed_tokens [202048, 6656] W4A16_NVFP4
//   - lm_head      [202048, 6656] W4A16_NVFP4
//   - per layer:
//       * qkvg [8704, 6656] packed NVFP4 (Q 4096 | K 256 | V 256 | Gate 4096)
//       * o_proj [6656, 4096] NVFP4
//       * gate_up [39936, 6656] row-interleaved NVFP4 (row 2j = gate[j], row 2j+1 = up[j])
//       * down_proj [6656, 19968] NVFP4
//       * 4 per-layer norms folded into FP32 as (1.0f + w) at load time
//   - final_norm [6656] plain FP32 (w, NO +1.0f)

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/nvfp4/nvfp4.h"
#include "model/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace mengine::model {

struct LayerWeights {
    kernels::Nvfp4Matrix qkvg;      // [8704, 6656]
    kernels::Nvfp4Matrix o_proj;    // [6656, 4096]
    kernels::Nvfp4Matrix gate_up;   // [39936, 6656] interleaved
    kernels::Nvfp4Matrix down_proj; // [6656, 19968]

    // Pre-folded FP32 norm weights (1.0f + w_bf16).
    const float* input_layernorm_f32            = nullptr; // [6656]
    const float* post_attention_layernorm_f32   = nullptr; // [6656]
    const float* pre_feedforward_layernorm_f32  = nullptr; // [6656]
    const float* post_feedforward_layernorm_f32 = nullptr; // [6656]
};

struct LoadMetrics {
    double seconds           = 0.0;
    std::uint64_t bytes_read = 0;
    std::uint64_t h2d_bytes  = 0;
    std::size_t device_bytes = 0;
};

struct ModelWeights {
    ModelConfig config;
    DeviceBuffer storage;

    kernels::Nvfp4Matrix embed_tokens; // [202048, 6656]
    kernels::Nvfp4Matrix lm_head;      // [202048, 6656]
    const float* final_norm_f32 = nullptr; // [6656] plain (NO +1)
    std::array<LayerWeights, dims::kLayers> layers{};

    LoadMetrics metrics;

    static ModelWeights load(const std::filesystem::path& model_dir, const DeviceContext& device,
                             int read_threads = 8);
};

} // namespace mengine::model
