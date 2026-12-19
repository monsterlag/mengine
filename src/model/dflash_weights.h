#pragma once

// GPU-resident weights for Meta's official DFlash-2 block-16 speculative drafter
// (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant, ~1.74 GiB VRAM).

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/nvfp4/nvfp4.h"
#include "model/config.h"
#include "model/weights.h"

#include <cuda_bf16.h>

#include <array>
#include <filesystem>

namespace mengine::model {

struct DflashConvWeights {
    const __nv_bfloat16* base_kernel       = nullptr; // [2, 2, 6656]
    const __nv_bfloat16* kernel_projection = nullptr; // [1664, 6656]
};

struct DflashLayerWeights {
    // Packed QKV [6144, 6656] = [Q(4096) | K(1024) | V(1024)]; kv is zero-copy row slice [2048, 6656].
    kernels::Nvfp4Matrix qkv;
    kernels::Nvfp4Matrix kv;
    kernels::Nvfp4Matrix o_proj;    // [6656, 4096]
    kernels::Nvfp4Matrix gate_up;   // [39936, 6656] interleaved
    kernels::Nvfp4Matrix down_proj; // [6656, 19968]

    // Plain RMSNorm weights (NO +1 offset).
    const __nv_bfloat16* input_layernorm_bf16          = nullptr; // [6656]
    const __nv_bfloat16* post_attention_layernorm_bf16 = nullptr; // [6656]
    const __nv_bfloat16* q_norm_bf16                   = nullptr; // [128]
    const __nv_bfloat16* k_norm_bf16                   = nullptr; // [128]

    DflashConvWeights attention_conv;
    DflashConvWeights mlp_conv;
};

struct DflashWeights {
    DflashConfig config;
    DeviceBuffer storage;

    kernels::Nvfp4Matrix fc;                  // [6656, 33280]
    const float* hidden_norm_f32   = nullptr; // [6656] plain FP32 (for rmsnorm_bf16)
    const __nv_bfloat16* norm_bf16 = nullptr; // [6656] plain BF16 (for dflash_conv_finish_add_rmsnorm)

    std::array<DflashLayerWeights, dims::kDflashLayers> layers{};

    // CandidateSelector (BF16)
    const __nv_bfloat16* hidden_projection    = nullptr; // [256, 6656]
    const __nv_bfloat16* predecessor_codebook = nullptr; // [202048, 256]
    const __nv_bfloat16* successor_codebook   = nullptr; // [202048, 256]

    LoadMetrics metrics;

    static DflashWeights load(const std::filesystem::path& dflash_dir, const DeviceContext& device,
                              int read_threads = 8);
};

} // namespace mengine::model
