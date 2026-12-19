#pragma once

// Scratch device activation & kernel workspaces for Meta Muse Glimmer 1.5 target + DFlash-2.

#include "core/arena.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "kernels/nvfp4/nvfp4.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace mengine::model {

struct WorkspaceOptions {
    std::int32_t max_chunk  = 4096;
    bool has_dflash         = false;
    bool need_nvfp4_scratch = true; // needed on sm_100+ for Blackwell FP4 MMA prefill
};

class ModelWorkspace {
public:
    static std::size_t device_bytes(const WorkspaceOptions& options);

    explicit ModelWorkspace(const WorkspaceOptions& options);

    [[nodiscard]] std::int32_t max_chunk() const noexcept { return options_.max_chunk; }
    [[nodiscard]] std::int32_t dflash_tap_cap() const noexcept { return dflash_tap_cap_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }
    [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }

    // Target activations [max_chunk, ...]
    __nv_bfloat16* residual  = nullptr; // [max_chunk, 6656]
    __nv_bfloat16* norm_out  = nullptr; // [max_chunk, 6656]
    __nv_bfloat16* q         = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* k         = nullptr; // [max_chunk, 256]
    __nv_bfloat16* v         = nullptr; // [max_chunk, 256]
    __nv_bfloat16* gate      = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* attn_out  = nullptr; // [max_chunk, 4096]
    __nv_bfloat16* sub_out   = nullptr; // [max_chunk, 6656] (o_proj or down_proj output)
    __nv_bfloat16* mlp_mid   = nullptr; // [max_chunk, 19968] (SwiGLU output)
    float* logits            = nullptr; // [16, 202048] (target decode/verify or last prefill row)
    std::int32_t* token_ids  = nullptr; // [max_chunk] (prefill token staging)

    // Kernel scratch buffers
    kernels::Nvfp4ActScratch nvfp4_scratch{};
    bool has_nvfp4_scratch       = false;
    float* attn_decode_ws        = nullptr;
    void* sampling_ws            = nullptr;
    std::size_t sampling_ws_bytes = 0;

    // Optional DFlash-2 workspaces
    __nv_bfloat16* dflash_taps       = nullptr; // [dflash_tap_cap, 5 * 6656]
    __nv_bfloat16* dflash_ctx_fc_out = nullptr; // [16, 6656] (isolated from ws.norm_out for concurrent overlap)
    __nv_bfloat16* dflash_ctx_hidden = nullptr; // [dflash_tap_cap, 6656]
    __nv_bfloat16* dflash_ctx_kv     = nullptr; // [dflash_tap_cap, 2048]
    __nv_bfloat16* dflash_ctx_kv_all = nullptr; // [5, 16, 2048] (all 5 layers pre-projected on concurrent stream)
    __nv_bfloat16* dflash_x          = nullptr; // [16, 6656]
    __nv_bfloat16* dflash_norm       = nullptr; // [16, 6656]
    __nv_bfloat16* dflash_conv_proj  = nullptr; // [16, 1664]
    __nv_bfloat16* dflash_conv_in    = nullptr; // [16, 6656]
    __nv_bfloat16* dflash_qkv        = nullptr; // [16, 6144]
    __nv_bfloat16* dflash_q          = nullptr; // [16, 4096]
    __nv_bfloat16* dflash_k          = nullptr; // [16, 1024]
    __nv_bfloat16* dflash_v          = nullptr; // [16, 1024]
    __nv_bfloat16* dflash_attn_out   = nullptr; // [16, 4096]
    __nv_bfloat16* dflash_sub        = nullptr; // [16, 6656]
    __nv_bfloat16* dflash_mlp_mid    = nullptr; // [16, 19968]
    float* dflash_attn_ws            = nullptr;
    float* dflash_logits             = nullptr; // [15, 202048]
    unsigned long long* dflash_topk_ws = nullptr;
    float* dflash_topk_vals          = nullptr; // [15, 16]
    std::int32_t* dflash_topk_ids    = nullptr; // [15, 16]
    float* dflash_g_proj             = nullptr; // [15, 256]
    std::int32_t* dflash_frontier    = nullptr; // [1] device scalar

private:
    WorkspaceOptions options_;
    std::int32_t dflash_tap_cap_ = 0;
    DeviceBuffer buffer_;
};

} // namespace mengine::model
