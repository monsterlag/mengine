#include "model/workspace.h"

#include <algorithm>
#include <stdexcept>

namespace mengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

std::size_t compute_workspace_bytes(const WorkspaceOptions& o, std::int32_t& tap_cap_out,
                                    std::size_t& samp_bytes_out, std::int32_t& max_k_out) {
    if (o.max_chunk <= 0) {
        throw std::invalid_argument("WorkspaceOptions::max_chunk must be positive");
    }
    const std::size_t T    = static_cast<std::size_t>(o.max_chunk);
    constexpr std::size_t kBf = sizeof(__nv_bfloat16);
    tap_cap_out            = o.has_dflash ? std::min(o.max_chunk, dims::kDflashSlidingWindow) : 0;
    max_k_out              = o.has_dflash ? dims::kDflashFcIn : dims::kInter;

    samp_bytes_out = std::max(
        kernels::sampling_workspace_bytes(dims::kVocab, dims::kMaxStepTokens),
        kernels::speculative_accept_workspace_bytes(dims::kVocab, dims::kMaxDrafts));

    std::size_t total = 0;
    total += align_up(T * dims::kHidden * kBf); // residual
    total += align_up(T * dims::kHidden * kBf); // norm_out
    total += align_up(T * dims::kQDim * kBf);   // q
    total += align_up(T * dims::kKvDim * kBf);  // k
    total += align_up(T * dims::kKvDim * kBf);  // v
    total += align_up(T * dims::kGateDim * kBf); // gate
    total += align_up(T * dims::kQDim * kBf);   // attn_out
    total += align_up(T * dims::kHidden * kBf); // sub_out
    total += align_up(T * dims::kInter * kBf);  // mlp_mid
    total += align_up(std::size_t(dims::kMaxStepTokens) * dims::kVocab * sizeof(float)); // logits
    total += align_up(T * sizeof(std::int32_t)); // token_ids

    if (o.need_nvfp4_scratch) {
        // Scratch for target prefill (max_chunk x 19968) or DFlash context fc (tap_cap x 33280).
        const std::size_t target_sc = kernels::nvfp4_act_scratch_bytes(o.max_chunk, dims::kInter);
        const std::size_t df_sc =
            o.has_dflash ? kernels::nvfp4_act_scratch_bytes(tap_cap_out, dims::kDflashFcIn) : 0;
        total += align_up(std::max(target_sc, df_sc));
    }
    total += align_up(kernels::attention_decode_workspace_bytes(dims::kMaxStepTokens));
    total += align_up(samp_bytes_out);

    if (o.has_dflash) {
        const std::size_t TC = static_cast<std::size_t>(tap_cap_out);
        constexpr std::size_t B = dims::kDflashBlockSize;
        constexpr std::size_t S = dims::kDflashDraftSlots;
        total += align_up(TC * dims::kDflashFcIn * kBf);     // dflash_taps
        total += align_up(B * dims::kDflashHidden * kBf);    // dflash_ctx_fc_out
        total += align_up(TC * dims::kDflashHidden * kBf);   // dflash_ctx_hidden
        total += align_up(TC * 2 * dims::kDflashKvDim * kBf); // dflash_ctx_kv
        total += align_up(dims::kDflashLayers * B * 2 * dims::kDflashKvDim * kBf); // dflash_ctx_kv_all
        total += align_up(B * dims::kDflashHidden * kBf);    // dflash_x
        total += align_up(B * dims::kDflashHidden * kBf);    // dflash_norm
        total += align_up(B * dims::kDflashConvProjOut * kBf); // dflash_conv_proj
        total += align_up(B * dims::kDflashHidden * kBf);    // dflash_conv_in
        total += align_up(B * dims::kDflashQkvDim * kBf);    // dflash_qkv
        total += align_up(B * dims::kDflashQDim * kBf);      // dflash_q
        total += align_up(B * dims::kDflashKvDim * kBf);     // dflash_k
        total += align_up(B * dims::kDflashKvDim * kBf);     // dflash_v
        total += align_up(B * dims::kDflashQDim * kBf);      // dflash_attn_out
        total += align_up(B * dims::kDflashHidden * kBf);    // dflash_sub
        total += align_up(B * dims::kDflashInter * kBf);     // dflash_mlp_mid
        total += align_up(kernels::dflash_attn_workspace_bytes());
        total += align_up(S * dims::kVocab * sizeof(float)); // dflash_logits
        total += align_up(kernels::dflash_topk_workspace_bytes());
        total += align_up(S * dims::kDflashSelectorTopK * sizeof(float));
        total += align_up(S * dims::kDflashSelectorTopK * sizeof(std::int32_t));
        total += align_up(S * dims::kDflashSelectorRank * sizeof(float));
        total += align_up(sizeof(std::int32_t));             // dflash_frontier
    }
    return total;
}

} // namespace

std::size_t ModelWorkspace::device_bytes(const WorkspaceOptions& options) {
    std::int32_t tap_cap = 0, max_k = 0;
    std::size_t samp = 0;
    return compute_workspace_bytes(options, tap_cap, samp, max_k);
}

ModelWorkspace::ModelWorkspace(const WorkspaceOptions& options) : options_(options) {
    std::int32_t max_k = 0;
    const std::size_t total =
        compute_workspace_bytes(options_, dflash_tap_cap_, sampling_ws_bytes, max_k);
    buffer_ = DeviceBuffer(total);
    DeviceArena arena(DeviceSpan{buffer_.p, buffer_.bytes});

    const std::size_t T       = static_cast<std::size_t>(options_.max_chunk);
    constexpr std::size_t kBf = sizeof(__nv_bfloat16);
    auto alloc = [&](std::size_t bytes) -> void* { return arena.alloc_bytes(bytes).data; };

    residual  = static_cast<__nv_bfloat16*>(alloc(T * dims::kHidden * kBf));
    norm_out  = static_cast<__nv_bfloat16*>(alloc(T * dims::kHidden * kBf));
    q         = static_cast<__nv_bfloat16*>(alloc(T * dims::kQDim * kBf));
    k         = static_cast<__nv_bfloat16*>(alloc(T * dims::kKvDim * kBf));
    v         = static_cast<__nv_bfloat16*>(alloc(T * dims::kKvDim * kBf));
    gate      = static_cast<__nv_bfloat16*>(alloc(T * dims::kGateDim * kBf));
    attn_out  = static_cast<__nv_bfloat16*>(alloc(T * dims::kQDim * kBf));
    sub_out   = static_cast<__nv_bfloat16*>(alloc(T * dims::kHidden * kBf));
    mlp_mid   = static_cast<__nv_bfloat16*>(alloc(T * dims::kInter * kBf));
    logits    = static_cast<float*>(alloc(std::size_t(dims::kMaxStepTokens) * dims::kVocab * sizeof(float)));
    token_ids = static_cast<std::int32_t*>(alloc(T * sizeof(std::int32_t)));

    if (options_.need_nvfp4_scratch) {
        const std::size_t target_sc =
            kernels::nvfp4_act_scratch_bytes(options_.max_chunk, dims::kInter);
        const std::size_t df_sc =
            options_.has_dflash
                ? kernels::nvfp4_act_scratch_bytes(dflash_tap_cap_, dims::kDflashFcIn)
                : 0;
        void* sc_base = alloc(std::max(target_sc, df_sc));
        // Bind using max_chunk x dims::kInter by default; callers projecting fc with K=33280
        // re-bind on the fly with bind_nvfp4_act_scratch(nvfp4_scratch.a_hi, T_ctx, kDflashFcIn).
        nvfp4_scratch     = kernels::bind_nvfp4_act_scratch(sc_base, options_.max_chunk, dims::kInter);
        has_nvfp4_scratch = true;
    }

    attn_decode_ws =
        static_cast<float*>(alloc(kernels::attention_decode_workspace_bytes(dims::kMaxStepTokens)));
    sampling_ws = alloc(sampling_ws_bytes);

    if (options_.has_dflash) {
        const std::size_t TC    = static_cast<std::size_t>(dflash_tap_cap_);
        constexpr std::size_t B = dims::kDflashBlockSize;
        constexpr std::size_t S = dims::kDflashDraftSlots;

        dflash_taps       = static_cast<__nv_bfloat16*>(alloc(TC * dims::kDflashFcIn * kBf));
        dflash_ctx_fc_out = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashHidden * kBf));
        dflash_ctx_hidden = static_cast<__nv_bfloat16*>(alloc(TC * dims::kDflashHidden * kBf));
        dflash_ctx_kv     = static_cast<__nv_bfloat16*>(alloc(TC * 2 * dims::kDflashKvDim * kBf));
        dflash_ctx_kv_all = static_cast<__nv_bfloat16*>(
            alloc(dims::kDflashLayers * B * 2 * dims::kDflashKvDim * kBf));
        dflash_x          = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashHidden * kBf));
        dflash_norm       = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashHidden * kBf));
        dflash_conv_proj  = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashConvProjOut * kBf));
        dflash_conv_in    = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashHidden * kBf));
        dflash_qkv        = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashQkvDim * kBf));
        dflash_q          = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashQDim * kBf));
        dflash_k          = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashKvDim * kBf));
        dflash_v          = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashKvDim * kBf));
        dflash_attn_out   = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashQDim * kBf));
        dflash_sub        = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashHidden * kBf));
        dflash_mlp_mid    = static_cast<__nv_bfloat16*>(alloc(B * dims::kDflashInter * kBf));
        dflash_attn_ws    = static_cast<float*>(alloc(kernels::dflash_attn_workspace_bytes()));
        dflash_logits     = static_cast<float*>(alloc(S * dims::kVocab * sizeof(float)));
        dflash_topk_ws =
            static_cast<unsigned long long*>(alloc(kernels::dflash_topk_workspace_bytes()));
        dflash_topk_vals =
            static_cast<float*>(alloc(S * dims::kDflashSelectorTopK * sizeof(float)));
        dflash_topk_ids =
            static_cast<std::int32_t*>(alloc(S * dims::kDflashSelectorTopK * sizeof(std::int32_t)));
        dflash_g_proj   = static_cast<float*>(alloc(S * dims::kDflashSelectorRank * sizeof(float)));
        dflash_frontier = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t)));
    }
}

} // namespace mengine::model
