#include "model/forward.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "kernels/attention/attention.h"
#include "kernels/dflash/dflash.h"
#include "kernels/norm/norm.h"
#include "kernels/nvfp4/nvfp4.h"

#include <stdexcept>

namespace mengine::model {

void forward_target(const ModelWeights& w, ModelState& state, ModelWorkspace& ws,
                    const std::int32_t* tokens, const TargetForwardOptions& opts,
                    cudaStream_t stream) {
    const std::int32_t T = opts.T;
    if (T <= 0 || T > ws.max_chunk()) {
        throw std::invalid_argument("forward_target: T out of workspace bounds");
    }

    const bool is_decode_step = (opts.pos0_dev != nullptr || T <= dims::kMaxStepTokens);
    nvtx::ScopedRange range(is_decode_step ? nvtx::Name::Decode : nvtx::Name::Prefill,
                            is_decode_step ? nvtx::Category::Decode : nvtx::Category::Prefill,
                            static_cast<std::uint64_t>(T));
    const kernels::Nvfp4ActScratch* act_sc =
        ws.has_nvfp4_scratch ? &ws.nvfp4_scratch : nullptr;

    // 1. Target NVFP4 embeddings + weightless RMSNorm (eps=1e-5).
    kernels::nvfp4_embed_gather(w.embed_tokens, tokens, T, /*apply_weightless_rmsnorm=*/true,
                                w.config.rms_norm_eps, ws.residual, stream);

    // 1b. Inject pre-encoded multimodal image embeddings (already post-perception_emb_norm).
    for (const auto& span : opts.image_embeds) {
        if (span.count > 0 && span.embeds_dev != nullptr) {
            if (span.chunk_offset < 0 || span.chunk_offset + span.count > T) {
                throw std::invalid_argument("forward_target: image_embeds span out of chunk bounds");
            }
            CUDA_CHECK(cudaMemcpyAsync(
                ws.residual + static_cast<std::size_t>(span.chunk_offset) * dims::kHidden,
                span.embeds_dev,
                static_cast<std::size_t>(span.count) * dims::kHidden * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
    }

    // 2. Initial layer-0 pre-attention RMSNorm (centered weight already folded with +1.0f).
    kernels::rmsnorm_bf16(ws.residual, w.layers[0].input_layernorm_f32, T, w.config.rms_norm_eps,
                          ws.norm_out, stream);

    // 3. 52 transformer layers (39 Local SWA-2048 RoPE + 13 Global NoPE).
    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        const LayerWeights& lw = w.layers[std::size_t(l)];

        // Optional activation capture for mengine-ablate (captures last row before layer l).
        if (opts.read_capture != nullptr && opts.read_capture->layer_reads != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                opts.read_capture->layer_reads + std::size_t(l) * dims::kHidden,
                ws.residual + std::size_t(T - 1) * dims::kHidden,
                std::size_t(dims::kHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                stream));
        }

        // 3a. QKV + Gate projection
        kernels::nvfp4_qkvg_proj(ws.norm_out, lw.qkvg, T, ws.q, ws.k, ws.v, ws.gate, act_sc,
                                 stream);

        // 3b. Attention + KV cache update + fused sigmoid(gate)
        if (dims::is_local_layer(l)) {
            const auto& swa = state.swa_layer(dims::local_index(l));
            kernels::qk_norm_rope_local(ws.q, ws.k, ws.v, swa, T, opts.pos0_host, opts.pos0_dev,
                                        /*write_ring=*/is_decode_step, stream,
                                        opts.rope_positions_dev);
            kernels::attention_local_swa(ws.q, is_decode_step ? nullptr : ws.k,
                                         is_decode_step ? nullptr : ws.v, ws.gate, swa, T,
                                         opts.pos0_host, opts.pos0_dev, ws.attn_out,
                                         ws.attn_decode_ws, stream, opts.tree_mask_dev,
                                         opts.tree_depth_dev);
            if (!is_decode_step) {
                kernels::swa_kv_ring_commit(ws.k, ws.v, swa, T, opts.pos0_host, stream);
            }
        } else {
            const auto& gkv = state.global_layer(dims::global_index(l));
            kernels::qk_norm_global_kv_write(ws.q, ws.k, ws.v, gkv, T, opts.pos0_host,
                                             opts.pos0_dev, stream);
            kernels::attention_global_nope(ws.q, ws.gate, gkv, T, opts.pos0_host, opts.pos0_dev,
                                           ws.attn_out, ws.attn_decode_ws, stream,
                                           opts.tree_mask_dev, opts.tree_depth_dev);
        }

        // 3c. Attention output projection (W4A16) + optional capture / oblique ablation
        if (opts.read_capture != nullptr && opts.read_capture->on_attn_in != nullptr) {
            opts.read_capture->on_attn_in(l, ws.attn_out, T, dims::kQDim, stream,
                                          opts.read_capture->user);
        }
        kernels::nvfp4_linear_bf16(ws.attn_out, lw.o_proj, T, ws.sub_out, /*use_w4a4=*/false,
                                   act_sc, stream);
        if (opts.ablation != nullptr && opts.ablation->active &&
            opts.ablation->oblique_attn[std::size_t(l)].rank > 0) {
            kernels::apply_oblique_sub_bf16(ws.attn_out, dims::kQDim, ws.sub_out, dims::kHidden, T,
                                            opts.ablation->oblique_attn[std::size_t(l)], stream);
        }
        if (opts.read_capture != nullptr && opts.read_capture->on_attn_out != nullptr) {
            opts.read_capture->on_attn_out(l, ws.sub_out, T, dims::kHidden, stream,
                                           opts.read_capture->user);
        }

        // 3d. Sandwich transition 1: post_attention_layernorm -> residual add -> pre_feedforward_layernorm
        const kernels::LayerAblationHook* attn_abl =
            (opts.ablation && opts.ablation->active) ? &opts.ablation->attn[std::size_t(l)]
                                                     : nullptr;
        kernels::post_norm_add_pre_norm_bf16(
            ws.sub_out, lw.post_attention_layernorm_f32, w.config.post_norm_eps, ws.residual,
            lw.pre_feedforward_layernorm_f32, w.config.rms_norm_eps, ws.norm_out, T,
            /*tap_out=*/nullptr, -1, 0, attn_abl, stream);

        // 3e. SwiGLU MLP (QAT W4A4 on Blackwell prefill T > 16; exact W4A16 on decode/verify T <= 16)
        const bool target_mlp_w4a4 = opts.use_w4a4_mlp && (T > 16);
        kernels::nvfp4_gate_up_swiglu(ws.norm_out, lw.gate_up, T, ws.mlp_mid, target_mlp_w4a4,
                                      act_sc, stream);
        if (opts.read_capture != nullptr && opts.read_capture->on_mlp_in != nullptr) {
            opts.read_capture->on_mlp_in(l, ws.mlp_mid, T, dims::kInter, stream,
                                         opts.read_capture->user);
        }
        kernels::nvfp4_linear_bf16(ws.mlp_mid, lw.down_proj, T, ws.sub_out, target_mlp_w4a4,
                                   act_sc, stream);
        if (opts.ablation != nullptr && opts.ablation->active &&
            opts.ablation->oblique_mlp[std::size_t(l)].rank > 0) {
            kernels::apply_oblique_sub_bf16(ws.mlp_mid, dims::kInter, ws.sub_out, dims::kHidden, T,
                                            opts.ablation->oblique_mlp[std::size_t(l)], stream);
        }

        // 3f. Sandwich transition 2: post_feedforward_layernorm -> residual add
        //     -> optional DFlash-2 tap capture (BEFORE layers {1, 13, 25, 37, 49}, i.e. after
        //        layers l = 0, 12, 24, 36, 48!)
        //     -> next layer input_layernorm (or plain final_norm after layer 51)
        const bool is_tap_layer = (l % 12 == 0) && (l <= 48);
        const std::int32_t tap_slot = is_tap_layer ? (l / 12) : -1;
        __nv_bfloat16* tap_dst =
            (opts.capture_dflash_taps && is_tap_layer && ws.dflash_taps != nullptr)
                ? ws.dflash_taps
                : nullptr;

        const float* next_norm_w = (l + 1 < dims::kLayers)
                                       ? w.layers[std::size_t(l + 1)].input_layernorm_f32
                                       : w.final_norm_f32;
        const kernels::LayerAblationHook* mlp_abl =
            (opts.ablation && opts.ablation->active) ? &opts.ablation->mlp[std::size_t(l)] : nullptr;

        kernels::post_norm_add_pre_norm_bf16(
            ws.sub_out, lw.post_feedforward_layernorm_f32, w.config.post_norm_eps, ws.residual,
            next_norm_w, w.config.rms_norm_eps, ws.norm_out, T, tap_dst, tap_slot,
            opts.tap_row_offset, mlp_abl, stream);
        if (opts.read_capture != nullptr && opts.read_capture->on_after_x != nullptr) {
            opts.read_capture->on_after_x(l, ws.residual, T, dims::kHidden, stream,
                                          opts.read_capture->user);
        }

        // Layer 48 captures the 5th (final) DFlash-2 tap: fork context projection onto the
        // concurrent compute stream so it overlaps with layers 49-51 + lm_head + verify!
        if (l == 48 && opts.capture_dflash_taps && opts.dflash_ctx_overlap != nullptr &&
            opts.dflash_ctx_overlap->df != nullptr &&
            opts.dflash_ctx_overlap->concurrent != nullptr && T <= dims::kMaxStepTokens) {
            const ConcurrentStream& conc = *opts.dflash_ctx_overlap->concurrent;
            CUDA_CHECK(cudaEventRecord(conc.events[0], stream));
            CUDA_CHECK(cudaStreamWaitEvent(conc.stream, conc.events[0], 0));
            forward_dflash_context_proj(*opts.dflash_ctx_overlap->df, ws, T, conc.stream);
            CUDA_CHECK(cudaEventRecord(conc.events[1], conc.stream));
        }
    }

    // 4. Target LM head (with output_multiplier + final_logit_softcapping = 20.0; skipped on greedy).
    const float lm_mult    = opts.skip_logit_softcap ? 1.0f : w.config.output_multiplier;
    const float lm_softcap = opts.skip_logit_softcap ? 0.0f : w.config.final_logit_softcapping;
    if (opts.logit_rows == 1) {
        kernels::nvfp4_lm_head_logits(ws.norm_out + std::size_t(T - 1) * dims::kHidden, w.lm_head,
                                      1, lm_mult, lm_softcap, ws.logits, stream, act_sc);
    } else if (opts.logit_rows > 1) {
        if (opts.logit_rows > T || opts.logit_rows > dims::kMaxStepTokens) {
            throw std::invalid_argument("forward_target: invalid logit_rows");
        }
        kernels::nvfp4_lm_head_logits(ws.norm_out + std::size_t(T - opts.logit_rows) * dims::kHidden,
                                      w.lm_head, opts.logit_rows, lm_mult, lm_softcap, ws.logits,
                                      stream, act_sc);
    }
}

void forward_dflash_context(const DflashWeights& df, ModelState& state, ModelWorkspace& ws,
                            std::int32_t T_ctx, std::int32_t pos0_host,
                            const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                            cudaStream_t stream) {
    if (T_ctx <= 0) return;
    if (T_ctx > ws.dflash_tap_cap()) {
        throw std::invalid_argument("forward_dflash_context: T_ctx exceeds dflash_tap_cap");
    }

    nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash,
                            static_cast<std::uint64_t>(T_ctx));

    // Rebind NVFP4 activation scratch for K = 33280 if prefill (T_ctx > 16).
    kernels::Nvfp4ActScratch fc_sc{};
    const kernels::Nvfp4ActScratch* fc_sc_ptr = nullptr;
    const kernels::Nvfp4ActScratch* kv_sc_ptr = nullptr;
    if (T_ctx > 16 && ws.has_nvfp4_scratch) {
        fc_sc     = kernels::bind_nvfp4_act_scratch(ws.nvfp4_scratch.a_hi, T_ctx, dims::kDflashFcIn);
        fc_sc_ptr = &fc_sc;
        kv_sc_ptr = &ws.nvfp4_scratch;
    }

    // 1. fc [6656, 33280]: ws.dflash_taps -> ws.norm_out (temporary, disjoint from dflash_ctx_hidden)
    kernels::nvfp4_linear_bf16(ws.dflash_taps, df.fc, T_ctx, ws.norm_out, /*use_w4a4=*/false,
                               fc_sc_ptr, stream);

    // 2. Plain hidden_norm -> ws.dflash_ctx_hidden
    kernels::rmsnorm_bf16(ws.norm_out, df.hidden_norm_f32, T_ctx, df.config.rms_norm_eps,
                          ws.dflash_ctx_hidden, stream);

    // 3. Project context K, V for all 5 DFlash-2 layers and commit into 4096-slot KV rings.
    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        const auto& lw = df.layers[std::size_t(l)];
        kernels::nvfp4_linear_bf16(ws.dflash_ctx_hidden, lw.kv, T_ctx, ws.dflash_ctx_kv,
                                   /*use_w4a4=*/false, kv_sc_ptr, stream);
        kernels::dflash_context_kv_write(ws.dflash_ctx_kv, lw.k_norm_bf16, pos0_dev, valid_count_dev,
                                         T_ctx, pos0_host, df.config.rms_norm_eps,
                                         state.dflash_k_ring(l), state.dflash_v_ring(l), stream);
    }
}

void forward_dflash_context_proj(const DflashWeights& df, ModelWorkspace& ws, std::int32_t T_ctx,
                                 cudaStream_t stream) {
    if (T_ctx <= 0) return;
    if (T_ctx > dims::kMaxStepTokens) {
        throw std::invalid_argument("forward_dflash_context_proj: T_ctx exceeds kMaxStepTokens");
    }
    nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash,
                            static_cast<std::uint64_t>(T_ctx));

    // All buffers here are disjoint from target layers 49..51, lm_head, and verify (scratch=null).
    kernels::nvfp4_linear_bf16(ws.dflash_taps, df.fc, T_ctx, ws.dflash_ctx_fc_out,
                               /*use_w4a4=*/false, nullptr, stream);
    kernels::rmsnorm_bf16(ws.dflash_ctx_fc_out, df.hidden_norm_f32, T_ctx, df.config.rms_norm_eps,
                          ws.dflash_ctx_hidden, stream);

    const std::size_t layer_elems =
        static_cast<std::size_t>(dims::kMaxStepTokens) * (2 * dims::kDflashKvDim);
    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        const auto& lw       = df.layers[std::size_t(l)];
        __nv_bfloat16* kv_dst = ws.dflash_ctx_kv_all + static_cast<std::size_t>(l) * layer_elems;
        kernels::nvfp4_linear_bf16(ws.dflash_ctx_hidden, lw.kv, T_ctx, kv_dst, /*use_w4a4=*/false,
                                   nullptr, stream);
    }
}

void forward_dflash_context_commit(const DflashWeights& df, ModelState& state, ModelWorkspace& ws,
                                   std::int32_t T_ctx, std::int32_t pos0_host,
                                   const std::int32_t* pos0_dev,
                                   const std::int32_t* valid_count_dev,
                                   const std::int32_t* row_map_dev, cudaStream_t stream) {
    if (T_ctx <= 0) return;
    kernels::DflashCtxRingLayerPtrs ptrs{};
    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        ptrs.k_norm_w[l] = df.layers[std::size_t(l)].k_norm_bf16;
        ptrs.k_ring[l]   = state.dflash_k_ring(l);
        ptrs.v_ring[l]   = state.dflash_v_ring(l);
    }
    kernels::dflash_context_kv_write_all(ws.dflash_ctx_kv_all, dims::kMaxStepTokens, ptrs, pos0_dev,
                                         valid_count_dev, row_map_dev, T_ctx, pos0_host,
                                         df.config.rms_norm_eps, stream);
}

void forward_dflash_draft(const ModelWeights& target_w, const DflashWeights& df,
                          const ModelState& state, ModelWorkspace& ws,
                          const std::int32_t* anchor_dev, const std::int32_t* pos0_dev,
                          const std::int32_t* add_count_dev, const std::uint32_t* seq_dev,
                          const kernels::SamplingConfig* config_dev, std::int32_t* drafts_out,
                          kernels::DraftDistribution* dists_out, cudaStream_t stream,
                          std::int32_t* tree_alts_out) {
    nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                            static_cast<std::uint64_t>(dims::kDflashBlockSize));
    constexpr std::int32_t B = dims::kDflashBlockSize;  // 16
    constexpr std::int32_t S = dims::kDflashDraftSlots; // 15

    // 1. Raw target embeddings WITHOUT embed_norm (row 0 = anchor, rows 1..15 = mask 201818)
    //    + layer-0 plain input_layernorm + frontier computation.
    kernels::nvfp4_dflash_embed_block(target_w.embed_tokens, anchor_dev, df.config.mask_token_id,
                                      df.layers[0].input_layernorm_bf16, B, df.config.rms_norm_eps,
                                      ws.dflash_x, ws.dflash_norm, pos0_dev, add_count_dev,
                                      ws.dflash_frontier, stream);

    const kernels::Nvfp4ActScratch* df_sc = ws.has_nvfp4_scratch ? &ws.nvfp4_scratch : nullptr;

    // 2. 5 DFlash-2 bidirectional sliding-window layers with dynamic 2-tap grouped convolutions.
    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        const auto& lw = df.layers[std::size_t(l)];

        // 2a. Attention dynamic conv prepare + QKV + QK-norm/RoPE + bidirectional SWA + o_proj
        kernels::dflash_bf16_linear_small_b(ws.dflash_norm, lw.attention_conv.kernel_projection, B,
                                            dims::kDflashConvProjOut, ws.dflash_conv_proj, nullptr,
                                            stream);
        kernels::dflash_conv_prepare(ws.dflash_norm, ws.dflash_conv_proj,
                                     lw.attention_conv.base_kernel, B, ws.dflash_conv_in, stream);
        kernels::nvfp4_linear_bf16(ws.dflash_conv_in, lw.qkv, B, ws.dflash_qkv, /*use_w4a4=*/false,
                                   df_sc, stream);
        kernels::dflash_qk_norm_rope(ws.dflash_qkv, lw.q_norm_bf16, lw.k_norm_bf16,
                                     ws.dflash_frontier, B, df.config.rms_norm_eps, ws.dflash_q,
                                     ws.dflash_k, ws.dflash_v, stream);
        kernels::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, state.dflash_k_ring(l),
                                      state.dflash_v_ring(l), ws.dflash_frontier, B,
                                      df.config.is_causal, ws.dflash_attn_out, ws.dflash_attn_ws,
                                      stream);
        kernels::nvfp4_linear_bf16(ws.dflash_attn_out, lw.o_proj, B, ws.dflash_sub,
                                   /*use_w4a4=*/false, df_sc, stream);

        // 2b. Attention conv side-1 finish + residual add + post_attention_layernorm
        kernels::dflash_conv_finish_add_rmsnorm(ws.dflash_sub, ws.dflash_conv_proj,
                                                lw.attention_conv.base_kernel, ws.dflash_x,
                                                lw.post_attention_layernorm_bf16, B, 0,
                                                df.config.rms_norm_eps, ws.dflash_norm, stream);

        // 2c. MLP dynamic conv prepare + SwiGLU + down_proj
        kernels::dflash_bf16_linear_small_b(ws.dflash_norm, lw.mlp_conv.kernel_projection, B,
                                            dims::kDflashConvProjOut, ws.dflash_conv_proj, nullptr,
                                            stream);
        kernels::dflash_conv_prepare(ws.dflash_norm, ws.dflash_conv_proj, lw.mlp_conv.base_kernel,
                                     B, ws.dflash_conv_in, stream);
        kernels::nvfp4_gate_up_swiglu(ws.dflash_conv_in, lw.gate_up, B, ws.dflash_mlp_mid,
                                      /*use_w4a4=*/false, df_sc, stream);
        kernels::nvfp4_linear_bf16(ws.dflash_mlp_mid, lw.down_proj, B, ws.dflash_sub,
                                   /*use_w4a4=*/false, df_sc, stream);

        // 2d. MLP conv side-1 finish + residual add + next norm:
        //     Layers 0..3 -> next layer's input_layernorm for rows 0..15;
        //     Layer 4     -> final dflash norm for draft rows 1..15 (norm_start_row = 1)!
        const bool is_last = (l + 1 == dims::kDflashLayers);
        const __nv_bfloat16* next_w =
            is_last ? df.norm_bf16 : df.layers[std::size_t(l + 1)].input_layernorm_bf16;
        kernels::dflash_conv_finish_add_rmsnorm(ws.dflash_sub, ws.dflash_conv_proj,
                                                lw.mlp_conv.base_kernel, ws.dflash_x, next_w, B,
                                                is_last ? 1 : 0, df.config.rms_norm_eps,
                                                ws.dflash_norm, stream);
    }

    // 3. Target lm_head on draft hidden states [15, 6656] emitting raw un-softcapped FP32 logits
    //    (hot in RTX 5090's 96 MB L2!), skipping 3.03M tanhf() calls and applying output_multiplier
    //    + final_logit_softcapping = 20.0 ONLY to the 15x16 winning unary logits in dflash_topk16!
    kernels::nvfp4_lm_head_logits(ws.dflash_norm, target_w.lm_head, S, 1.0f, 0.0f, ws.dflash_logits,
                                  stream, df_sc, /*use_one_term_fp4=*/true);

    // 4. CandidateSelector hidden projection [15, 6656] -> FP32 [15, 256]
    kernels::dflash_bf16_linear_small_b(ws.dflash_norm, df.hidden_projection, S,
                                        dims::kDflashSelectorRank, nullptr, ws.dflash_g_proj,
                                        stream);

    // 5. Exact top-16 unary candidates (with deferred softcap on the 240 winners) -> codebook walk.
    kernels::dflash_topk16(ws.dflash_logits, S, dims::kVocab, ws.dflash_topk_ws,
                           ws.dflash_topk_vals, ws.dflash_topk_ids, stream,
                           target_w.config.output_multiplier,
                           target_w.config.final_logit_softcapping);
    kernels::dflash_select_candidates(
        ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g_proj, df.predecessor_codebook,
        df.successor_codebook, anchor_dev, ws.dflash_frontier, seq_dev, config_dev, S, drafts_out,
        dists_out, stream, tree_alts_out);
}

} // namespace mengine::model
