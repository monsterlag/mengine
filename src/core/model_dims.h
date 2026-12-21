#pragma once

// Exact fixed dimensions of Meta Muse Glimmer 1.5 (30B dense multimodal model, text backbone +
// official DFlash-2 speculative drafter).
// Verified against meta-models/Muse-Glimmer-1.5-30B-NVFP4/config.json,
// qat_quantization_spec.json, and huggingface/transformers modeling_muse_glimmer.py.
#include <array>
#include <cstdint>

namespace mengine::dims {

// -------------------------------------------------------------------------- Text Backbone
inline constexpr int32_t kHidden = 6656;            // 52 * 128
inline constexpr int32_t kInter  = 19968;           // 156 * 128 (3 * kHidden)
inline constexpr int32_t kLayers = 52;
inline constexpr int32_t kVocab  = 202048;          // 3157 * 64 (200,000 BPE + 2,048 special)
inline constexpr int32_t kVocabPad128 = 202112;     // 1579 * 128

// Norms: input_layernorm & pre_feedforward_layernorm use kRmsEps (centered 1+w);
// post_attention_layernorm & post_feedforward_layernorm use kPostNormEps (centered 1+w);
// final language_model.norm uses kRmsEps (plain w, NOT 1+w);
// embed_norm & qk_norm use kRmsEps (weightless).
inline constexpr float kRmsEps      = 1e-5f;
inline constexpr float kPostNormEps = 1e-8f;

// Hybrid attention pattern: [Local, Local, Local, Global] x 13 = 52 layers.
// Global NoPE layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51 (13 layers).
// Local SWA-2048 RoPE layers: all other 39 layers.
inline constexpr int32_t kGlobalInterval = 4;
inline constexpr int32_t kGlobalLayers   = 13;
inline constexpr int32_t kLocalLayers    = 39;

constexpr bool is_global_layer(int32_t layer) noexcept {
    return ((layer + 1) % kGlobalInterval) == 0;
}
constexpr bool is_local_layer(int32_t layer) noexcept { return !is_global_layer(layer); }
constexpr int32_t global_index(int32_t layer) noexcept { return layer / kGlobalInterval; }
constexpr int32_t local_index(int32_t layer) noexcept { return layer - layer / kGlobalInterval; }

// Attention geometry (GQA 16:1 with sigmoid output gate).
inline constexpr int32_t kQHeads        = 32;
inline constexpr int32_t kKvHeads       = 2;
inline constexpr int32_t kGqaGroup      = kQHeads / kKvHeads;  // 16
inline constexpr int32_t kHeadDim       = 128;
inline constexpr int32_t kQDim          = kQHeads * kHeadDim;  // 4096
inline constexpr int32_t kKvDim         = kKvHeads * kHeadDim; // 256
inline constexpr int32_t kGateDim       = kQHeads * kHeadDim;  // 4096
inline constexpr int32_t kQkvgDim       = kQDim + 2 * kKvDim + kGateDim; // 8704
inline constexpr int32_t kSlidingWindow = 2048;                // attends [max(0, pos-2047), pos]
inline constexpr int32_t kSwaRingCap    = 4096;                // 2x window: prevents speculative verify overwrite & enables 2048-tok rewind
inline constexpr float kRopeTheta       = 500000.0f;
inline constexpr float kQkScaleFactor   = 3.87f;
// Effective softmax scale = qk_scale_factor / sqrt(head_dim) = 3.87 / sqrt(128).
inline constexpr float kAttnScale = 0.34206290357184304f;

// Logit scaling & softcapping: T * tanh((logits * output_multiplier) / T).
inline constexpr float kOutputMultiplier  = 0.19611613513818404f; // 1 / sqrt(26)
inline constexpr float kFinalLogitSoftcap = 20.0f;

// Special token IDs (from tokenizer_config.json / generation_config.json).
inline constexpr int32_t kBosToken     = 200000; // <|begin_of_text|>
inline constexpr int32_t kEosToken     = 200001; // <|end_of_text|>
inline constexpr int32_t kEomToken     = 200007; // <|eom|>
inline constexpr int32_t kEotToken     = 200008; // <|eot|>
inline constexpr int32_t kPadToken     = 200018; // <|finetune_right_pad|>
inline constexpr int32_t kStartToken      = 200022; // <|start|>
inline constexpr int32_t kMessageToken    = 200023; // <|message|>
inline constexpr int32_t kImageStartToken = 200080; // <|image_start|>
inline constexpr int32_t kImageEndToken   = 200081; // <|image_end|>
inline constexpr int32_t kVideoToken      = 200091; // <|video|>
inline constexpr int32_t kImageToken      = 200092; // <|patch|>

// -------------------------------------------------------------------------- Vision Tower
// Verified against meta-models/Muse-Glimmer-1.5-30B-NVFP4/config.json, processor_config.json,
// and huggingface/transformers#52262 (use_ij_pos_encoding=true).
inline constexpr int32_t kVisionHidden        = 1536; // 16 * 96
inline constexpr int32_t kVisionInter         = 8960;
inline constexpr int32_t kVisionLayers        = 50;
inline constexpr int32_t kVisionHeads         = 16;
inline constexpr int32_t kVisionHeadDim       = 96;
inline constexpr int32_t kVisionQkvDim        = 3 * kVisionHidden; // 4608
inline constexpr int32_t kVisionPatchSize     = 14;
inline constexpr int32_t kVisionTemporalPatch = 2;
inline constexpr int32_t kVisionPatchDim      = kVisionTemporalPatch * 3 * kVisionPatchSize * kVisionPatchSize; // 1176
inline constexpr int32_t kVisionPosGrid       = 32;
inline constexpr int32_t kVisionPosTable      = kVisionPosGrid * kVisionPosGrid; // 1024
inline constexpr int32_t kVisionWindowPatches = 32; // window_size = 32 * 14 = 448
inline constexpr int32_t kVisionMergeSize     = 2;
inline constexpr int32_t kVisionMergeUnit     = kVisionMergeSize * kVisionMergeSize; // 4
inline constexpr int32_t kVisionOutHidden     = kVisionHidden * kVisionMergeUnit;    // 6144
inline constexpr int32_t kVisionAdapterHidden = 4096;
inline constexpr int32_t kVisionMaxTokens     = 4096; // max merged visual tokens per image
inline constexpr float kVisionLayerNormEps    = 1e-5f;
inline constexpr float kVisionRopeTheta       = 10000.0f;

// 50 layers: full_attention on layers {3, 7, 11, ..., 47, 49}; window_attention on all others.
constexpr bool is_vision_full_layer(int32_t layer) noexcept {
    return (((layer + 1) % 4) == 0) || (layer == kVisionLayers - 1);
}

// Decode/verify step widths captured as CUDA graphs (anchor + up to 15 drafts = 16 tokens).
inline constexpr int32_t kMaxStepTokens = 16;
inline constexpr int32_t kMaxGraphWidth = 16;
inline constexpr int32_t kMaxDrafts     = kMaxStepTokens - 1;  // 15

// -------------------------------------------------------------------------- DFlash-2 Drafter
// Verified against meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json.
inline constexpr int32_t kDflashLayers        = 5;
inline constexpr int32_t kDflashNumTaps       = 5;
inline constexpr std::array<int32_t, kDflashNumTaps> kDflashTargetLayers = {1, 13, 25, 37, 49};
inline constexpr int32_t kDflashHidden        = 6656;
inline constexpr int32_t kDflashInter         = 19968;
inline constexpr int32_t kDflashQHeads        = 32;
inline constexpr int32_t kDflashKvHeads       = 8;
inline constexpr int32_t kDflashHeadDim       = 128;
inline constexpr int32_t kDflashQDim          = kDflashQHeads * kDflashHeadDim;   // 4096
inline constexpr int32_t kDflashKvDim         = kDflashKvHeads * kDflashHeadDim;  // 1024
inline constexpr int32_t kDflashQkvDim        = kDflashQDim + 2 * kDflashKvDim;   // 6144
inline constexpr int32_t kDflashFcIn          = kDflashNumTaps * kDflashHidden;   // 33280
inline constexpr int32_t kDflashBlockSize     = 16;
inline constexpr int32_t kDflashDraftSlots    = kDflashBlockSize - 1;             // 15
inline constexpr int32_t kDflashMaskToken     = 201818;
inline constexpr int32_t kDflashConvTaps      = 2;
inline constexpr int32_t kDflashConvGroupSize = 16;
inline constexpr int32_t kDflashConvGroups    = kDflashHidden / kDflashConvGroupSize; // 416
inline constexpr int32_t kDflashConvProjOut   = 2 * kDflashConvTaps * kDflashConvGroups; // 1664
inline constexpr int32_t kDflashSelectorRank  = 256;
inline constexpr int32_t kDflashSelectorTopK  = 16;
inline constexpr int32_t kDflashSlidingWindow = 2048;
inline constexpr int32_t kDflashRingCap       = 4096; // 2x window: prevents rewind/speculative overwrite
inline constexpr float kDflashRopeTheta       = 500000.0f;
inline constexpr float kDflashRmsEps          = 1e-5f;

}  // namespace mengine::dims
