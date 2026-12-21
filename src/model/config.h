#pragma once

#include "core/model_dims.h"
#include "mengine/types.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mengine::model {

struct ModelConfig {
    std::string architecture;
    std::string model_type;
    std::int32_t hidden_size             = dims::kHidden;
    std::int32_t intermediate_size       = dims::kInter;
    std::int32_t num_hidden_layers       = dims::kLayers;
    std::int32_t num_attention_heads     = dims::kQHeads;
    std::int32_t num_key_value_heads     = dims::kKvHeads;
    std::int32_t head_dim                = dims::kHeadDim;
    std::int32_t vocab_size              = dims::kVocab;
    std::int32_t sliding_window          = dims::kSlidingWindow;
    std::int32_t max_position_embeddings = 1048576;
    float rms_norm_eps                   = dims::kRmsEps;
    float post_norm_eps                  = dims::kPostNormEps;
    float rope_theta                     = dims::kRopeTheta;
    float qk_scale_factor                = dims::kQkScaleFactor;
    float output_multiplier              = dims::kOutputMultiplier;
    float final_logit_softcapping        = dims::kFinalLogitSoftcap;
    std::int32_t bos_token_id            = dims::kBosToken;
    std::int32_t pad_token_id            = dims::kPadToken;
    std::vector<std::int32_t> eos_token_ids{dims::kEosToken, dims::kEotToken};
    ModelSamplingDefaults sampling_defaults = kMuseGlimmerSamplingDefaults;
    bool vision_use_ij_pos_encoding         = true;

    static ModelConfig load(const std::filesystem::path& model_dir);
};

struct DflashConfig {
    std::string architecture;
    std::int32_t hidden_size       = dims::kDflashHidden;
    std::int32_t intermediate_size = dims::kDflashInter;
    std::int32_t num_hidden_layers = dims::kDflashLayers;
    std::int32_t num_q_heads       = dims::kDflashQHeads;
    std::int32_t num_kv_heads      = dims::kDflashKvHeads;
    std::int32_t head_dim          = dims::kDflashHeadDim;
    std::int32_t vocab_size        = dims::kVocab;
    std::int32_t sliding_window    = dims::kDflashSlidingWindow;
    std::int32_t block_size        = dims::kDflashBlockSize;
    std::int32_t mask_token_id     = dims::kDflashMaskToken;
    std::int32_t conv_kernel_size  = dims::kDflashConvTaps;
    std::int32_t conv_group_size   = dims::kDflashConvGroupSize;
    std::int32_t selector_rank     = dims::kDflashSelectorRank;
    std::int32_t selector_top_k    = dims::kDflashSelectorTopK;
    float rms_norm_eps             = dims::kDflashRmsEps;
    float rope_theta               = dims::kDflashRopeTheta;
    bool is_causal                 = false;
    std::array<std::int32_t, dims::kDflashNumTaps> target_layer_ids = dims::kDflashTargetLayers;

    static DflashConfig load(const std::filesystem::path& dflash_dir);
};

} // namespace mengine::model
