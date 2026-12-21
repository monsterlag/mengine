#include "model/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace mengine::model {
namespace {

nlohmann::json read_json_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open config file: " + path.string());
    }
    return nlohmann::json::parse(in);
}

void require_eq(const char* name, std::int64_t got, std::int64_t want) {
    if (got != want) {
        throw std::runtime_error(std::string("unsupported Muse Glimmer 1.5 ") + name + ": got " +
                                 std::to_string(got) + ", expected " + std::to_string(want));
    }
}

void require_near(const char* name, double got, double want, double tol = 1e-4) {
    if (std::fabs(got - want) > tol) {
        throw std::runtime_error(std::string("unsupported Muse Glimmer 1.5 ") + name + ": got " +
                                 std::to_string(got) + ", expected " + std::to_string(want));
    }
}

} // namespace

ModelConfig ModelConfig::load(const std::filesystem::path& model_dir) {
    const auto cfg_path = model_dir / "config.json";
    const auto j        = read_json_file(cfg_path);

    ModelConfig cfg;
    if (j.contains("architectures") && j["architectures"].is_array() &&
        !j["architectures"].empty()) {
        cfg.architecture = j["architectures"][0].get<std::string>();
    }
    cfg.model_type = j.value("model_type", std::string("muse_glimmer"));

    const auto& tc = j.contains("text_config") ? j.at("text_config") : j;
    cfg.hidden_size             = tc.value("hidden_size", dims::kHidden);
    cfg.intermediate_size       = tc.value("intermediate_size", dims::kInter);
    cfg.num_hidden_layers       = tc.value("num_hidden_layers", dims::kLayers);
    cfg.num_attention_heads     = tc.value("num_attention_heads", dims::kQHeads);
    cfg.num_key_value_heads     = tc.value("num_key_value_heads", dims::kKvHeads);
    cfg.head_dim                = tc.value("head_dim", dims::kHeadDim);
    cfg.vocab_size              = tc.value("vocab_size", dims::kVocab);
    cfg.sliding_window          = tc.value("sliding_window", dims::kSlidingWindow);
    cfg.max_position_embeddings = tc.value("max_position_embeddings", 1048576);
    cfg.rms_norm_eps            = tc.value("rms_norm_eps", dims::kRmsEps);
    cfg.post_norm_eps           = tc.value("post_norm_eps", dims::kPostNormEps);
    cfg.qk_scale_factor         = tc.value("qk_scale_factor", dims::kQkScaleFactor);
    cfg.output_multiplier       = tc.value("output_multiplier", dims::kOutputMultiplier);
    cfg.final_logit_softcapping = tc.value("final_logit_softcapping", dims::kFinalLogitSoftcap);
    cfg.bos_token_id            = tc.value("bos_token_id", dims::kBosToken);
    cfg.pad_token_id            = tc.value("pad_token_id", dims::kPadToken);
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        cfg.rope_theta = tc["rope_parameters"].value("rope_theta", dims::kRopeTheta);
    } else if (tc.contains("rope_theta")) {
        cfg.rope_theta = tc["rope_theta"].get<float>();
    }

    require_eq("hidden_size", cfg.hidden_size, dims::kHidden);
    require_eq("intermediate_size", cfg.intermediate_size, dims::kInter);
    require_eq("num_hidden_layers", cfg.num_hidden_layers, dims::kLayers);
    require_eq("num_attention_heads", cfg.num_attention_heads, dims::kQHeads);
    require_eq("num_key_value_heads", cfg.num_key_value_heads, dims::kKvHeads);
    require_eq("head_dim", cfg.head_dim, dims::kHeadDim);
    require_eq("vocab_size", cfg.vocab_size, dims::kVocab);
    require_eq("sliding_window", cfg.sliding_window, dims::kSlidingWindow);
    require_near("rms_norm_eps", cfg.rms_norm_eps, dims::kRmsEps, 1e-6);
    require_near("post_norm_eps", cfg.post_norm_eps, dims::kPostNormEps, 1e-9);
    require_near("qk_scale_factor", cfg.qk_scale_factor, dims::kQkScaleFactor, 1e-3);
    require_near("final_logit_softcapping", cfg.final_logit_softcapping, dims::kFinalLogitSoftcap,
                 1e-3);

    // Validate hybrid layer pattern matches [Local, Local, Local, Global] x 13.
    if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
        const auto& lt = tc["layer_types"];
        require_eq("layer_types.size", std::int64_t(lt.size()), dims::kLayers);
        for (std::int32_t i = 0; i < dims::kLayers; ++i) {
            const std::string t = lt[std::size_t(i)].get<std::string>();
            const bool want_global = dims::is_global_layer(i);
            const bool got_global  = (t == "full_attention");
            if (got_global != want_global) {
                throw std::runtime_error("unexpected layer_types[" + std::to_string(i) + "] = " + t);
            }
        }
    }

    // Parse generation_config.json if present for EOS list and sampling defaults.
    const auto gen_path = model_dir / "generation_config.json";
    if (std::filesystem::exists(gen_path)) {
        const auto gj = read_json_file(gen_path);
        if (gj.contains("eos_token_id")) {
            cfg.eos_token_ids.clear();
            const auto& eos = gj["eos_token_id"];
            if (eos.is_array()) {
                for (const auto& v : eos) cfg.eos_token_ids.push_back(v.get<std::int32_t>());
            } else if (eos.is_number_integer()) {
                cfg.eos_token_ids.push_back(eos.get<std::int32_t>());
            }
        }
        SamplingPreset preset = kMuseGlimmerSamplingDefaults.thinking;
        if (gj.contains("temperature") && gj["temperature"].is_number()) {
            preset.temperature = gj["temperature"].get<float>();
        }
        if (gj.contains("top_p") && gj["top_p"].is_number()) {
            preset.top_p = gj["top_p"].get<float>();
        }
        if (gj.contains("top_k") && gj["top_k"].is_number_integer()) {
            preset.top_k = std::clamp(gj["top_k"].get<std::int32_t>(), 1, 64);
        }
        cfg.sampling_defaults.thinking     = preset;
        cfg.sampling_defaults.non_thinking = preset;
    }
    if (cfg.eos_token_ids.empty()) {
        cfg.eos_token_ids = {dims::kEosToken, dims::kEotToken};
    }

    if (j.contains("vision_config") && j["vision_config"].is_object()) {
        cfg.vision_use_ij_pos_encoding = j["vision_config"].value("use_ij_pos_encoding", true);
    }

    return cfg;
}

DflashConfig DflashConfig::load(const std::filesystem::path& dflash_dir) {
    const auto j = read_json_file(dflash_dir / "config.json");
    DflashConfig cfg;
    if (j.contains("architectures") && j["architectures"].is_array() &&
        !j["architectures"].empty()) {
        cfg.architecture = j["architectures"][0].get<std::string>();
    }
    cfg.hidden_size       = j.value("hidden_size", dims::kDflashHidden);
    cfg.intermediate_size = j.value("intermediate_size", dims::kDflashInter);
    cfg.num_hidden_layers = j.value("num_hidden_layers", dims::kDflashLayers);
    cfg.num_q_heads       = j.value("num_attention_heads", dims::kDflashQHeads);
    cfg.num_kv_heads      = j.value("num_key_value_heads", dims::kDflashKvHeads);
    cfg.head_dim          = j.value("head_dim", dims::kDflashHeadDim);
    cfg.vocab_size        = j.value("vocab_size", dims::kVocab);
    cfg.sliding_window    = j.value("sliding_window", dims::kDflashSlidingWindow);
    cfg.rms_norm_eps      = j.value("rms_norm_eps", dims::kDflashRmsEps);
    cfg.is_causal         = j.value("is_causal", false);
    if (j.contains("rope_parameters") && j["rope_parameters"].is_object()) {
        cfg.rope_theta = j["rope_parameters"].value("rope_theta", dims::kDflashRopeTheta);
    }
    if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
        const auto& dc      = j["dflash_config"];
        cfg.block_size      = dc.value("block_size", dims::kDflashBlockSize);
        cfg.mask_token_id   = dc.value("mask_token_id", dims::kDflashMaskToken);
        cfg.conv_kernel_size = dc.value("conv_kernel_size", dims::kDflashConvTaps);
        cfg.conv_group_size = dc.value("conv_group_size", dims::kDflashConvGroupSize);
        cfg.selector_rank   = dc.value("selector_rank", dims::kDflashSelectorRank);
        cfg.selector_top_k  = dc.value("selector_top_k", dims::kDflashSelectorTopK);
        if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
            const auto& tids = dc["target_layer_ids"];
            require_eq("dflash target_layer_ids.size", std::int64_t(tids.size()),
                       dims::kDflashNumTaps);
            for (std::size_t i = 0; i < dims::kDflashNumTaps; ++i) {
                cfg.target_layer_ids[i] = tids[i].get<std::int32_t>();
                require_eq("dflash target_layer_id", cfg.target_layer_ids[i],
                           dims::kDflashTargetLayers[i]);
            }
        }
    }

    require_eq("dflash hidden_size", cfg.hidden_size, dims::kDflashHidden);
    require_eq("dflash intermediate_size", cfg.intermediate_size, dims::kDflashInter);
    require_eq("dflash num_hidden_layers", cfg.num_hidden_layers, dims::kDflashLayers);
    require_eq("dflash num_attention_heads", cfg.num_q_heads, dims::kDflashQHeads);
    require_eq("dflash num_key_value_heads", cfg.num_kv_heads, dims::kDflashKvHeads);
    require_eq("dflash head_dim", cfg.head_dim, dims::kDflashHeadDim);
    require_eq("dflash block_size", cfg.block_size, dims::kDflashBlockSize);
    require_eq("dflash conv_kernel_size", cfg.conv_kernel_size, dims::kDflashConvTaps);
    require_eq("dflash conv_group_size", cfg.conv_group_size, dims::kDflashConvGroupSize);
    require_eq("dflash selector_rank", cfg.selector_rank, dims::kDflashSelectorRank);
    require_eq("dflash selector_top_k", cfg.selector_top_k, dims::kDflashSelectorTopK);
    return cfg;
}

} // namespace mengine::model
