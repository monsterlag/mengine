// mengine-profile: layer-by-layer CUDA event micro-profiler AND exact PyTorch reference
// logit / tap / DFlash-2 candidate dumper for Meta Muse Glimmer 1.5.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "kernels/nvfp4/nvfp4.h"
#include "model/forward.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "serve/cli_common.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace mengine;
using namespace mengine::model;
using json = nlohmann::json;

struct CudaTimer {
    cudaEvent_t a = nullptr, b = nullptr;
    CudaTimer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~CudaTimer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return double(ms) * 1000.0;
    }
};

struct ProfileOptions {
    bool help_requested = false;
    EngineOptions engine;
    int prefill_len         = 512;
    int iters               = 5;
    std::vector<int> step_ts = {1, 4, 8, 16};
    bool dump_reference     = false;
    std::vector<std::int32_t> dump_tokens;
    std::filesystem::path dump_out;
    serve::LogLevel log_level = serve::LogLevel::Warning;
};

std::vector<std::int32_t> parse_csv_i32(std::string_view s) {
    std::vector<std::int32_t> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t c = s.find(',', pos);
        const std::string t(
            s.substr(pos, c == std::string_view::npos ? std::string_view::npos : c - pos));
        out.push_back(std::stoi(t));
        if (c == std::string_view::npos) break;
        pos = c + 1;
    }
    return out;
}

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " --model-dir PATH [options]\n"
           "\nProfiler options:\n"
           "  --prefill-len N           context depth before profiling steps (default 512)\n"
           "  --iters N                 measured iterations per T (default 5)\n"
           "  --step-ts LIST            comma-separated decode/verify step sizes (default 1,4,8,16)\n"
           "  --dump-tokens IDS_CSV     dump exact target logits, tap norms & DFlash-2 candidates\n"
           "  --dump-out FILE           write dump JSON to FILE (default stdout)\n"
           "  --log-level LEVEL         log verbosity (default warning)\n"
           "\nEngine:\n" +
           serve::engine_flags_usage();
}

ProfileOptions parse_args(int argc, char** argv) {
    ProfileOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const serve::RequireValue val = [&](const char* f) -> const char* {
            if (++i >= argc) throw std::invalid_argument(std::string(f) + " needs a value");
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            o.help_requested = true;
            return o;
        }
        if (serve::parse_engine_flag(arg, val, o.engine)) continue;
        if (arg == "--prefill-len") {
            o.prefill_len = serve::parse_nonnegative_int(val("--prefill-len"), "prefill-len");
        } else if (arg == "--iters") {
            o.iters = std::max(1, serve::parse_nonnegative_int(val("--iters"), "iters"));
        } else if (arg == "--step-ts") {
            o.step_ts = parse_csv_i32(val("--step-ts"));
        } else if (arg == "--dump-tokens") {
            o.dump_reference = true;
            o.dump_tokens    = parse_csv_i32(val("--dump-tokens"));
        } else if (arg == "--dump-out") {
            o.dump_out = val("--dump-out");
        } else if (arg == "--log-level") {
            o.log_level = serve::parse_log_level(val("--log-level"));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    serve::validate_engine_options(o.engine);
    return o;
}

void run_dump_reference(ModelRuntime& rt, const std::vector<std::int32_t>& tokens,
                        const std::filesystem::path& out_path) {
    if (tokens.empty()) throw std::invalid_argument("--dump-tokens must be non-empty");
    cudaStream_t s     = rt.device().stream;
    const auto& w      = rt.weights();
    auto& st           = rt.state();
    auto& ws           = rt.workspace();
    const std::int32_t T = static_cast<std::int32_t>(tokens.size());

    rt.reset();
    st.ensure_capacity(T + 32);

    // Run target forward pass on the exact token list (capture DFlash taps too).
    std::vector<std::int32_t> h_toks = tokens;
    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, h_toks.data(), sizeof(std::int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, s));

    // Also run token-by-token? No: dump BOTH single-pass prefill logits AND incremental decode logits!
    auto extract_top = [&](const float* dev_logits, int row, int topk) {
        std::vector<float> h(dims::kVocab);
        CUDA_CHECK(cudaMemcpy(h.data(), dev_logits + std::size_t(row) * dims::kVocab,
                              sizeof(float) * dims::kVocab, cudaMemcpyDeviceToHost));
        std::vector<int> idx(dims::kVocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int a, int b) { return h[a] > h[b]; });
        json top = json::array();
        for (int i = 0; i < topk; ++i) {
            top.push_back({{"id", idx[i]}, {"logit", h[idx[i]]}});
        }
        double sum_sq = 0.0;
        for (float v : h) sum_sq += double(v) * double(v);
        return std::make_pair(top, std::sqrt(sum_sq / double(dims::kVocab)));
    };

    TargetForwardOptions opts;
    opts.T                   = T;
    opts.pos0_host           = 0;
    opts.logit_rows          = 1;
    opts.capture_dflash_taps = rt.has_dflash();
    opts.use_w4a4_mlp        = rt.options().use_w4a4_mlp;
    forward_target(w, st, ws, ws.token_ids, opts, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto [top20, logit_rms] = extract_top(ws.logits, 0, 20);
    const std::int32_t anchor_id = top20[0]["id"].get<std::int32_t>();

    // Also read back last-token residual norm and tap norms.
    std::vector<__nv_bfloat16> h_res(dims::kHidden);
    CUDA_CHECK(cudaMemcpy(h_res.data(), ws.residual + std::size_t(T - 1) * dims::kHidden,
                          sizeof(__nv_bfloat16) * dims::kHidden, cudaMemcpyDeviceToHost));
    double res_sq = 0.0;
    for (auto v : h_res) {
        const float f = __bfloat162float(v);
        res_sq += double(f) * double(f);
    }

    json j;
    j["tokens"]       = tokens;
    j["kv_cache"]     = std::string(kv_cache_storage_name(rt.options().kv_cache));
    j["use_w4a4_mlp"] = rt.options().use_w4a4_mlp;
    j["target"]       = {
        {"last_residual_rms", std::sqrt(res_sq / double(dims::kHidden))},
        {"logit_rms", logit_rms},
        {"top20", top20},
    };

    if (rt.has_dflash()) {
        const auto& df = *rt.dflash_weights();
        // Read tap RMS for each of the 5 captured taps at last row T-1.
        std::vector<__nv_bfloat16> h_taps(dims::kDflashFcIn);
        CUDA_CHECK(cudaMemcpy(h_taps.data(),
                              ws.dflash_taps + std::size_t(T - 1) * dims::kDflashFcIn,
                              sizeof(__nv_bfloat16) * dims::kDflashFcIn, cudaMemcpyDeviceToHost));
        json tap_rms = json::array();
        for (int t = 0; t < dims::kDflashNumTaps; ++t) {
            double sq = 0.0;
            for (int c = 0; c < dims::kHidden; ++c) {
                const float f = __bfloat162float(h_taps[std::size_t(t) * dims::kHidden + c]);
                sq += double(f) * double(f);
            }
            tap_rms.push_back(std::sqrt(sq / double(dims::kHidden)));
        }

        // Project context KV rings and draft 15 tokens starting from anchor_id at pos = T.
        forward_dflash_context(df, st, ws, T, 0, nullptr, nullptr, s);

        std::int32_t* d_anchor = nullptr;
        std::int32_t* d_pos0   = nullptr;
        std::int32_t* d_add    = nullptr;
        std::uint32_t* d_seq   = nullptr;
        kernels::SamplingConfig* d_cfg = nullptr;
        std::int32_t* d_drafts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_anchor, sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pos0, sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(&d_add, sizeof(std::int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seq, sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cfg, sizeof(kernels::SamplingConfig)));
        CUDA_CHECK(cudaMalloc(&d_drafts, sizeof(std::int32_t) * dims::kDflashDraftSlots));

        const std::int32_t h_pos0 = 0;
        const std::int32_t h_add  = T;
        const std::uint32_t h_seq = 0;
        kernels::SamplingConfig h_cfg{};
        h_cfg.temperature = 0.0F;
        h_cfg.top_k       = 1;
        h_cfg.top_p       = 1.0F;
        CUDA_CHECK(cudaMemcpy(d_anchor, &anchor_id, sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos0, &h_pos0, sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_add, &h_add, sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq, &h_seq, sizeof(std::uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cfg, &h_cfg, sizeof(h_cfg), cudaMemcpyHostToDevice));

        forward_dflash_draft(w, df, st, ws, d_anchor, d_pos0, d_add, d_seq, d_cfg, d_drafts,
                             nullptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<std::int32_t> h_drafts(dims::kDflashDraftSlots);
        std::vector<float> h_topk_vals(dims::kDflashDraftSlots * dims::kDflashSelectorTopK);
        std::vector<std::int32_t> h_topk_ids(dims::kDflashDraftSlots * dims::kDflashSelectorTopK);
        std::vector<__nv_bfloat16> h_df_norm(dims::kDflashDraftSlots * dims::kHidden);
        CUDA_CHECK(cudaMemcpy(h_drafts.data(), d_drafts, sizeof(std::int32_t) * h_drafts.size(),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_topk_vals.data(), ws.dflash_topk_vals,
                              sizeof(float) * h_topk_vals.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_topk_ids.data(), ws.dflash_topk_ids,
                              sizeof(std::int32_t) * h_topk_ids.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_df_norm.data(), ws.dflash_norm,
                              sizeof(__nv_bfloat16) * h_df_norm.size(), cudaMemcpyDeviceToHost));

        // Also compute ctx_hidden last-row RMS
        std::vector<__nv_bfloat16> h_ctx(dims::kHidden);
        CUDA_CHECK(cudaMemcpy(h_ctx.data(), ws.dflash_ctx_hidden + std::size_t(T - 1) * dims::kHidden,
                              sizeof(__nv_bfloat16) * dims::kHidden, cudaMemcpyDeviceToHost));
        double ctx_sq = 0.0;
        for (auto v : h_ctx) {
            const float f = __bfloat162float(v);
            ctx_sq += double(f) * double(f);
        }

        json slots = json::array();
        for (int slot = 0; slot < dims::kDflashDraftSlots; ++slot) {
            double hsq = 0.0;
            for (int c = 0; c < dims::kHidden; ++c) {
                const float f = __bfloat162float(h_df_norm[std::size_t(slot) * dims::kHidden + c]);
                hsq += double(f) * double(f);
            }
            json tk = json::array();
            for (int k = 0; k < 5; ++k) {
                const std::size_t idx = std::size_t(slot) * dims::kDflashSelectorTopK + std::size_t(k);
                tk.push_back({{"id", h_topk_ids[idx]}, {"logit", h_topk_vals[idx]}});
            }
            slots.push_back({
                {"slot", slot},
                {"selected_id", h_drafts[std::size_t(slot)]},
                {"norm_rms", std::sqrt(hsq / double(dims::kHidden))},
                {"top5_unary", tk},
            });
        }

        j["dflash"] = {
            {"anchor_id", anchor_id},
            {"tap_rms", tap_rms},
            {"ctx_hidden_last_rms", std::sqrt(ctx_sq / double(dims::kHidden))},
            {"selected_drafts", h_drafts},
            {"slots", slots},
        };

        cudaFree(d_anchor);
        cudaFree(d_pos0);
        cudaFree(d_add);
        cudaFree(d_seq);
        cudaFree(d_cfg);
        cudaFree(d_drafts);
    }

    // Also run T=1 incremental decode of the same sequence to compare prefill-vs-decode!
    if (T >= 2) {
        rt.reset();
        for (int pos = 0; pos < T; ++pos) {
            const std::int32_t tok = tokens[std::size_t(pos)];
            CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, &tok, sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, s));
            TargetForwardOptions step_opts;
            step_opts.T          = 1;
            step_opts.pos0_host  = pos;
            step_opts.logit_rows = (pos + 1 == T) ? 1 : 0;
            step_opts.use_w4a4_mlp = rt.options().use_w4a4_mlp;
            forward_target(w, st, ws, ws.token_ids, step_opts, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        auto [dec_top20, dec_rms] = extract_top(ws.logits, 0, 20);
        j["target_t1_incremental"] = {
            {"logit_rms", dec_rms},
            {"top20", dec_top20},
        };
    }

    const std::string dump_str = j.dump(2) + "\n";
    if (out_path.empty()) {
        std::cout << dump_str;
    } else {
        std::ofstream f(out_path);
        if (!f || !(f << dump_str)) throw std::runtime_error("cannot write " + out_path.string());
    }
}

void profile_target_step(ModelRuntime& rt, std::int32_t T, int iters) {
    cudaStream_t s = rt.device().stream;
    const auto& w  = rt.weights();
    auto& st       = rt.state();
    auto& ws       = rt.workspace();
    const std::int32_t pos0 = rt.position();
    st.ensure_capacity(pos0 + T + 32);

    std::vector<std::int32_t> h_toks(std::size_t(T), 100);
    CUDA_CHECK(cudaMemcpy(ws.token_ids, h_toks.data(), sizeof(std::int32_t) * std::size_t(T),
                          cudaMemcpyHostToDevice));

    TargetForwardOptions opts;
    opts.T                   = T;
    opts.pos0_host           = pos0;
    opts.logit_rows          = T;
    opts.capture_dflash_taps = rt.has_dflash();
    opts.use_w4a4_mlp        = rt.options().use_w4a4_mlp;

    // Warmup
    for (int w_it = 0; w_it < 2; ++w_it) {
        forward_target(w, st, ws, ws.token_ids, opts, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    CudaTimer timer;
    // Measure whole step first (no per-kernel sync overhead)
    double whole_us = 0.0;
    for (int it = 0; it < iters; ++it) {
        whole_us += timer.measure_us(s, [&] {
            forward_target(w, st, ws, ws.token_ids, opts, s);
        });
    }
    whole_us /= double(iters);

    // Measure stage-by-stage breakdown
    std::map<std::string, double> us;
    for (int it = 0; it < iters; ++it) {
        us["01_embed_norm"] += timer.measure_us(s, [&] {
            kernels::nvfp4_embed_gather(w.embed_tokens, ws.token_ids, T, true,
                                        w.config.rms_norm_eps, ws.residual, s);
            kernels::rmsnorm_bf16(ws.residual, w.layers[0].input_layernorm_f32, T,
                                  w.config.rms_norm_eps, ws.norm_out, s);
        });

        const kernels::Nvfp4ActScratch* prof_sc = ws.has_nvfp4_scratch ? &ws.nvfp4_scratch : nullptr;
        for (std::int32_t l = 0; l < dims::kLayers; ++l) {
            const auto& lw = w.layers[std::size_t(l)];
            us["02_qkvg_proj_x52"] += timer.measure_us(s, [&] {
                kernels::nvfp4_qkvg_proj(ws.norm_out, lw.qkvg, T, ws.q, ws.k, ws.v, ws.gate,
                                         prof_sc, s);
            });
            if (dims::is_local_layer(l)) {
                const auto& swa = st.swa_layer(dims::local_index(l));
                us["03a_local_qk_rope_x39"] += timer.measure_us(s, [&] {
                    kernels::qk_norm_rope_local(ws.q, ws.k, ws.v, swa, T, pos0, nullptr, true, s);
                });
                us["03b_local_swa_attn_x39"] += timer.measure_us(s, [&] {
                    kernels::attention_local_swa(ws.q, nullptr, nullptr, ws.gate, swa, T, pos0,
                                                 nullptr, ws.attn_out, ws.attn_decode_ws, s);
                });
            } else {
                const auto& gkv = st.global_layer(dims::global_index(l));
                us["04a_global_qk_kv_x13"] += timer.measure_us(s, [&] {
                    kernels::qk_norm_global_kv_write(ws.q, ws.k, ws.v, gkv, T, pos0, nullptr, s);
                });
                us["04b_global_nope_attn_x13"] += timer.measure_us(s, [&] {
                    kernels::attention_global_nope(ws.q, ws.gate, gkv, T, pos0, nullptr,
                                                   ws.attn_out, ws.attn_decode_ws, s);
                });
            }
            us["05_o_proj_x52"] += timer.measure_us(s, [&] {
                kernels::nvfp4_linear_bf16(ws.attn_out, lw.o_proj, T, ws.sub_out, false, prof_sc,
                                           s);
            });
            us["06_sandwich1_norm_x52"] += timer.measure_us(s, [&] {
                kernels::post_norm_add_pre_norm_bf16(
                    ws.sub_out, lw.post_attention_layernorm_f32, w.config.post_norm_eps,
                    ws.residual, lw.pre_feedforward_layernorm_f32, w.config.rms_norm_eps,
                    ws.norm_out, T, nullptr, -1, 0, nullptr, s);
            });
            us["07_mlp_gate_up_swiglu_x52"] += timer.measure_us(s, [&] {
                kernels::nvfp4_gate_up_swiglu(ws.norm_out, lw.gate_up, T, ws.mlp_mid,
                                              opts.use_w4a4_mlp && (T > 16), prof_sc, s);
            });
            us["08_mlp_down_proj_x52"] += timer.measure_us(s, [&] {
                kernels::nvfp4_linear_bf16(ws.mlp_mid, lw.down_proj, T, ws.sub_out,
                                           opts.use_w4a4_mlp && (T > 16), prof_sc, s);
            });
            const bool is_tap = (l % 12 == 0) && (l <= 48);
            const float* next_w = (l + 1 < dims::kLayers)
                                      ? w.layers[std::size_t(l + 1)].input_layernorm_f32
                                      : w.final_norm_f32;
            us["09_sandwich2_norm_x52"] += timer.measure_us(s, [&] {
                kernels::post_norm_add_pre_norm_bf16(
                    ws.sub_out, lw.post_feedforward_layernorm_f32, w.config.post_norm_eps,
                    ws.residual, next_w, w.config.rms_norm_eps, ws.norm_out, T,
                    (rt.has_dflash() && is_tap) ? ws.dflash_taps : nullptr, is_tap ? (l / 12) : -1,
                    0, nullptr, s);
            });
        }

        us["10_lm_head"] += timer.measure_us(s, [&] {
            kernels::nvfp4_lm_head_logits(ws.norm_out, w.lm_head, T, w.config.output_multiplier,
                                          w.config.final_logit_softcapping, ws.logits, s, prof_sc);
        });
    }

    double sum_us = 0.0;
    for (auto& [k, v] : us) {
        v /= double(iters);
        sum_us += v;
    }

    std::cout << "\n=== Target Step Breakdown (T=" << T << ", ctx=" << pos0
              << ", whole=" << std::fixed << std::setprecision(2) << (whole_us / 1000.0)
              << " ms, sum=" << (sum_us / 1000.0) << " ms) ===\n";
    for (const auto& [k, v] : us) {
        std::cout << "  " << std::left << std::setw(28) << k << std::right << std::setw(8)
                  << std::setprecision(1) << v << " us  (" << std::setw(5)
                  << (100.0 * v / sum_us) << "%)\n";
    }
}

void profile_dflash(ModelRuntime& rt, int iters) {
    if (!rt.has_dflash()) return;
    cudaStream_t s       = rt.device().stream;
    const auto& w        = rt.weights();
    const auto& df       = *rt.dflash_weights();
    auto& st             = rt.state();
    auto& ws             = rt.workspace();
    const std::int32_t pos0 = rt.position();
    constexpr std::int32_t B = dims::kDflashBlockSize;
    constexpr std::int32_t S = dims::kDflashDraftSlots;

    std::int32_t *d_anchor = nullptr, *d_pos0 = nullptr, *d_add = nullptr, *d_drafts = nullptr;
    std::uint32_t* d_seq = nullptr;
    kernels::SamplingConfig* d_cfg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_anchor, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos0, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_add, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq, sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cfg, sizeof(kernels::SamplingConfig)));
    CUDA_CHECK(cudaMalloc(&d_drafts, sizeof(std::int32_t) * S));

    const std::int32_t h_anchor = 100, h_add = 4;
    const std::uint32_t h_seq = 0;
    kernels::SamplingConfig h_cfg{};
    h_cfg.temperature = 0.0F;
    CUDA_CHECK(cudaMemcpy(d_anchor, &h_anchor, sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos0, &pos0, sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_add, &h_add, sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq, &h_seq, sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfg, &h_cfg, sizeof(h_cfg), cudaMemcpyHostToDevice));

    // Warmup
    for (int i = 0; i < 2; ++i) {
        forward_dflash_context(df, st, ws, 16, pos0, d_pos0, d_add, s);
        forward_dflash_draft(w, df, st, ws, d_anchor, d_pos0, d_add, d_seq, d_cfg, d_drafts,
                             nullptr, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    CudaTimer timer;
    double whole_ctx_us = 0.0, whole_draft_us = 0.0;
    for (int it = 0; it < iters; ++it) {
        whole_ctx_us += timer.measure_us(s, [&] {
            forward_dflash_context(df, st, ws, 16, pos0, d_pos0, d_add, s);
        });
        whole_draft_us += timer.measure_us(s, [&] {
            forward_dflash_draft(w, df, st, ws, d_anchor, d_pos0, d_add, d_seq, d_cfg, d_drafts,
                                 nullptr, s);
        });
    }
    whole_ctx_us /= double(iters);
    whole_draft_us /= double(iters);

    std::map<std::string, double> us;
    for (int it = 0; it < iters; ++it) {
        us["01_ctx_fc_norm_T16"] += timer.measure_us(s, [&] {
            kernels::nvfp4_linear_bf16(ws.dflash_taps, df.fc, 16, ws.norm_out, false, nullptr, s);
            kernels::rmsnorm_bf16(ws.norm_out, df.hidden_norm_f32, 16, df.config.rms_norm_eps,
                                  ws.dflash_ctx_hidden, s);
        });
        us["02_ctx_kv_x5_T16"] += timer.measure_us(s, [&] {
            for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
                const auto& lw = df.layers[std::size_t(l)];
                kernels::nvfp4_linear_bf16(ws.dflash_ctx_hidden, lw.kv, 16, ws.dflash_ctx_kv, false,
                                           nullptr, s);
                kernels::dflash_context_kv_write(ws.dflash_ctx_kv, lw.k_norm_bf16, d_pos0, d_add,
                                                 16, pos0, df.config.rms_norm_eps,
                                                 st.dflash_k_ring(l), st.dflash_v_ring(l), s);
            }
        });
        us["03_draft_embed"] += timer.measure_us(s, [&] {
            kernels::nvfp4_dflash_embed_block(w.embed_tokens, d_anchor, df.config.mask_token_id,
                                              df.layers[0].input_layernorm_bf16, B,
                                              df.config.rms_norm_eps, ws.dflash_x, ws.dflash_norm,
                                              d_pos0, d_add, ws.dflash_frontier, s);
        });
        const kernels::Nvfp4ActScratch* df_sc = ws.has_nvfp4_scratch ? &ws.nvfp4_scratch : nullptr;
        for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
            const auto& lw = df.layers[std::size_t(l)];
            us["04_df_attn_conv_qkv_x5"] += timer.measure_us(s, [&] {
                kernels::dflash_bf16_linear_small_b(ws.dflash_norm,
                                                    lw.attention_conv.kernel_projection, B,
                                                    dims::kDflashConvProjOut, ws.dflash_conv_proj,
                                                    nullptr, s);
                kernels::dflash_conv_prepare(ws.dflash_norm, ws.dflash_conv_proj,
                                             lw.attention_conv.base_kernel, B, ws.dflash_conv_in,
                                             s);
                kernels::nvfp4_linear_bf16(ws.dflash_conv_in, lw.qkv, B, ws.dflash_qkv, false,
                                           df_sc, s);
            });
            us["05_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                kernels::dflash_qk_norm_rope(ws.dflash_qkv, lw.q_norm_bf16, lw.k_norm_bf16,
                                             ws.dflash_frontier, B, df.config.rms_norm_eps,
                                             ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
                kernels::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                              st.dflash_k_ring(l), st.dflash_v_ring(l),
                                              ws.dflash_frontier, B, df.config.is_causal,
                                              ws.dflash_attn_out, ws.dflash_attn_ws, s);
            });
            us["06_df_o_proj_finish_x5"] += timer.measure_us(s, [&] {
                kernels::nvfp4_linear_bf16(ws.dflash_attn_out, lw.o_proj, B, ws.dflash_sub, false,
                                           df_sc, s);
                kernels::dflash_conv_finish_add_rmsnorm(
                    ws.dflash_sub, ws.dflash_conv_proj, lw.attention_conv.base_kernel, ws.dflash_x,
                    lw.post_attention_layernorm_bf16, B, 0, df.config.rms_norm_eps, ws.dflash_norm,
                    s);
            });
            us["07_df_mlp_x5"] += timer.measure_us(s, [&] {
                kernels::dflash_bf16_linear_small_b(ws.dflash_norm, lw.mlp_conv.kernel_projection,
                                                    B, dims::kDflashConvProjOut,
                                                    ws.dflash_conv_proj, nullptr, s);
                kernels::dflash_conv_prepare(ws.dflash_norm, ws.dflash_conv_proj,
                                             lw.mlp_conv.base_kernel, B, ws.dflash_conv_in, s);
                kernels::nvfp4_gate_up_swiglu(ws.dflash_conv_in, lw.gate_up, B, ws.dflash_mlp_mid,
                                              false, df_sc, s);
                kernels::nvfp4_linear_bf16(ws.dflash_mlp_mid, lw.down_proj, B, ws.dflash_sub, false,
                                           df_sc, s);
                const bool is_last = (l + 1 == dims::kDflashLayers);
                const __nv_bfloat16* nw =
                    is_last ? df.norm_bf16 : df.layers[std::size_t(l + 1)].input_layernorm_bf16;
                kernels::dflash_conv_finish_add_rmsnorm(
                    ws.dflash_sub, ws.dflash_conv_proj, lw.mlp_conv.base_kernel, ws.dflash_x, nw, B,
                    is_last ? 1 : 0, df.config.rms_norm_eps, ws.dflash_norm, s);
            });
        }
        us["08_df_lm_head_T15"] += timer.measure_us(s, [&] {
            kernels::nvfp4_lm_head_logits(ws.dflash_norm, w.lm_head, S, 1.0f, 0.0f,
                                          ws.dflash_logits, s, df_sc, /*use_one_term_fp4=*/true);
        });
        us["09_df_selector_topk"] += timer.measure_us(s, [&] {
            kernels::dflash_bf16_linear_small_b(ws.dflash_norm, df.hidden_projection, S,
                                                dims::kDflashSelectorRank, nullptr,
                                                ws.dflash_g_proj, s);
            kernels::dflash_topk16(ws.dflash_logits, S, dims::kVocab, ws.dflash_topk_ws,
                                   ws.dflash_topk_vals, ws.dflash_topk_ids, s,
                                   w.config.output_multiplier, w.config.final_logit_softcapping);
            kernels::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids,
                                              ws.dflash_g_proj, df.predecessor_codebook,
                                              df.successor_codebook, d_anchor, ws.dflash_frontier,
                                              d_seq, d_cfg, S, d_drafts, nullptr, s);
        });
    }

    double sum_us = 0.0;
    for (auto& [k, v] : us) {
        v /= double(iters);
        sum_us += v;
    }

    std::cout << "\n=== DFlash-2 Breakdown (ctx=" << pos0
              << ", whole_ctx=" << std::fixed << std::setprecision(2) << (whole_ctx_us / 1000.0)
              << " ms, whole_draft=" << (whole_draft_us / 1000.0)
              << " ms, total=" << ((whole_ctx_us + whole_draft_us) / 1000.0) << " ms) ===\n";
    for (const auto& [k, v] : us) {
        std::cout << "  " << std::left << std::setw(28) << k << std::right << std::setw(8)
                  << std::setprecision(1) << v << " us  (" << std::setw(5)
                  << (100.0 * v / sum_us) << "%)\n";
    }

    cudaFree(d_anchor);
    cudaFree(d_pos0);
    cudaFree(d_add);
    cudaFree(d_seq);
    cudaFree(d_cfg);
    cudaFree(d_drafts);
}

} // namespace

int main(int argc, char** argv) {
    ProfileOptions opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "mengine-profile: " << e.what() << '\n' << usage_text(argv[0]);
        return 1;
    }
    if (opt.help_requested) {
        std::cout << usage_text(argv[0]);
        return 0;
    }
    serve::configure_logging(opt.log_level);

    try {
        RuntimeOptions ro;
        ro.model_dir     = opt.engine.model_dir;
        ro.dflash_dir    = opt.engine.dflash_dir;
        ro.device        = opt.engine.device;
        ro.max_context   = static_cast<std::int32_t>(opt.engine.max_context);
        ro.prefill_chunk = static_cast<std::int32_t>(opt.engine.prefill_chunk);
        ro.kv_cache      = opt.engine.kv_cache;
        ro.use_w4a4_mlp  = opt.engine.use_w4a4_mlp;
        ro.read_threads  = opt.engine.read_threads;

        ModelRuntime rt(ro);
        if (opt.dump_reference) {
            run_dump_reference(rt, opt.dump_tokens, opt.dump_out);
            return 0;
        }

        if (opt.prefill_len > 0) {
            std::vector<std::int32_t> prompt(std::size_t(opt.prefill_len), 100);
            PrefillStats ps;
            rt.prefill(prompt, &ps);
            std::cout << "Prefilled " << ps.tokens << " tokens in " << std::fixed
                      << std::setprecision(3) << ps.seconds << " s (" << std::setprecision(1)
                      << (double(ps.tokens) / ps.seconds) << " tok/s)\n";
        }
        for (int T : opt.step_ts) {
            profile_target_step(rt, T, opt.iters);
        }
        profile_dflash(rt, opt.iters);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "mengine-profile: " << e.what() << '\n';
        return 1;
    }
}
