// Persistent JSON-lines GPU worker for Heretic-style directional abliteration of
// Meta Muse Glimmer 1.5 (30B dense NVFP4 + optional DFlash-2).
//
// Commands over stdin (one JSON object per line; responses on stdout, logs on stderr):
//   {"cmd":"ping"}
//   {"cmd":"tokenize","messages":[...],"reasoning_effort":"low"}
//   {"cmd":"capture_reads","seqs":[[...],...],"out_path":"/tmp/reads.f32"}
//   {"cmd":"set_ablation","attn":[{"layer":L,"dir_file":...,"w1":...},...],"mlp":[...]}
//   {"cmd":"clear_ablation"}
//   {"cmd":"generate","seqs":[[...],...],"max_new":128,"temperature":0.0,"use_dflash":true}
//   {"cmd":"logprobs_topk","seqs":[{"ids":[...],"logit_start":A,"logit_end":B},...],"k":64,"out_vals":...,"out_ids":...}
//   {"cmd":"kld_against","seqs":[...],"k":64,"ref_vals":...,"ref_ids":...}

#include "ablate_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "model/forward.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "serve/cli_common.h"
#include "text/frontend.h"
#include "text/output_session.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace mengine;
using namespace mengine::model;
using json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t expected = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open binary file for read: " + path);
    const std::streamsize bytes = in.tellg();
    if (bytes < 0 || std::size_t(bytes) % sizeof(T) != 0) {
        throw std::runtime_error("invalid binary file size: " + path);
    }
    const std::size_t n = std::size_t(bytes) / sizeof(T);
    if (expected > 0 && n != expected) {
        throw std::runtime_error("unexpected element count in " + path + ": got " +
                                 std::to_string(n) + ", expected " + std::to_string(expected));
    }
    std::vector<T> out(n);
    in.seekg(0);
    if (bytes > 0 && !in.read(reinterpret_cast<char*>(out.data()), bytes)) {
        throw std::runtime_error("failed reading binary file: " + path);
    }
    return out;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& data) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open binary file for write: " + path);
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  std::streamsize(data.size() * sizeof(T)));
    }
    if (!out) throw std::runtime_error("failed writing binary file: " + path);
}

ChatRole parse_role(std::string_view r) {
    if (r == "system") return ChatRole::System;
    if (r == "developer") return ChatRole::Developer;
    if (r == "assistant") return ChatRole::Assistant;
    if (r == "tool") return ChatRole::Tool;
    return ChatRole::User;
}

struct CliArgs {
    bool help_requested = false;
    EngineOptions engine;
    serve::LogLevel log_level = serve::LogLevel::Warning;
};

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    a.engine.max_context   = 16384;
    a.engine.prefill_chunk = 2048;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const serve::RequireValue val = [&](const char* f) -> const char* {
            if (++i >= argc) throw std::invalid_argument(std::string(f) + " needs a value");
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            a.help_requested = true;
            return a;
        }
        if (serve::parse_engine_flag(arg, val, a.engine)) continue;
        if (arg == "--log-level") {
            a.log_level = serve::parse_log_level(val("--log-level"));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    serve::validate_engine_options(a.engine);
    return a;
}

class AblationWorker {
public:
    explicit AblationWorker(const CliArgs& args)
        : frontend_(text::TextFrontend::load(args.engine.model_dir, args.engine.chat_template_path)),
          rt_([&] {
              RuntimeOptions ro;
              ro.model_dir     = args.engine.model_dir;
              ro.dflash_dir    = args.engine.dflash_dir;
              ro.device        = args.engine.device;
              ro.max_context   = static_cast<std::int32_t>(args.engine.max_context);
              ro.prefill_chunk = static_cast<std::int32_t>(args.engine.prefill_chunk);
              ro.kv_cache      = args.engine.kv_cache;
              ro.use_w4a4_mlp  = args.engine.use_w4a4_mlp;
              ro.read_threads  = args.engine.read_threads;
              return ro;
          }()),
          runner_(rt_, /*use_graphs=*/args.engine.use_cuda_graph,
                  /*enable_dflash=*/rt_.has_dflash()) {
        // Allocate fixed GPU buffers for activation capture, per-layer ablation vectors, and topK/KLD.
        CUDA_CHECK(cudaMalloc(&d_reads_,
                              sizeof(__nv_bfloat16) * std::size_t(dims::kLayers) * dims::kHidden));
        // Ablation device tables: 2 sublayers (attn, mlp) x 2 ranks x 52 layers x 6656 float32
        constexpr std::size_t kDirElems =
            std::size_t(4) * dims::kLayers * dims::kHidden;
        constexpr std::size_t kWeightElems = std::size_t(4) * dims::kLayers;
        CUDA_CHECK(cudaMalloc(&d_abl_dirs_, sizeof(float) * kDirElems));
        CUDA_CHECK(cudaMalloc(&d_abl_weights_, sizeof(float) * kWeightElems));
        CUDA_CHECK(cudaMemset(d_abl_dirs_, 0, sizeof(float) * kDirElems));
        CUDA_CHECK(cudaMemset(d_abl_weights_, 0, sizeof(float) * kWeightElems));

        CUDA_CHECK(cudaMalloc(&d_topk_vals_, sizeof(float) * dims::kMaxStepTokens * 64));
        CUDA_CHECK(cudaMalloc(&d_topk_ids_, sizeof(std::int32_t) * dims::kMaxStepTokens * 64));
        CUDA_CHECK(cudaMalloc(&d_kld_out_, sizeof(float) * dims::kMaxStepTokens));
        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
        cublasSetStream(cublas_, rt_.device().stream);
    }

    ~AblationWorker() {
        if (cublas_) cublasDestroy(cublas_);
        if (d_reads_) cudaFree(d_reads_);
        if (d_abl_dirs_) cudaFree(d_abl_dirs_);
        if (d_abl_weights_) cudaFree(d_abl_weights_);
        if (d_obl_u_) cudaFree(d_obl_u_);
        if (d_obl_v_) cudaFree(d_obl_v_);
        if (d_topk_vals_) cudaFree(d_topk_vals_);
        if (d_topk_ids_) cudaFree(d_topk_ids_);
        if (d_kld_out_) cudaFree(d_kld_out_);
    }

    json handle(const json& req) {
        const std::string cmd = req.at("cmd").get<std::string>();
        if (cmd == "ping") {
            return {
                {"ok", true},
                {"model", rt_.weights().config.model_type},
                {"layers", dims::kLayers},
                {"hidden", dims::kHidden},
                {"vocab", dims::kVocab},
                {"has_dflash", rt_.has_dflash()},
                {"kv_cache", std::string(kv_cache_storage_name(rt_.options().kv_cache))},
            };
        }
        if (cmd == "tokenize") return cmd_tokenize(req);
        if (cmd == "capture_reads") return cmd_capture_reads(req);
        if (cmd == "capture_proj_rows") return cmd_capture_proj_rows(req);
        if (cmd == "capture_proj_cov") return cmd_capture_proj_cov(req);
        if (cmd == "set_ablation") return cmd_set_ablation(req);
        if (cmd == "set_oblique") return cmd_set_oblique(req);
        if (cmd == "clear_ablation") {
            rt_.clear_ablation();
            runner_.reset_graphs();
            return {{"ok", true}};
        }
        if (cmd == "generate") return cmd_generate(req);
        if (cmd == "logprobs_topk") return cmd_logprobs_topk(req);
        if (cmd == "kld_against") return cmd_kld_against(req);
        throw std::invalid_argument("unknown cmd: " + cmd);
    }

private:
    json cmd_tokenize(const json& req) {
        if (req.value("raw", false)) {
            const std::string text = req.at("text").get<std::string>();
            const bool recognize_special = req.value("recognize_special", false);
            auto ids = frontend_.tokenizer().encode(text, recognize_special);
            return {{"ok", true}, {"ids", std::move(ids)}};
        }
        PromptInput input;
        for (const auto& m : req.at("messages")) {
            ChatMessage cm;
            cm.role    = parse_role(m.value("role", "user"));
            cm.content = m.value("content", "");
            input.messages.push_back(std::move(cm));
        }
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            const auto e = parse_reasoning_effort(req["reasoning_effort"].get<std::string>());
            if (!e) throw std::invalid_argument("invalid reasoning_effort");
            input.options.reasoning_effort = *e;
        }
        if (req.contains("enable_thinking") && req["enable_thinking"].is_boolean()) {
            input.options.enable_thinking = req["enable_thinking"].get<bool>();
        }
        const auto prepared = frontend_.prepare(input);
        return {
            {"ok", true},
            {"ids", prepared.token_ids},
            {"starts_in_reasoning", prepared.summary.starts_in_reasoning},
        };
    }

    json cmd_capture_reads(const json& req) {
        const auto t0              = Clock::now();
        const auto& seqs           = req.at("seqs");
        const std::string out_path = req.at("out_path").get<std::string>();
        const std::size_t N        = seqs.size();
        const std::size_t row_sz   = std::size_t(dims::kLayers) * dims::kHidden;

        std::vector<float> all_reads(N * row_sz);
        std::vector<__nv_bfloat16> h_bf16(row_sz);
        ReadCaptureHook hook{d_reads_};

        for (std::size_t i = 0; i < N; ++i) {
            const auto ids = seqs[i].get<std::vector<std::int32_t>>();
            rt_.reset();
            rt_.prefill(ids, nullptr, {}, &hook);
            CUDA_CHECK(cudaMemcpy(h_bf16.data(), d_reads_, sizeof(__nv_bfloat16) * row_sz,
                                  cudaMemcpyDeviceToHost));
            float* dst = all_reads.data() + i * row_sz;
            for (std::size_t j = 0; j < row_sz; ++j) {
                dst[j] = __bfloat162float(h_bf16[j]);
            }
        }
        write_bin(out_path, all_reads);
        return {
            {"ok", true},
            {"count", N},
            {"layers", dims::kLayers},
            {"hidden", dims::kHidden},
            {"seconds", elapsed_sec(t0)},
        };
    }

    static std::int32_t kind_dim(const std::string& kind) {
        if (kind == "attn_in") return dims::kQDim;
        if (kind == "attn_out" || kind == "after_x") return dims::kHidden;
        if (kind == "mlp_in") return dims::kInter;
        throw std::invalid_argument("unknown capture kind: " + kind);
    }

    json cmd_capture_proj_rows(const json& req) {
        const auto t0              = Clock::now();
        const std::string kind     = req.at("kind").get<std::string>();
        const auto layers          = req.at("layers").get<std::vector<std::int32_t>>();
        const auto& seqs           = req.at("seqs");
        const std::string out_path = req.at("out_path").get<std::string>();
        const std::int32_t K       = kind_dim(kind);
        const std::size_t L        = layers.size();
        const std::size_t N        = seqs.size();

        std::array<std::int32_t, dims::kLayers> layer_to_slot;
        layer_to_slot.fill(-1);
        for (std::size_t s = 0; s < L; ++s) {
            const std::int32_t l = layers[s];
            if (l < 0 || l >= dims::kLayers) throw std::invalid_argument("layer out of range");
            layer_to_slot[std::size_t(l)] = static_cast<std::int32_t>(s);
        }

        __nv_bfloat16* d_buf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_buf, sizeof(__nv_bfloat16) * L * std::size_t(K)));

        struct RowCtx {
            const std::array<std::int32_t, dims::kLayers>* slot_map;
            __nv_bfloat16* d_buf;
            std::int32_t K;
        } ctx{&layer_to_slot, d_buf, K};

        auto cb = [](std::int32_t layer, const __nv_bfloat16* x_dev, std::int32_t T,
                     std::int32_t K_in, cudaStream_t stream, void* user) {
            auto* c              = static_cast<RowCtx*>(user);
            const std::int32_t s = (*c->slot_map)[std::size_t(layer)];
            if (s < 0) return;
            CUDA_CHECK(cudaMemcpyAsync(
                c->d_buf + std::size_t(s) * std::size_t(K_in),
                x_dev + std::size_t(T - 1) * std::size_t(K_in),
                sizeof(__nv_bfloat16) * std::size_t(K_in), cudaMemcpyDeviceToDevice, stream));
        };

        ReadCaptureHook hook{};
        hook.all_chunks = false; // only last chunk holds final token T - 1
        hook.user       = &ctx;
        if (kind == "attn_in") hook.on_attn_in = cb;
        else if (kind == "attn_out") hook.on_attn_out = cb;
        else if (kind == "mlp_in") hook.on_mlp_in = cb;
        else hook.on_after_x = cb;

        std::vector<float> all_rows(N * L * std::size_t(K));
        std::vector<__nv_bfloat16> h_bf16(L * std::size_t(K));
        try {
            for (std::size_t i = 0; i < N; ++i) {
                const auto ids = seqs[i].get<std::vector<std::int32_t>>();
                rt_.reset();
                rt_.prefill(ids, nullptr, {}, &hook);
                CUDA_CHECK(cudaMemcpy(h_bf16.data(), d_buf,
                                      sizeof(__nv_bfloat16) * L * std::size_t(K),
                                      cudaMemcpyDeviceToHost));
                float* dst = all_rows.data() + i * L * std::size_t(K);
                for (std::size_t j = 0; j < L * std::size_t(K); ++j) {
                    dst[j] = __bfloat162float(h_bf16[j]);
                }
            }
        } catch (...) {
            cudaFree(d_buf);
            throw;
        }
        cudaFree(d_buf);
        write_bin(out_path, all_rows);
        return {
            {"ok", true},
            {"kind", kind},
            {"count", N},
            {"layers", L},
            {"dim", K},
            {"seconds", elapsed_sec(t0)},
        };
    }

    json cmd_capture_proj_cov(const json& req) {
        const auto t0               = Clock::now();
        const std::string kind      = req.at("kind").get<std::string>();
        const auto layers           = req.at("layers").get<std::vector<std::int32_t>>();
        const auto& seqs            = req.at("seqs");
        const std::string out_cov   = req.at("out_cov").get<std::string>();
        const std::string out_mean  = req.at("out_mean").get<std::string>();
        const bool diag_only        = req.value("diag", false);
        const std::int32_t K        = kind_dim(kind);
        const std::size_t L         = layers.size();
        const std::size_t cov_elems = diag_only ? (L * std::size_t(K))
                                                : (L * std::size_t(K) * std::size_t(K));

        std::array<std::int32_t, dims::kLayers> layer_to_slot;
        layer_to_slot.fill(-1);
        for (std::size_t s = 0; s < L; ++s) {
            const std::int32_t l = layers[s];
            if (l < 0 || l >= dims::kLayers) throw std::invalid_argument("layer out of range");
            layer_to_slot[std::size_t(l)] = static_cast<std::int32_t>(s);
        }

        const std::size_t max_chunk = std::size_t(rt_.workspace().max_chunk());
        float* d_cov   = nullptr;
        float* d_mean  = nullptr;
        float* d_x_f32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cov, sizeof(float) * cov_elems));
        CUDA_CHECK(cudaMalloc(&d_mean, sizeof(float) * L * std::size_t(K)));
        CUDA_CHECK(cudaMalloc(&d_x_f32, sizeof(float) * max_chunk * std::size_t(K)));
        CUDA_CHECK(cudaMemset(d_cov, 0, sizeof(float) * cov_elems));
        CUDA_CHECK(cudaMemset(d_mean, 0, sizeof(float) * L * std::size_t(K)));

        struct CovCtx {
            const std::array<std::int32_t, dims::kLayers>* slot_map;
            cublasHandle_t cublas;
            float* d_cov;
            float* d_mean;
            float* d_x_f32;
            std::int32_t K;
            bool diag_only;
            std::int32_t seq_start = 0;
            std::int32_t seq_end   = 0;
            std::array<std::int32_t, dims::kLayers> seen_pos{};
        } ctx{&layer_to_slot, cublas_, d_cov, d_mean, d_x_f32, K, diag_only};

        auto cb = [](std::int32_t layer, const __nv_bfloat16* x_dev, std::int32_t T,
                     std::int32_t K_in, cudaStream_t stream, void* user) {
            auto* c                = static_cast<CovCtx*>(user);
            const std::int32_t p0  = c->seen_pos[std::size_t(layer)];
            c->seen_pos[std::size_t(layer)] += T;
            const std::int32_t s   = (*c->slot_map)[std::size_t(layer)];
            if (s < 0) return;
            const std::int32_t lo = std::max(p0, c->seq_start) - p0;
            const std::int32_t hi = std::min(p0 + T, c->seq_end) - p0;
            const std::int32_t rows = hi - lo;
            if (rows <= 0) return;

            ablate::ablate_bf16_to_f32(x_dev + std::size_t(lo) * std::size_t(K_in), c->d_x_f32,
                                       std::size_t(rows) * std::size_t(K_in), stream);
            float* mean_s = c->d_mean + std::size_t(s) * std::size_t(K_in);
            if (c->diag_only) {
                float* cov_s = c->d_cov + std::size_t(s) * std::size_t(K_in);
                ablate::ablate_accum_stats_f32(c->d_x_f32, rows, K_in, mean_s, cov_s, stream);
            } else {
                ablate::ablate_accum_stats_f32(c->d_x_f32, rows, K_in, mean_s, nullptr, stream);
                float* cov_s = c->d_cov + std::size_t(s) * std::size_t(K_in) * std::size_t(K_in);
                const float alpha = 1.0f;
                const float beta  = 1.0f;
                if (cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T, K_in, K_in, rows, &alpha,
                                c->d_x_f32, K_in, c->d_x_f32, K_in, &beta, cov_s, K_in) !=
                    CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("cublasSgemm failed in capture_proj_cov");
                }
            }
        };

        ReadCaptureHook hook{};
        hook.all_chunks = true;
        hook.user       = &ctx;
        if (kind == "attn_in") hook.on_attn_in = cb;
        else if (kind == "attn_out") hook.on_attn_out = cb;
        else if (kind == "mlp_in") hook.on_mlp_in = cb;
        else hook.on_after_x = cb;

        std::int64_t total_tokens = 0;
        try {
            for (const auto& s : seqs) {
                const auto ids = s.at("ids").get<std::vector<std::int32_t>>();
                const std::int32_t lo = s.value("start", 0);
                const std::int32_t hi = s.value("end", static_cast<std::int32_t>(ids.size()));
                if (hi <= lo || lo < 0 || hi > static_cast<std::int32_t>(ids.size())) continue;
                ctx.seq_start = lo;
                ctx.seq_end   = hi;
                ctx.seen_pos.fill(0);
                rt_.reset();
                rt_.prefill(ids, nullptr, {}, &hook);
                total_tokens += std::int64_t(hi - lo);
            }
            if (total_tokens > 0) {
                const float inv = static_cast<float>(1.0 / double(total_tokens));
                ablate::ablate_scale_f32(d_cov, inv, cov_elems, rt_.device().stream);
                ablate::ablate_scale_f32(d_mean, inv, L * std::size_t(K), rt_.device().stream);
                rt_.device().synchronize();
            }
            std::vector<float> h_cov(cov_elems);
            std::vector<float> h_mean(L * std::size_t(K));
            CUDA_CHECK(cudaMemcpy(h_cov.data(), d_cov, sizeof(float) * cov_elems,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_mean.data(), d_mean, sizeof(float) * L * std::size_t(K),
                                  cudaMemcpyDeviceToHost));
            write_bin(out_cov, h_cov);
            write_bin(out_mean, h_mean);
        } catch (...) {
            cudaFree(d_cov);
            cudaFree(d_mean);
            cudaFree(d_x_f32);
            throw;
        }
        cudaFree(d_cov);
        cudaFree(d_mean);
        cudaFree(d_x_f32);
        return {
            {"ok", true},
            {"kind", kind},
            {"layers", L},
            {"dim", K},
            {"diag", diag_only},
            {"tokens", total_tokens},
            {"seconds", elapsed_sec(t0)},
        };
    }

    json cmd_set_oblique(const json& req) {
        const auto& edits = req.at("edits");
        std::vector<float> h_u;
        std::vector<float> h_v;
        if (req.contains("u_pack_file") && req.contains("v_pack_file")) {
            h_u = read_bin<float>(req.at("u_pack_file").get<std::string>());
            h_v = read_bin<float>(req.at("v_pack_file").get<std::string>());
        } else {
            throw std::invalid_argument("set_oblique requires u_pack_file and v_pack_file");
        }

        if (h_u.size() > d_obl_u_cap_) {
            if (d_obl_u_) cudaFree(d_obl_u_);
            CUDA_CHECK(cudaMalloc(&d_obl_u_, sizeof(float) * h_u.size()));
            d_obl_u_cap_ = h_u.size();
        }
        if (h_v.size() > d_obl_v_cap_) {
            if (d_obl_v_) cudaFree(d_obl_v_);
            CUDA_CHECK(cudaMalloc(&d_obl_v_, sizeof(float) * h_v.size()));
            d_obl_v_cap_ = h_v.size();
        }
        if (!h_u.empty()) {
            CUDA_CHECK(cudaMemcpy(d_obl_u_, h_u.data(), sizeof(float) * h_u.size(),
                                  cudaMemcpyHostToDevice));
        }
        if (!h_v.empty()) {
            CUDA_CHECK(cudaMemcpy(d_obl_v_, h_v.data(), sizeof(float) * h_v.size(),
                                  cudaMemcpyHostToDevice));
        }

        AblationHooks hooks;
        std::size_t u_off = 0;
        std::size_t v_off = 0;
        std::size_t active_cnt = 0;
        for (const auto& e : edits) {
            const std::int32_t l     = e.at("layer").get<std::int32_t>();
            const std::string kind   = e.at("kind").get<std::string>();
            const std::int32_t rank  = e.at("rank").get<std::int32_t>();
            if (l < 0 || l >= dims::kLayers) throw std::invalid_argument("oblique layer out of range");
            if (rank <= 0 || rank > kernels::LayerObliqueHook::kMaxRank) {
                throw std::invalid_argument("oblique rank must be in [1, 4]");
            }
            const std::size_t u_len = std::size_t(rank) * std::size_t(dims::kHidden);
            const std::size_t K     = (kind == "attn") ? std::size_t(dims::kQDim)
                                                       : std::size_t(dims::kInter);
            const std::size_t v_len = std::size_t(rank) * K;
            if (u_off + u_len > h_u.size() || v_off + v_len > h_v.size()) {
                throw std::invalid_argument("oblique pack buffer too small");
            }
            kernels::LayerObliqueHook h{d_obl_u_ + u_off, d_obl_v_ + v_off, rank};
            if (kind == "attn") hooks.oblique_attn[std::size_t(l)] = h;
            else if (kind == "mlp") hooks.oblique_mlp[std::size_t(l)] = h;
            else throw std::invalid_argument("oblique kind must be 'attn' or 'mlp'");
            u_off += u_len;
            v_off += v_len;
            ++active_cnt;
        }
        hooks.active = (active_cnt > 0);
        rt_.set_ablation(hooks);
        runner_.reset_graphs();
        return {{"ok", true}, {"active", hooks.active}, {"edits", active_cnt}};
    }

    json cmd_set_ablation(const json& req) {
        // Supports either bulk binary files:
        //   dir_attn_file [52, 6656] f32, w_attn [52], dir_mlp_file [52, 6656] f32, w_mlp [52]
        //   (plus optional *_2 for rank-2!)
        // OR sparse JSON arrays: attn: [{layer, dir, w1, dir2?, w2?}], mlp: [...]
        constexpr std::size_t L = dims::kLayers;
        constexpr std::size_t H = dims::kHidden;
        std::vector<float> h_dirs(4 * L * H, 0.0F);
        std::vector<float> h_ws(4 * L, 0.0F);

        auto load_slot = [&](int slot, const std::string& dir_key, const std::string& w_key) {
            if (!req.contains(w_key) || req[w_key].is_null()) return;
            const auto ws = req.at(w_key).get<std::vector<float>>();
            if (ws.size() != L) throw std::invalid_argument(w_key + " must have 52 elements");
            std::vector<float> dirs;
            if (req.contains(dir_key + "_file") && req[dir_key + "_file"].is_string()) {
                dirs = read_bin<float>(req[dir_key + "_file"].get<std::string>(), L * H);
            } else if (req.contains(dir_key) && req[dir_key].is_array()) {
                dirs = req[dir_key].get<std::vector<float>>();
                if (dirs.size() != L * H) {
                    throw std::invalid_argument(dir_key + " must have 52*6656 floats");
                }
            } else {
                throw std::invalid_argument("missing " + dir_key + " or " + dir_key + "_file");
            }
            for (std::size_t l = 0; l < L; ++l) {
                h_ws[slot * L + l] = ws[l];
                // Normalize each active direction to unit L2 norm
                const float* src = dirs.data() + l * H;
                float* dst       = h_dirs.data() + (slot * L + l) * H;
                double ss        = 0.0;
                for (std::size_t j = 0; j < H; ++j) ss += double(src[j]) * double(src[j]);
                const float inv = ss > 1e-24 ? float(1.0 / std::sqrt(ss)) : 0.0F;
                for (std::size_t j = 0; j < H; ++j) dst[j] = src[j] * inv;
            }
        };

        load_slot(0, "dir_attn", "w_attn");
        load_slot(1, "dir_attn_2", "w_attn_2");
        load_slot(2, "dir_mlp", "w_mlp");
        load_slot(3, "dir_mlp_2", "w_mlp_2");

        CUDA_CHECK(cudaMemcpy(d_abl_dirs_, h_dirs.data(), sizeof(float) * h_dirs.size(),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_abl_weights_, h_ws.data(), sizeof(float) * h_ws.size(),
                              cudaMemcpyHostToDevice));

        AblationHooks hooks;
        bool any_active = false;
        for (std::size_t l = 0; l < L; ++l) {
            if (std::abs(h_ws[0 * L + l]) > 1e-8F) {
                hooks.attn[l].dir1 = d_abl_dirs_ + (0 * L + l) * H;
                hooks.attn[l].w1   = d_abl_weights_ + (0 * L + l);
                any_active         = true;
            }
            if (std::abs(h_ws[1 * L + l]) > 1e-8F) {
                hooks.attn[l].dir2 = d_abl_dirs_ + (1 * L + l) * H;
                hooks.attn[l].w2   = d_abl_weights_ + (1 * L + l);
                any_active         = true;
            }
            if (std::abs(h_ws[2 * L + l]) > 1e-8F) {
                hooks.mlp[l].dir1 = d_abl_dirs_ + (2 * L + l) * H;
                hooks.mlp[l].w1   = d_abl_weights_ + (2 * L + l);
                any_active        = true;
            }
            if (std::abs(h_ws[3 * L + l]) > 1e-8F) {
                hooks.mlp[l].dir2 = d_abl_dirs_ + (3 * L + l) * H;
                hooks.mlp[l].w2   = d_abl_weights_ + (3 * L + l);
                any_active        = true;
            }
        }
        hooks.active = any_active;
        rt_.set_ablation(hooks);
        runner_.reset_graphs();
        return {{"ok", true}, {"active", any_active}};
    }

    json cmd_generate(const json& req) {
        const auto t0             = Clock::now();
        const auto& seqs          = req.at("seqs");
        const std::int32_t max_new = req.value("max_new", 128);
        const float temperature   = req.value("temperature", 0.0F);
        const float top_p         = req.value("top_p", 0.95F);
        const std::int32_t top_k  = req.value("top_k", 64);
        const std::uint64_t seed  = req.value("seed", std::uint64_t{42});
        const bool use_dflash     = req.value("use_dflash", true) && rt_.has_dflash();
        const std::int32_t draft_k =
            std::clamp<std::int32_t>(req.value("draft_k", 12), 1, dims::kMaxDrafts);

        // Stop only on EOS / EOT (NOT EOM, which transitions from reasoning to user content!).
        std::unordered_set<std::int32_t> stops = {dims::kEosToken, dims::kEotToken};

        std::vector<std::string> contents, reasonings, raws;
        std::vector<std::vector<std::int32_t>> gen_ids;
        std::vector<std::size_t> gen_lens;
        std::int64_t total_toks = 0;

        for (std::size_t idx = 0; idx < seqs.size(); ++idx) {
            const auto ids = seqs[idx].get<std::vector<std::int32_t>>();
            rt_.reset();
            rt_.prefill(ids);

            kernels::SamplingConfig scfg{};
            scfg.temperature = temperature;
            scfg.top_k       = top_k;
            scfg.top_p       = top_p;
            scfg.seed        = seed + idx;
            runner_.set_sampling(scfg);

            const std::vector<TokenId> eos_tokens = {dims::kEosToken, dims::kEotToken};
            StopPolicy stop_pol;
            OutputOptions out_opts;
            text::ToolSchemaMap empty_schemas;
            text::OutputSession out_sess(frontend_.tokenizer(), eos_tokens, stop_pol, out_opts,
                                         empty_schemas, nullptr);

            std::vector<std::int32_t> gen;
            gen.reserve(std::size_t(max_new));
            bool stopped = false;

            auto res = runner_.first_token(std::int32_t(ids.size()));
            if (stops.count(res.licensed[0])) {
                stopped = true;
            } else if (max_new > 0) {
                gen.push_back(res.licensed[0]);
                stopped = out_sess.push_token(res.licensed[0]);
            }

            std::int32_t anchor = res.licensed[0];
            while (!stopped && std::int32_t(gen.size()) < max_new) {
                const std::int32_t rem_ctx = rt_.max_context() - rt_.position();
                if (rem_ctx <= 0) break;
                const std::int32_t k =
                    (use_dflash && res.dflash_count > 0 && rem_ctx > 1)
                        ? std::min<std::int32_t>({draft_k, res.dflash_count, rem_ctx - 1})
                        : 0;
                res = runner_.step(
                    anchor, std::span<const std::int32_t>(res.dflash_drafts, std::size_t(k)),
                    /*drafts_from_dflash=*/k > 0, /*run_dflash_draft=*/use_dflash);
                for (std::int32_t j = 0; j < res.count; ++j) {
                    const std::int32_t tok = res.licensed[j];
                    if (stops.count(tok)) {
                        stopped = true;
                        break;
                    }
                    gen.push_back(tok);
                    if (out_sess.push_token(tok)) {
                        stopped = true;
                        break;
                    }
                    if (std::int32_t(gen.size()) >= max_new) break;
                }
                anchor = res.licensed[res.count - 1];
            }

            auto fin = out_sess.finish(stopped ? FinishReason::StopToken
                                               : FinishReason::OutputLimit);
            total_toks += std::int64_t(gen.size());
            raws.push_back(frontend_.tokenizer().decode(gen, /*skip_special=*/false));
            contents.push_back(std::move(fin.content));
            reasonings.push_back(std::move(fin.reasoning));
            gen_lens.push_back(gen.size());
            gen_ids.push_back(std::move(gen));
        }

        const double secs = elapsed_sec(t0);
        return {
            {"ok", true},
            {"contents", std::move(contents)},
            {"reasonings", std::move(reasonings)},
            {"raws", std::move(raws)},
            {"gen_ids", std::move(gen_ids)},
            {"gen_lens", std::move(gen_lens)},
            {"total_tokens", total_toks},
            {"seconds", secs},
            {"tokens_per_sec", secs > 0.0 ? double(total_toks) / secs : 0.0},
        };
    }

    // Runs target prefill over [0, hi) and invokes `on_window(rows, ws.logits)` on windows of
    // up to 16 rows covering [lo, hi) exactly.
    template <class Fn>
    void eval_logit_window(const std::vector<std::int32_t>& ids, std::int32_t lo, std::int32_t hi,
                           Fn&& on_window) {
        if (lo < 0 || hi > std::int32_t(ids.size()) || lo >= hi) {
            throw std::invalid_argument("invalid [logit_start, logit_end) window");
        }
        cudaStream_t s = rt_.device().stream;
        auto& st       = rt_.state();
        auto& ws       = rt_.workspace();
        rt_.reset();
        st.ensure_capacity(hi + 16);

        // 1. Prefill [0, lo) in fast prefill chunks with logit_rows = 0.
        if (lo > 0) {
            rt_.prefill(std::span<const std::int32_t>(ids.data(), std::size_t(lo)));
        }

        // 2. Process [lo, hi) in windows of at most kMaxStepTokens (16) so ws.logits holds all rows!
        std::int32_t pos = lo;
        while (pos < hi) {
            const std::int32_t w = std::min<std::int32_t>(dims::kMaxStepTokens, hi - pos);
            CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, ids.data() + pos,
                                       sizeof(std::int32_t) * std::size_t(w),
                                       cudaMemcpyHostToDevice, s));
            TargetForwardOptions opts;
            opts.T                   = w;
            opts.pos0_host           = pos;
            opts.logit_rows          = w;
            opts.capture_dflash_taps = false;
            opts.use_w4a4_mlp        = rt_.options().use_w4a4_mlp;
            opts.ablation            = rt_.ablation().active ? &rt_.ablation() : nullptr;
            forward_target(rt_.weights(), st, ws, ws.token_ids, opts, s);
            on_window(w, ws.logits, s);
            pos += w;
        }
        rt_.set_position(hi);
    }

    json cmd_logprobs_topk(const json& req) {
        const auto t0           = Clock::now();
        const std::int32_t K    = req.value("k", 64);
        const std::string fvals = req.at("out_vals").get<std::string>();
        const std::string fids  = req.at("out_ids").get<std::string>();
        const auto& seqs        = req.at("seqs");

        std::size_t total_pos = 0;
        for (const auto& s : seqs) {
            total_pos += std::size_t(s.at("logit_end").get<std::int32_t>() -
                                     s.at("logit_start").get<std::int32_t>());
        }
        std::vector<float> all_vals(total_pos * std::size_t(K));
        std::vector<std::int32_t> all_ids(total_pos * std::size_t(K));
        std::size_t cursor = 0;

        for (const auto& s : seqs) {
            const auto ids        = s.at("ids").get<std::vector<std::int32_t>>();
            const std::int32_t lo = s.at("logit_start").get<std::int32_t>();
            const std::int32_t hi = s.at("logit_end").get<std::int32_t>();
            eval_logit_window(ids, lo, hi, [&](std::int32_t w, const float* logits, cudaStream_t st) {
                ablate::ablate_log_softmax_topk(logits, w, dims::kVocab, K, d_topk_vals_,
                                                d_topk_ids_, st);
                CUDA_CHECK(cudaMemcpyAsync(all_vals.data() + cursor * std::size_t(K), d_topk_vals_,
                                           sizeof(float) * std::size_t(w) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaMemcpyAsync(all_ids.data() + cursor * std::size_t(K), d_topk_ids_,
                                           sizeof(std::int32_t) * std::size_t(w) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                cursor += std::size_t(w);
            });
        }
        write_bin(fvals, all_vals);
        write_bin(fids, all_ids);
        return {{"ok", true}, {"positions", total_pos}, {"k", K}, {"seconds", elapsed_sec(t0)}};
    }

    json cmd_kld_against(const json& req) {
        const auto t0           = Clock::now();
        const std::int32_t K    = req.value("k", 64);
        const std::string fvals = req.at("ref_vals").get<std::string>();
        const std::string fids  = req.at("ref_ids").get<std::string>();
        const auto& seqs        = req.at("seqs");

        std::size_t total_pos = 0;
        for (const auto& s : seqs) {
            total_pos += std::size_t(s.at("logit_end").get<std::int32_t>() -
                                     s.at("logit_start").get<std::int32_t>());
        }
        const auto ref_vals = read_bin<float>(fvals, total_pos * std::size_t(K));
        const auto ref_ids  = read_bin<std::int32_t>(fids, total_pos * std::size_t(K));

        std::vector<float> h_kld(dims::kMaxStepTokens);
        double sum_kld     = 0.0;
        double max_kld     = 0.0;
        std::size_t cursor = 0;

        for (const auto& s : seqs) {
            const auto ids        = s.at("ids").get<std::vector<std::int32_t>>();
            const std::int32_t lo = s.at("logit_start").get<std::int32_t>();
            const std::int32_t hi = s.at("logit_end").get<std::int32_t>();
            eval_logit_window(ids, lo, hi, [&](std::int32_t w, const float* logits, cudaStream_t st) {
                CUDA_CHECK(cudaMemcpyAsync(d_topk_vals_, ref_vals.data() + cursor * std::size_t(K),
                                           sizeof(float) * std::size_t(w) * std::size_t(K),
                                           cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(d_topk_ids_, ref_ids.data() + cursor * std::size_t(K),
                                           sizeof(std::int32_t) * std::size_t(w) * std::size_t(K),
                                           cudaMemcpyHostToDevice, st));
                ablate::ablate_kld_against(logits, d_topk_vals_, d_topk_ids_, w, dims::kVocab, K,
                                           d_kld_out_, st);
                CUDA_CHECK(cudaMemcpyAsync(h_kld.data(), d_kld_out_,
                                           sizeof(float) * std::size_t(w), cudaMemcpyDeviceToHost,
                                           st));
                CUDA_CHECK(cudaStreamSynchronize(st));
                for (std::int32_t i = 0; i < w; ++i) {
                    sum_kld += double(h_kld[std::size_t(i)]);
                    max_kld = std::max(max_kld, double(h_kld[std::size_t(i)]));
                }
                cursor += std::size_t(w);
            });
        }
        return {
            {"ok", true},
            {"positions", total_pos},
            {"mean_kld", total_pos > 0 ? sum_kld / double(total_pos) : 0.0},
            {"max_kld", max_kld},
            {"seconds", elapsed_sec(t0)},
        };
    }

    text::TextFrontend frontend_;
    ModelRuntime rt_;
    StepRunner runner_;
    cublasHandle_t cublas_    = nullptr;
    __nv_bfloat16* d_reads_   = nullptr;
    float* d_abl_dirs_        = nullptr;
    float* d_abl_weights_     = nullptr;
    float* d_obl_u_           = nullptr;
    std::size_t d_obl_u_cap_  = 0;
    float* d_obl_v_           = nullptr;
    std::size_t d_obl_v_cap_  = 0;
    float* d_topk_vals_       = nullptr;
    std::int32_t* d_topk_ids_ = nullptr;
    float* d_kld_out_         = nullptr;
};

} // namespace

int main(int argc, char** argv) {
    CliArgs args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "mengine-ablate: " << e.what() << '\n'
                  << "usage: " << argv[0] << " --model-dir PATH [--dflash-dir PATH] [engine flags]\n";
        return 1;
    }
    if (args.help_requested) {
        std::cout << "usage: " << argv[0] << " --model-dir PATH [--dflash-dir PATH] [engine flags]\n"
                  << "Persistent JSON-lines GPU worker for Heretic-style directional abliteration.\n\n"
                  << serve::engine_flags_usage();
        return 0;
    }

    // Route all spdlog output to stderr so stdout stays pure JSON-lines.
    auto stderr_logger = spdlog::stderr_color_mt("mengine-ablate");
    spdlog::set_default_logger(stderr_logger);
    serve::configure_logging(args.log_level);

    try {
        AblationWorker worker(args);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            json resp;
            try {
                resp = worker.handle(json::parse(line));
            } catch (const std::exception& e) {
                resp = {{"ok", false}, {"error", e.what()}};
            }
            std::cout << resp.dump() << '\n' << std::flush;
        }
        return 0;
    } catch (const StartupError& e) {
        spdlog::critical("startup failed: {}", e.what());
        return e.exit_code();
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 1;
    }
}
