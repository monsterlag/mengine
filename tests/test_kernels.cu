// Unit tests for all mengine CUDA kernels against exact FP32 CPU oracles.
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/attention/kv_nvfp4_d128.cuh"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "kernels/nvfp4/nvfp4.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace mengine;
using namespace mengine::kernels;

int g_failures = 0;

void check_cond(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

float e2m1_lut(int code) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[code & 0xF];
}

float e4m3_to_f32(std::uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

std::uint8_t f32_to_e4m3(float x) {
    return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__nv_bfloat16 f2bf(float x) { return __float2bfloat16_rn(x); }
float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

struct HostNvfp4 {
    std::int32_t N = 0;
    std::int32_t K = 0;
    float scale2   = 1.0f;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
    std::vector<float> deq;
    std::uint8_t* d_codes  = nullptr;
    std::uint8_t* d_scales = nullptr;

    Nvfp4Matrix view() const { return {d_codes, d_scales, scale2, N, K}; }

    void free_dev() {
        if (d_codes) cudaFree(d_codes);
        if (d_scales) cudaFree(d_scales);
        d_codes = d_scales = nullptr;
    }
};

HostNvfp4 make_random_nvfp4(std::int32_t N, std::int32_t K, std::mt19937& rng,
                            float scale2 = 0.0015f) {
    HostNvfp4 m;
    m.N      = N;
    m.K      = K;
    m.scale2 = scale2;
    m.codes.resize(std::size_t(N) * (K / 2));
    m.scales.resize(std::size_t(N) * (K / 16));
    m.deq.resize(std::size_t(N) * K);

    std::uniform_int_distribution<int> code_dist(0, 15);
    std::uniform_real_distribution<float> sc_dist(0.05f, 4.0f);

    for (std::int32_t n = 0; n < N; ++n) {
        for (std::int32_t b = 0; b < K / 16; ++b) {
            const std::uint8_t sb               = f32_to_e4m3(sc_dist(rng));
            m.scales[std::size_t(n) * (K / 16) + b] = sb;
            const float sf                      = e4m3_to_f32(sb) * scale2;
            for (int i = 0; i < 8; ++i) {
                const int lo = code_dist(rng);
                const int hi = code_dist(rng);
                m.codes[std::size_t(n) * (K / 2) + b * 8 + i] =
                    static_cast<std::uint8_t>((hi << 4) | lo);
                m.deq[std::size_t(n) * K + b * 16 + 2 * i + 0] = e2m1_lut(lo) * sf;
                m.deq[std::size_t(n) * K + b * 16 + 2 * i + 1] = e2m1_lut(hi) * sf;
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&m.d_codes, m.codes.size()));
    CUDA_CHECK(cudaMalloc(&m.d_scales, m.scales.size()));
    CUDA_CHECK(cudaMemcpy(m.d_codes, m.codes.data(), m.codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.d_scales, m.scales.data(), m.scales.size(), cudaMemcpyHostToDevice));
    return m;
}

template <typename T>
T* alloc_and_upload(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
std::vector<T> download(const T* d, std::size_t count) {
    std::vector<T> h(count);
    CUDA_CHECK(cudaMemcpy(h.data(), d, count * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

float max_rel_err(const std::vector<float>& ref, const std::vector<float>& got) {
    float max_abs = 0.0f;
    float max_ref = 1e-6f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    return max_abs / max_ref;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return float(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12));
}

// ------------------------------------------------------------------ Test 1: NVFP4 Embed Gather
void test_nvfp4_embed(std::mt19937& rng) {
    constexpr int V = 32;
    constexpr int H = dims::kHidden; // 6656
    HostNvfp4 emb   = make_random_nvfp4(V, H, rng, 0.01f);
    std::vector<std::int32_t> toks = {0, 7, 15, 31};
    const int T = int(toks.size());

    std::int32_t* d_toks = alloc_and_upload(toks);
    __nv_bfloat16* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, std::size_t(T) * H * sizeof(__nv_bfloat16)));

    for (bool do_norm : {false, true}) {
        nvfp4_embed_gather(emb.view(), d_toks, T, do_norm, dims::kRmsEps, d_out, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_bf = download(d_out, std::size_t(T) * H);
        std::vector<float> got(got_bf.size()), ref(got_bf.size());
        for (int t = 0; t < T; ++t) {
            const int id = toks[t];
            double ss = 0.0;
            for (int d = 0; d < H; ++d) {
                float v = emb.deq[std::size_t(id) * H + d];
                ss += double(v) * double(v);
            }
            float rstd = do_norm ? float(1.0 / std::sqrt(ss / H + double(dims::kRmsEps))) : 1.0f;
            for (int d = 0; d < H; ++d) {
                ref[std::size_t(t) * H + d] = emb.deq[std::size_t(id) * H + d] * rstd;
                got[std::size_t(t) * H + d] = bf2f(got_bf[std::size_t(t) * H + d]);
            }
        }
        float rel = max_rel_err(ref, got);
        std::printf("[embed do_norm=%d] max_rel_err=%.6f\n", int(do_norm), rel);
        check_cond(rel < 0.01f, "nvfp4_embed_gather accuracy");
    }

    cudaFree(d_toks);
    cudaFree(d_out);
    emb.free_dev();
}

// ------------------------------------------------------------------ Test 2: NVFP4 Linear + SwiGLU + QKVG + LM Head
void test_nvfp4_gemms(std::mt19937& rng) {
    constexpr int K = 512;
    constexpr int N = 256;
    HostNvfp4 w     = make_random_nvfp4(N, K, rng, 0.005f);

    void* scratch_mem = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch_mem, nvfp4_act_scratch_bytes(300, 6656)));
    Nvfp4ActScratch scratch = bind_nvfp4_act_scratch(scratch_mem, 300, 6656);

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    for (int T : {1, 5, 16, 64, 300}) {
        std::vector<__nv_bfloat16> hx(std::size_t(T) * K);
        for (auto& v : hx) v = f2bf(xdist(rng));
        std::vector<float> ref(std::size_t(T) * N, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(bf2f(hx[std::size_t(t) * K + k])) *
                           double(w.deq[std::size_t(n) * K + k]);
                }
                ref[std::size_t(t) * N + n] = float(acc);
            }
        }

        __nv_bfloat16* d_x   = alloc_and_upload(hx);
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, std::size_t(T) * N * sizeof(__nv_bfloat16)));

        // W4A16 path (BF16-MMA for T<=32, 2-term FP4 MMA for T>=64 on Blackwell, BF16-MMA elsewhere)
        nvfp4_linear_bf16(d_x, w.view(), T, d_out, false, &scratch, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_bf = download(d_out, std::size_t(T) * N);
        std::vector<float> got(got_bf.size());
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf2f(got_bf[i]);
        float cos = cosine_sim(ref, got);
        float rel = max_rel_err(ref, got);
        std::printf("[linear W4A16 T=%d] cos=%.6f rel=%.5f\n", T, cos, rel);
        check_cond(cos > 0.9995f && rel < 0.03f, "nvfp4_linear W4A16 accuracy");

        // W4A4 path (uses 1-term FP4 MMA for T>16 on Blackwell, including TMA at T=300!)
        if (T == 64 || T == 300) {
            nvfp4_linear_bf16(d_x, w.view(), T, d_out, true, &scratch, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got_bf = download(d_out, std::size_t(T) * N);
            for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf2f(got_bf[i]);
            float cos4 = cosine_sim(ref, got);
            std::printf("[linear W4A4  T=%d] cos=%.6f\n", T, cos4);
            check_cond(cos4 > 0.985f, "nvfp4_linear W4A4 accuracy");

            // Also verify W4A16 BF16-MMA path explicitly by passing scratch = nullptr
            nvfp4_linear_bf16(d_x, w.view(), T, d_out, false, nullptr, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got_bf = download(d_out, std::size_t(T) * N);
            for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf2f(got_bf[i]);
            float cos_bf = cosine_sim(ref, got);
            float rel_bf = max_rel_err(ref, got);
            std::printf("[linear BF16-MMA T=%d] cos=%.6f rel=%.5f\n", T, cos_bf, rel_bf);
            check_cond(cos_bf > 0.9998f && rel_bf < 0.015f, "nvfp4_linear BF16-MMA accuracy");
        }

        // SwiGLU interleaved test
        nvfp4_gate_up_swiglu(d_x, w.view(), T, d_out, false, nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto swi_bf = download(d_out, std::size_t(T) * (N / 2));
        std::vector<float> swi_ref(std::size_t(T) * (N / 2)), swi_got(swi_bf.size());
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N / 2; ++j) {
                float g = ref[std::size_t(t) * N + 2 * j];
                float u = ref[std::size_t(t) * N + 2 * j + 1];
                swi_ref[std::size_t(t) * (N / 2) + j] = (g / (1.0f + std::exp(-g))) * u;
                swi_got[std::size_t(t) * (N / 2) + j] = bf2f(swi_bf[std::size_t(t) * (N / 2) + j]);
            }
        }
        float cos_swi = cosine_sim(swi_ref, swi_got);
        std::printf("[swiglu T=%d] cos=%.6f\n", T, cos_swi);
        check_cond(cos_swi > 0.9995f, "nvfp4_gate_up_swiglu accuracy");

        // LM head softcap test for T <= 16
        if (T <= 16) {
            float* d_logits = nullptr;
            CUDA_CHECK(cudaMalloc(&d_logits, std::size_t(T) * N * sizeof(float)));
            nvfp4_lm_head_logits(d_x, w.view(), T, dims::kOutputMultiplier, dims::kFinalLogitSoftcap,
                                 d_logits, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto lg = download(d_logits, std::size_t(T) * N);
            std::vector<float> lref(ref.size());
            const float inv = dims::kOutputMultiplier / dims::kFinalLogitSoftcap;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                lref[i] = dims::kFinalLogitSoftcap * std::tanh(ref[i] * inv);
            }
            float lrel = max_rel_err(lref, lg);
            std::printf("[lm_head T=%d] rel=%.6f\n", T, lrel);
            check_cond(lrel < 0.005f, "nvfp4_lm_head_logits accuracy");
            cudaFree(d_logits);
        }

        cudaFree(d_x);
        cudaFree(d_out);
    }

    // Deferred-softcap lm_head + dflash_topk16 test (T=15, N=2048, K=512), both HW NVFP4
    // (scratch != nullptr) and BF16-MMA fallback (scratch == nullptr), vs exact CPU oracle!
    {
        constexpr int T15 = 15;
        constexpr int Nlm = 2048;
        HostNvfp4 wlm     = make_random_nvfp4(Nlm, K, rng, 0.005f);
        std::vector<__nv_bfloat16> hx(std::size_t(T15) * K);
        for (auto& v : hx) v = f2bf(xdist(rng));
        __nv_bfloat16* d_x = alloc_and_upload(hx);

        float* d_logits           = nullptr;
        unsigned long long* d_tws = nullptr;
        float* d_vals             = nullptr;
        std::int32_t* d_ids       = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, std::size_t(T15) * Nlm * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tws, dflash_topk_workspace_bytes()));
        CUDA_CHECK(cudaMalloc(&d_vals, T15 * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, T15 * 16 * sizeof(std::int32_t)));

        const float mult = dims::kOutputMultiplier;
        const float cap  = dims::kFinalLogitSoftcap;
        std::vector<std::vector<std::pair<float, int>>> ref_top(T15);
        for (int t = 0; t < T15; ++t) {
            std::vector<std::pair<float, int>> row(Nlm);
            for (int n = 0; n < Nlm; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(bf2f(hx[std::size_t(t) * K + k])) *
                           double(wlm.deq[std::size_t(n) * K + k]);
                }
                float v = float(acc) * mult;
                v       = cap * std::tanh(v / cap);
                row[n]  = {v, n};
            }
            std::partial_sort(row.begin(), row.begin() + 16, row.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first)
                                                              : (a.second < b.second);
                              });
            row.resize(16);
            ref_top[t] = std::move(row);
        }

        for (int mode = 0; mode < 2; ++mode) {
            const Nvfp4ActScratch* sc = (mode == 0) ? &scratch : nullptr;
            nvfp4_lm_head_logits(d_x, wlm.view(), T15, 1.0f, 0.0f, d_logits, nullptr, sc);
            dflash_topk16(d_logits, T15, Nlm, d_tws, d_vals, d_ids, nullptr, mult, cap);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto gv = download(d_vals, T15 * 16);
            auto gi = download(d_ids, T15 * 16);
            int top1_ok        = 0;
            float max_val_diff = 0.0f;
            for (int t = 0; t < T15; ++t) {
                if (gi[t * 16] == ref_top[t][0].second) ++top1_ok;
                for (int k = 0; k < 16; ++k) {
                    max_val_diff =
                        std::max(max_val_diff, std::fabs(gv[t * 16 + k] - ref_top[t][k].first));
                }
            }
            std::printf("[lm_head+topk16 deferred softcap %s] top1=%d/%d max_val_diff=%.5f\n",
                        mode == 0 ? "hw_fp4" : "bf16_mma", top1_ok, T15, max_val_diff);
            check_cond(top1_ok == T15 && max_val_diff < 0.01f, "lm_head deferred softcap exactness");
        }

        cudaFree(d_x);
        cudaFree(d_logits);
        cudaFree(d_tws);
        cudaFree(d_vals);
        cudaFree(d_ids);
        wlm.free_dev();
    }

    // QKVG split test at full Muse Glimmer dimensions (N=8704, K=6656) for T=1, 4, 64
    HostNvfp4 wqkvg = make_random_nvfp4(dims::kQkvgDim, dims::kHidden, rng, 0.001f);
    for (int T : {1, 4, 64}) {
        std::vector<__nv_bfloat16> hx(std::size_t(T) * dims::kHidden);
        for (auto& v : hx) v = f2bf(xdist(rng));
        __nv_bfloat16* d_x = alloc_and_upload(hx);
        __nv_bfloat16 *dq, *dk, *dv, *dg;
        CUDA_CHECK(cudaMalloc(&dq, std::size_t(T) * dims::kQDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dk, std::size_t(T) * dims::kKvDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dv, std::size_t(T) * dims::kKvDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dg, std::size_t(T) * dims::kGateDim * sizeof(__nv_bfloat16)));
        nvfp4_qkvg_proj(d_x, wqkvg.view(), T, dq, dk, dv, dg, nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto hq = download(dq, std::size_t(T) * dims::kQDim);
        auto hk = download(dk, std::size_t(T) * dims::kKvDim);
        auto hv = download(dv, std::size_t(T) * dims::kKvDim);
        auto hg = download(dg, std::size_t(T) * dims::kGateDim);

        // Spot check row 0 and last row across all 4 outputs
        std::vector<float> ref_spot, got_spot;
        for (int t : {0, T - 1}) {
            auto dot_row = [&](int n) {
                double a = 0;
                for (int k = 0; k < dims::kHidden; ++k)
                    a += double(bf2f(hx[std::size_t(t) * dims::kHidden + k])) *
                         double(wqkvg.deq[std::size_t(n) * dims::kHidden + k]);
                return float(a);
            };
            ref_spot.push_back(dot_row(0));
            got_spot.push_back(bf2f(hq[std::size_t(t) * dims::kQDim]));
            ref_spot.push_back(dot_row(dims::kQDim + 5));
            got_spot.push_back(bf2f(hk[std::size_t(t) * dims::kKvDim + 5]));
            ref_spot.push_back(dot_row(dims::kQDim + dims::kKvDim + 13));
            got_spot.push_back(bf2f(hv[std::size_t(t) * dims::kKvDim + 13]));
            ref_spot.push_back(dot_row(dims::kQDim + 2 * dims::kKvDim + 77));
            got_spot.push_back(bf2f(hg[std::size_t(t) * dims::kGateDim + 77]));
        }
        float rel = max_rel_err(ref_spot, got_spot);
        std::printf("[qkvg T=%d] rel=%.6f\n", T, rel);
        check_cond(rel < 0.015f, "nvfp4_qkvg_proj accuracy");
        cudaFree(d_x);
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dg);
    }
    wqkvg.free_dev();
    cudaFree(scratch_mem);
    w.free_dev();
}

// ------------------------------------------------------------------ Test 3: Sandwich Norm + Tap
void test_norm(std::mt19937& rng) {
    constexpr int T = 4;
    constexpr int H = dims::kHidden;
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<__nv_bfloat16> hsub(T * H), hres(T * H);
    std::vector<float> hpostw(H), hprew(H);
    for (int i = 0; i < T * H; ++i) {
        hsub[i] = f2bf(dist(rng));
        hres[i] = f2bf(dist(rng));
    }
    for (int i = 0; i < H; ++i) {
        hpostw[i] = 1.0f + 0.1f * dist(rng);
        hprew[i]  = 1.0f + 0.1f * dist(rng);
    }

    __nv_bfloat16* d_sub  = alloc_and_upload(hsub);
    __nv_bfloat16* d_res  = alloc_and_upload(hres);
    __nv_bfloat16* d_next = nullptr;
    __nv_bfloat16* d_tap  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_next, T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tap, T * 5 * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_tap, 0, T * 5 * H * sizeof(__nv_bfloat16)));
    float* d_postw = alloc_and_upload(hpostw);
    float* d_prew  = alloc_and_upload(hprew);

    post_norm_add_pre_norm_bf16(d_sub, d_postw, dims::kPostNormEps, d_res, d_prew,
                                dims::kRmsEps, d_next, T, d_tap, 2, 1, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto got_res  = download(d_res, T * H);
    auto got_next = download(d_next, T * H);
    auto got_tap  = download(d_tap, T * 5 * H);

    std::vector<float> ref_next(T * H), g_next(T * H);
    for (int t = 0; t < T; ++t) {
        double ss1 = 0;
        for (int d = 0; d < H; ++d) {
            float v = bf2f(hsub[t * H + d]);
            ss1 += double(v) * double(v);
        }
        float r1 = float(1.0 / std::sqrt(ss1 / H + double(dims::kPostNormEps)));
        std::vector<float> res_new(H);
        double ss2 = 0;
        for (int d = 0; d < H; ++d) {
            float normed = bf2f(f2bf(bf2f(hsub[t * H + d]) * r1 * hpostw[d]));
            float rn     = bf2f(f2bf(bf2f(hres[t * H + d]) + normed));
            res_new[d]   = rn;
            ss2 += double(rn) * double(rn);
        }
        float r2 = float(1.0 / std::sqrt(ss2 / H + double(dims::kRmsEps)));
        for (int d = 0; d < H; ++d) {
            ref_next[t * H + d] = res_new[d] * r2 * hprew[d];
            g_next[t * H + d]   = bf2f(got_next[t * H + d]);
            if (t >= 1) {
                float tap_v = bf2f(got_tap[((t - 1) * 5 + 2) * H + d]);
                if (std::fabs(tap_v - bf2f(got_res[t * H + d])) > 1e-5f) {
                    check_cond(false, "tap mismatch");
                    break;
                }
            }
        }
    }
    float rel = max_rel_err(ref_next, g_next);
    std::printf("[sandwich norm + tap] rel=%.6f\n", rel);
    check_cond(rel < 0.015f, "post_norm_add_pre_norm_bf16 accuracy");

    cudaFree(d_sub);
    cudaFree(d_res);
    cudaFree(d_next);
    cudaFree(d_tap);
    cudaFree(d_postw);
    cudaFree(d_prew);
}

// ------------------------------------------------------------------ Test 4: Local SWA & Global NVFP4/BF16 Attention
void test_attention(std::mt19937& rng) {
    constexpr int Q = dims::kQHeads;  // 32
    constexpr int KV = dims::kKvHeads; // 2
    constexpr int D = dims::kHeadDim;    // 128
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    float* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, attention_decode_workspace_bytes(16)));

    // --- 4a. Local SWA-2048 RoPE (prefill T=32 followed by decode T=1 at pos 32)
    constexpr int Tpre = 32;
    SwaKvLayer swa;
    const std::size_t ring_elems = std::size_t(dims::kSwaRingCap) * KV * D;
    CUDA_CHECK(cudaMalloc(&swa.k_ring, ring_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&swa.v_ring, ring_elems * sizeof(__nv_bfloat16)));

    std::vector<__nv_bfloat16> hq(Tpre * Q * D), hk(Tpre * KV * D), hv(Tpre * KV * D),
        hgate(Tpre * Q * D);
    for (auto& v : hq) v = f2bf(dist(rng));
    for (auto& v : hk) v = f2bf(dist(rng));
    for (auto& v : hv) v = f2bf(dist(rng));
    for (auto& v : hgate) v = f2bf(dist(rng));

    __nv_bfloat16* dq = alloc_and_upload(hq);
    __nv_bfloat16* dk = alloc_and_upload(hk);
    __nv_bfloat16* dv = alloc_and_upload(hv);
    __nv_bfloat16* dg = alloc_and_upload(hgate);
    __nv_bfloat16* dout = nullptr;
    CUDA_CHECK(cudaMalloc(&dout, Tpre * Q * D * sizeof(__nv_bfloat16)));

    qk_norm_rope_local(dq, dk, dv, swa, Tpre, 0, nullptr, /*write_ring=*/false, nullptr);
    attention_local_swa(dq, dk, dv, dg, swa, Tpre, 0, nullptr, dout, d_ws, nullptr);
    swa_kv_ring_commit(dk, dv, swa, Tpre, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Download post-RoPE Q/K and check BOTH QK-norm/RoPE against CPU reference AND attention!
    auto q_post = download(dq, hq.size());
    auto k_post = download(dk, hk.size());
    auto out_pre = download(dout, hq.size());
    {
        std::vector<float> qref(D), qgot(D), kref(D), kgot(D);
        for (int t : {0, 5, Tpre - 1}) {
            // Check Q head 3 and K head 1 against exact FP64 RMSNorm + NeoX RoPE (theta=500000).
            double qss = 0.0, kss = 0.0;
            for (int d = 0; d < D; ++d) {
                const double qx = double(bf2f(hq[(t * Q + 3) * D + d]));
                const double kx = double(bf2f(hk[(t * KV + 1) * D + d]));
                qss += qx * qx;
                kss += kx * kx;
            }
            const double qrstd = 1.0 / std::sqrt(qss / double(D) + double(dims::kRmsEps));
            const double krstd = 1.0 / std::sqrt(kss / double(D) + double(dims::kRmsEps));
            for (int p = 0; p < D / 2; ++p) {
                const double ang = double(t) * std::pow(500000.0, -2.0 * double(p) / double(D));
                const double cs = std::cos(ang), sn = std::sin(ang);
                const double q0 = double(bf2f(hq[(t * Q + 3) * D + p])) * qrstd;
                const double q1 = double(bf2f(hq[(t * Q + 3) * D + p + D / 2])) * qrstd;
                qref[p]         = float(q0 * cs - q1 * sn);
                qref[p + D / 2] = float(q1 * cs + q0 * sn);
                qgot[p]         = bf2f(q_post[(t * Q + 3) * D + p]);
                qgot[p + D / 2] = bf2f(q_post[(t * Q + 3) * D + p + D / 2]);
                const double k0 = double(bf2f(hk[(t * KV + 1) * D + p])) * krstd;
                const double k1 = double(bf2f(hk[(t * KV + 1) * D + p + D / 2])) * krstd;
                kref[p]         = float(k0 * cs - k1 * sn);
                kref[p + D / 2] = float(k1 * cs + k0 * sn);
                kgot[p]         = bf2f(k_post[(t * KV + 1) * D + p]);
                kgot[p + D / 2] = bf2f(k_post[(t * KV + 1) * D + p + D / 2]);
            }
            check_cond(max_rel_err(qref, qgot) < 0.01f, "qk_norm_rope_local Q CPU ref");
            check_cond(max_rel_err(kref, kgot) < 0.01f, "qk_norm_rope_local K CPU ref");
        }
    }
    {
        const int t = Tpre - 1;
        const int h = 5;
        const int kvh = h / dims::kGqaGroup;
        std::vector<double> scores(Tpre);
        double mx = -1e30;
        for (int s = 0; s <= t; ++s) {
            double dot = 0;
            for (int d = 0; d < D; ++d) {
                dot += double(bf2f(q_post[(t * Q + h) * D + d])) *
                       double(bf2f(k_post[(s * KV + kvh) * D + d]));
            }
            scores[s] = dot * double(dims::kAttnScale);
            mx = std::max(mx, scores[s]);
        }
        double denom = 0;
        for (int s = 0; s <= t; ++s) {
            scores[s] = std::exp(scores[s] - mx);
            denom += scores[s];
        }
        std::vector<float> ref(D), got(D);
        for (int d = 0; d < D; ++d) {
            double acc = 0;
            for (int s = 0; s <= t; ++s)
                acc += (scores[s] / denom) * double(bf2f(hv[(s * KV + kvh) * D + d]));
            float gval = bf2f(hgate[(t * Q + h) * D + d]);
            float sig = 1.0f / (1.0f + std::exp(-gval));
            ref[d] = float(acc) * sig;
            got[d] = bf2f(out_pre[(t * Q + h) * D + d]);
        }
        float rel = max_rel_err(ref, got);
        std::printf("[local SWA prefill] rel=%.6f\n", rel);
        check_cond(rel < 0.015f, "attention_local_swa prefill accuracy");
    }

    // Now test decode T=1 at pos=Tpre reading ring!
    std::int32_t pos_dec = Tpre;
    std::int32_t* d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pos, &pos_dec, sizeof(std::int32_t), cudaMemcpyHostToDevice));
    qk_norm_rope_local(dq, dk, dv, swa, 1, 0, d_pos, /*write_ring=*/true, nullptr);
    attention_local_swa(dq, nullptr, nullptr, dg, swa, 1, 0, d_pos, dout, d_ws, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto out_dec = download(dout, Q * D);
    auto q_dec   = download(dq, Q * D);
    auto k_ring_h = download(swa.k_ring, (Tpre + 1) * KV * D);
    auto v_ring_h = download(swa.v_ring, (Tpre + 1) * KV * D);
    {
        const int h = 19;
        const int kvh = h / dims::kGqaGroup;
        std::vector<double> scores(Tpre + 1);
        double mx = -1e30;
        for (int s = 0; s <= Tpre; ++s) {
            double dot = 0;
            for (int d = 0; d < D; ++d) {
                dot += double(bf2f(q_dec[h * D + d])) *
                       double(bf2f(k_ring_h[(s * KV + kvh) * D + d]));
            }
            scores[s] = dot * double(dims::kAttnScale);
            mx = std::max(mx, scores[s]);
        }
        double denom = 0;
        for (int s = 0; s <= Tpre; ++s) {
            scores[s] = std::exp(scores[s] - mx);
            denom += scores[s];
        }
        std::vector<float> ref(D), got(D);
        for (int d = 0; d < D; ++d) {
            double acc = 0;
            for (int s = 0; s <= Tpre; ++s)
                acc += (scores[s] / denom) * double(bf2f(v_ring_h[(s * KV + kvh) * D + d]));
            float gval = bf2f(hgate[h * D + d]);
            ref[d] = float(acc) / (1.0f + std::exp(-gval));
            got[d] = bf2f(out_dec[h * D + d]);
        }
        float rel = max_rel_err(ref, got);
        std::printf("[local SWA decode ] rel=%.6f\n", rel);
        check_cond(rel < 0.015f, "attention_local_swa decode accuracy");
    }

    // --- 4b. Global NoPE Attention: BF16 vs NVFP4 KV cache parity (prefill T=32 + decode T=1)
    GlobalKvLayer g_bf16{}, g_fp4{};
    g_bf16.format = KvCacheStorage::BF16;
    g_fp4.format  = KvCacheStorage::NVFP4;
    const int pages = 2; // 128 slots
    CUDA_CHECK(cudaMalloc(&g_bf16.k_bf16, std::size_t(pages) * KV * 64 * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&g_bf16.v_bf16, std::size_t(pages) * KV * 64 * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&g_fp4.k_codes, std::size_t(pages) * KV * 64 * 64));
    CUDA_CHECK(cudaMalloc(&g_fp4.v_codes, std::size_t(pages) * KV * 64 * 64));
    CUDA_CHECK(cudaMalloc(&g_fp4.k_scales, std::size_t(pages) * KV * 64 * 8));
    CUDA_CHECK(cudaMalloc(&g_fp4.v_scales, std::size_t(pages) * KV * 64 * 8));

    __nv_bfloat16* dq2 = alloc_and_upload(hq);
    __nv_bfloat16* dout2 = nullptr;
    CUDA_CHECK(cudaMalloc(&dout2, Tpre * Q * D * sizeof(__nv_bfloat16)));

    // Restore original dq & dk
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    qk_norm_global_kv_write(dq, dk, dv, g_bf16, Tpre, 0, nullptr, nullptr);
    qk_norm_global_kv_write(dq2, dk, dv, g_fp4, Tpre, 0, nullptr, nullptr);

    attention_global_nope(dq, dg, g_bf16, Tpre, 0, nullptr, dout, d_ws, nullptr);
    attention_global_nope(dq2, dg, g_fp4, Tpre, 0, nullptr, dout2, d_ws, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto g_out_bf = download(dout, hq.size());
    auto g_out_fp = download(dout2, hq.size());
    std::vector<float> f_bf(g_out_bf.size()), f_fp(g_out_fp.size());
    for (std::size_t i = 0; i < f_bf.size(); ++i) {
        f_bf[i] = bf2f(g_out_bf[i]);
        f_fp[i] = bf2f(g_out_fp[i]);
    }
    float cos_pre = cosine_sim(f_bf, f_fp);
    // Also verify GPU NVFP4 decode vs GPU NVFP4 prefill on token Tpre-1 AND against exact CPU NVFP4-KV oracle!
    auto fp_kc = download(g_fp4.k_codes, std::size_t(pages) * KV * 64 * 64);
    auto fp_vc = download(g_fp4.v_codes, std::size_t(pages) * KV * 64 * 64);
    auto fp_ks = download(g_fp4.k_scales, std::size_t(pages) * KV * 64 * 8);
    auto fp_vs = download(g_fp4.v_scales, std::size_t(pages) * KV * 64 * 8);
    auto q2_h  = download(dq2, hq.size());
    {
        const int t   = Tpre - 1;
        const int h   = 11;
        const int kvh = h / dims::kGqaGroup;
        auto deq_kv = [&](const std::vector<std::uint8_t>& c, const std::vector<std::uint8_t>& s,
                          int pos, int d) {
            std::int64_t coff = global_kv_offset<kKvNvfp4CodeBytes>(pos, kvh, d / 2);
            std::int64_t soff = global_kv_offset<kKvNvfp4Groups>(pos, kvh, d / 16);
            int nib = (d & 1) ? (c[coff] >> 4) : (c[coff] & 0xF);
            return e2m1_lut(nib) * e4m3_to_f32(s[soff]);
        };
        std::vector<double> scores(Tpre);
        double mx = -1e30;
        for (int s = 0; s <= t; ++s) {
            double dot = 0;
            for (int d = 0; d < D; ++d)
                dot += double(bf2f(q2_h[(t * Q + h) * D + d])) * double(deq_kv(fp_kc, fp_ks, s, d));
            scores[s] = dot * double(dims::kAttnScale);
            mx        = std::max(mx, scores[s]);
        }
        double denom = 0;
        for (int s = 0; s <= t; ++s) {
            scores[s] = std::exp(scores[s] - mx);
            denom += scores[s];
        }
        std::vector<float> ref(D), got(D);
        for (int d = 0; d < D; ++d) {
            double acc = 0;
            for (int s = 0; s <= t; ++s)
                acc += (scores[s] / denom) * double(deq_kv(fp_vc, fp_vs, s, d));
            float gv = bf2f(hgate[(t * Q + h) * D + d]);
            ref[d]   = float(acc) / (1.0f + std::exp(-gv));
            got[d]   = bf2f(g_out_fp[(t * Q + h) * D + d]);
        }
        float rel_fp4 = max_rel_err(ref, got);
        std::printf("[global NoPE prefill NVFP4 oracle] rel=%.6f (vs BF16 cos=%.6f)\n", rel_fp4,
                    cos_pre);
        check_cond(rel_fp4 < 0.015f && cos_pre > 0.97f, "global NoPE prefill NVFP4 exactness");
    }

    // Decode T=1 at pos=32
    qk_norm_global_kv_write(dq, dk, dv, g_bf16, 1, 0, d_pos, nullptr);
    qk_norm_global_kv_write(dq2, dk, dv, g_fp4, 1, 0, d_pos, nullptr);
    attention_global_nope(dq, dg, g_bf16, 1, 0, d_pos, dout, d_ws, nullptr);
    attention_global_nope(dq2, dg, g_fp4, 1, 0, d_pos, dout2, d_ws, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto gd_bf = download(dout, Q * D);
    auto gd_fp = download(dout2, Q * D);
    std::vector<float> fd_bf(gd_bf.size()), fd_fp(gd_fp.size());
    for (std::size_t i = 0; i < fd_bf.size(); ++i) {
        fd_bf[i] = bf2f(gd_bf[i]);
        fd_fp[i] = bf2f(gd_fp[i]);
    }
    float cos_dec = cosine_sim(fd_bf, fd_fp);
    // Exact CPU NVFP4-KV decode oracle check
    fp_kc = download(g_fp4.k_codes, std::size_t(pages) * KV * 64 * 64);
    fp_vc = download(g_fp4.v_codes, std::size_t(pages) * KV * 64 * 64);
    fp_ks = download(g_fp4.k_scales, std::size_t(pages) * KV * 64 * 8);
    fp_vs = download(g_fp4.v_scales, std::size_t(pages) * KV * 64 * 8);
    auto q2d = download(dq2, Q * D);
    {
        const int h   = 23;
        const int kvh = h / dims::kGqaGroup;
        auto deq_kv = [&](const std::vector<std::uint8_t>& c, const std::vector<std::uint8_t>& s,
                          int pos, int d) {
            std::int64_t coff = global_kv_offset<kKvNvfp4CodeBytes>(pos, kvh, d / 2);
            std::int64_t soff = global_kv_offset<kKvNvfp4Groups>(pos, kvh, d / 16);
            int nib = (d & 1) ? (c[coff] >> 4) : (c[coff] & 0xF);
            return e2m1_lut(nib) * e4m3_to_f32(s[soff]);
        };
        std::vector<double> scores(Tpre + 1);
        double mx = -1e30;
        for (int s = 0; s <= Tpre; ++s) {
            double dot = 0;
            for (int d = 0; d < D; ++d)
                dot += double(bf2f(q2d[h * D + d])) * double(deq_kv(fp_kc, fp_ks, s, d));
            scores[s] = dot * double(dims::kAttnScale);
            mx        = std::max(mx, scores[s]);
        }
        double denom = 0;
        for (int s = 0; s <= Tpre; ++s) {
            scores[s] = std::exp(scores[s] - mx);
            denom += scores[s];
        }
        std::vector<float> ref(D), got(D);
        for (int d = 0; d < D; ++d) {
            double acc = 0;
            for (int s = 0; s <= Tpre; ++s)
                acc += (scores[s] / denom) * double(deq_kv(fp_vc, fp_vs, s, d));
            float gv = bf2f(hgate[h * D + d]);
            ref[d]   = float(acc) / (1.0f + std::exp(-gv));
            got[d]   = bf2f(gd_fp[h * D + d]);
        }
        float rel_fp4 = max_rel_err(ref, got);
        std::printf("[global NoPE decode  NVFP4 oracle] rel=%.6f (vs BF16 cos=%.6f)\n", rel_fp4,
                    cos_dec);
        check_cond(rel_fp4 < 0.015f && cos_dec > 0.97f, "global NoPE decode NVFP4 exactness");
    }

    // Verify T=16 (multi-token split-K MMA!) for BOTH local SWA and global NoPE BF16/NVFP4
    {
        constexpr int Tv = 16;
        const int pos0_v = Tpre; // 32
        std::vector<__nv_bfloat16> hvq(Tv * Q * D), hvk(Tv * KV * D), hvv(Tv * KV * D),
            hvg(Tv * Q * D);
        for (auto& x : hvq) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : hvk) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : hvv) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : hvg) x = f2bf(dist(rng) * 0.5f);

        __nv_bfloat16 *dvq = alloc_and_upload(hvq), *dvk = alloc_and_upload(hvk),
                      *dvv = alloc_and_upload(hvv), *dvg = alloc_and_upload(hvg),
                      *dvq2 = alloc_and_upload(hvq), *dvout = nullptr, *dvout2 = nullptr;
        CUDA_CHECK(cudaMalloc(&dvout, Tv * Q * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dvout2, Tv * Q * D * sizeof(__nv_bfloat16)));

        // Local SWA T=16 verify
        qk_norm_rope_local(dvq, dvk, dvv, swa, Tv, 0, d_pos, true, nullptr);
        attention_local_swa(dvq, nullptr, nullptr, dvg, swa, Tv, 0, d_pos, dvout, d_ws, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_swa_v = download(dvout, Tv * Q * D);
        auto ring_k    = download(swa.k_ring, std::size_t(pos0_v + Tv) * KV * D);
        auto ring_v    = download(swa.v_ring, std::size_t(pos0_v + Tv) * KV * D);
        auto q_after   = download(dvq, Tv * Q * D);

        float max_rel_swa16 = 0.0f;
        for (int t : {0, 1, 3, 4, 7, 11, 15}) {
            const int h   = (t * 7 + 5) % Q;
            const int kvh = h / dims::kGqaGroup;
            const int qp  = pos0_v + t;
            std::vector<double> sc(qp + 1);
            double mx = -1e30;
            for (int s = 0; s <= qp; ++s) {
                double dot = 0;
                for (int d = 0; d < D; ++d)
                    dot += double(bf2f(q_after[(t * Q + h) * D + d])) *
                           double(bf2f(ring_k[(s * KV + kvh) * D + d]));
                sc[s] = dot * double(dims::kAttnScale);
                mx    = std::max(mx, sc[s]);
            }
            double den = 0;
            for (int s = 0; s <= qp; ++s) { sc[s] = std::exp(sc[s] - mx); den += sc[s]; }
            std::vector<float> ref(D), got(D);
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int s = 0; s <= qp; ++s)
                    acc += (sc[s] / den) * double(bf2f(ring_v[(s * KV + kvh) * D + d]));
                float gv = bf2f(hvg[(t * Q + h) * D + d]);
                ref[d]   = float(acc) / (1.0f + std::exp(-gv));
                got[d]   = bf2f(got_swa_v[(t * Q + h) * D + d]);
            }
            max_rel_swa16 = std::max(max_rel_swa16, max_rel_err(ref, got));
        }
        std::printf("[local SWA verify T=16] max_rel=%.6f\n", max_rel_swa16);
        check_cond(max_rel_swa16 < 0.015f, "local SWA verify T=16 exactness");

        // Global NoPE BF16 T=16 verify
        qk_norm_global_kv_write(dvq2, dvk, dvv, g_bf16, Tv, 0, d_pos, nullptr);
        attention_global_nope(dvq2, dvg, g_bf16, Tv, 0, d_pos, dvout2, d_ws, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_g_v = download(dvout2, Tv * Q * D);
        auto g_kb    = download(g_bf16.k_bf16, std::size_t(pages) * KV * 64 * D);
        auto g_vb    = download(g_bf16.v_bf16, std::size_t(pages) * KV * 64 * D);
        auto q2_aft  = download(dvq2, Tv * Q * D);

        float max_rel_g16 = 0.0f;
        for (int t : {0, 2, 5, 9, 15}) {
            const int h   = (t * 5 + 3) % Q;
            const int kvh = h / dims::kGqaGroup;
            const int qp  = pos0_v + t;
            std::vector<double> sc(qp + 1);
            double mx = -1e30;
            for (int s = 0; s <= qp; ++s) {
                double dot = 0;
                for (int d = 0; d < D; ++d)
                    dot += double(bf2f(q2_aft[(t * Q + h) * D + d])) *
                           double(bf2f(g_kb[global_kv_offset<kGlobalKvHeadDim>(s, kvh, d)]));
                sc[s] = dot * double(dims::kAttnScale);
                mx    = std::max(mx, sc[s]);
            }
            double den = 0;
            for (int s = 0; s <= qp; ++s) { sc[s] = std::exp(sc[s] - mx); den += sc[s]; }
            std::vector<float> ref(D), got(D);
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int s = 0; s <= qp; ++s)
                    acc += (sc[s] / den) *
                           double(bf2f(g_vb[global_kv_offset<kGlobalKvHeadDim>(s, kvh, d)]));
                float gv = bf2f(hvg[(t * Q + h) * D + d]);
                ref[d]   = float(acc) / (1.0f + std::exp(-gv));
                got[d]   = bf2f(got_g_v[(t * Q + h) * D + d]);
            }
            max_rel_g16 = std::max(max_rel_g16, max_rel_err(ref, got));
        }
        std::printf("[global NoPE verify T=16] max_rel=%.6f\n", max_rel_g16);
        check_cond(max_rel_g16 < 0.015f, "global NoPE verify T=16 exactness");

        cudaFree(dvq);
        cudaFree(dvq2);
        cudaFree(dvk);
        cudaFree(dvv);
        cudaFree(dvg);
        cudaFree(dvout);
        cudaFree(dvout2);
    }

    cudaFree(swa.k_ring);
    cudaFree(swa.v_ring);
    cudaFree(g_bf16.k_bf16);
    cudaFree(g_bf16.v_bf16);
    cudaFree(g_fp4.k_codes);
    cudaFree(g_fp4.v_codes);
    cudaFree(g_fp4.k_scales);
    cudaFree(g_fp4.v_scales);
    cudaFree(dq);
    cudaFree(dq2);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dg);
    cudaFree(dout);
    cudaFree(dout2);
    cudaFree(d_pos);
    cudaFree(d_ws);
}

// ------------------------------------------------------------------ Test 5: DFlash-2 Conv + TopK16 + Selector + Head Sampling
void test_dflash_and_head(std::mt19937& rng) {
    constexpr int B = dims::kDflashBlockSize; // 16
    constexpr int H = dims::kHidden;      // 6656
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 5a. dflash_conv_prepare vs exact CPU oracle
    std::vector<__nv_bfloat16> hx(B * H), hproj(B * 4 * dims::kDflashConvGroups),
        hbase(2 * 2 * H);
    for (auto& v : hx) v = f2bf(dist(rng));
    for (auto& v : hproj) v = f2bf(dist(rng));
    for (auto& v : hbase) v = f2bf(dist(rng));

    __nv_bfloat16* dx    = alloc_and_upload(hx);
    __nv_bfloat16* dproj = alloc_and_upload(hproj);
    __nv_bfloat16* dbase = alloc_and_upload(hbase);
    __nv_bfloat16* dy    = nullptr;
    CUDA_CHECK(cudaMalloc(&dy, B * H * sizeof(__nv_bfloat16)));
    dflash_conv_prepare(dx, dproj, dbase, B, dy, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_y = download(dy, B * H);

    std::vector<float> ref_y(B * H), g_y(B * H);
    constexpr int G  = dims::kDflashConvGroups;
    constexpr int GS = dims::kDflashConvGroupSize;
    for (int t = 0; t < B; ++t) {
        for (int h = 0; h < H; ++h) {
            int g    = h / GS;
            float w0 = bf2f(hbase[h]) + bf2f(hproj[t * 4 * G + g]);
            float w1 = bf2f(hbase[H + h]) + bf2f(hproj[t * 4 * G + G + g]);
            float x0 = bf2f(hx[t * H + h]);
            float x1 = (t > 0) ? bf2f(hx[(t - 1) * H + h]) : 0.0f;
            ref_y[t * H + h] = w0 * x0 + w1 * x1;
            g_y[t * H + h]   = bf2f(got_y[t * H + h]);
        }
    }
    float rel_conv = max_rel_err(ref_y, g_y);
    std::printf("[dflash_conv_prepare] rel=%.6f\n", rel_conv);
    check_cond(rel_conv < 0.015f, "dflash_conv_prepare accuracy");

    // 5a2. dflash_bf16_linear_small_b (N=256 FP32 and N=1664 BF16, B=15 and B=16) vs exact CPU oracle!
    {
        constexpr int N256 = 256;
        std::vector<__nv_bfloat16> hw(N256 * H);
        for (auto& v : hw) v = f2bf(dist(rng) * 0.25f);
        __nv_bfloat16* dw = alloc_and_upload(hw);
        float* df32 = nullptr;
        CUDA_CHECK(cudaMalloc(&df32, 15 * N256 * sizeof(float)));
        dflash_bf16_linear_small_b(dx, dw, 15, N256, nullptr, df32, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_f = download(df32, 15 * N256);
        std::vector<float> ref_f(15 * N256);
        for (int t = 0; t < 15; ++t) {
            for (int n = 0; n < N256; ++n) {
                double a = 0;
                for (int k = 0; k < H; ++k)
                    a += double(bf2f(hx[t * H + k])) * double(bf2f(hw[n * H + k]));
                ref_f[t * N256 + n] = float(a);
            }
        }
        float rel_lin = max_rel_err(ref_f, got_f);
        std::printf("[dflash_bf16_linear_small_b B=15 N=256] rel=%.6f\n", rel_lin);
        check_cond(rel_lin < 0.01f, "dflash_bf16_linear_small_b accuracy");
        cudaFree(dw);
        cudaFree(df32);
    }

    // 5b. dflash_topk16 exact tie-breaking & order over full vocab=202,048
    constexpr int Rows = 4;
    constexpr int V    = dims::kVocab;
    std::vector<float> hlogits(std::size_t(Rows) * V);
    for (auto& v : hlogits) v = dist(rng) * 10.0f;
    // Inject exact known top values + ties
    hlogits[0 * V + 42]     = 50.0f;
    hlogits[0 * V + 100000] = 50.0f; // tie -> 42 must win!
    hlogits[0 * V + 202047] = 49.5f;

    float* d_logits = alloc_and_upload(hlogits);
    unsigned long long* d_tws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tws, dflash_topk_workspace_bytes()));
    float* d_tvals = nullptr;
    std::int32_t* d_tids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tvals, Rows * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tids, Rows * 16 * sizeof(std::int32_t)));

    dflash_topk16(d_logits, Rows, V, d_tws, d_tvals, d_tids, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto tv = download(d_tvals, Rows * 16);
    auto ti = download(d_tids, Rows * 16);
    check_cond(ti[0] == 42 && ti[1] == 100000 && ti[2] == 202047,
               "dflash_topk16 exact order and tie-break");
    std::printf("[dflash_topk16] top3=(%d:%.2f, %d:%.2f, %d:%.2f)\n", ti[0], tv[0], ti[1], tv[1],
                ti[2], tv[2]);

    // 5c. argmax + sampling (top_k=64) over full vocab=202,048
    std::int32_t* d_arg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_arg, Rows * sizeof(std::int32_t)));
    argmax(d_logits, Rows, V, d_arg, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto harg = download(d_arg, Rows);
    check_cond(harg[0] == 42, "argmax exact match & tie-break");

    void* samp_ws = nullptr;
    std::size_t samp_ws_bytes = sampling_workspace_bytes(V, Rows);
    CUDA_CHECK(cudaMalloc(&samp_ws, samp_ws_bytes));
    SamplingConfig scfg{};
    scfg.temperature = 0.0f; // greedy
    scfg.top_k       = 64;
    scfg.top_p       = 0.95f;
    SamplingConfig* d_scfg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scfg, sizeof(SamplingConfig)));
    CUDA_CHECK(cudaMemcpy(d_scfg, &scfg, sizeof(SamplingConfig), cudaMemcpyHostToDevice));
    std::vector<std::int32_t> hpos = {0, 1, 2, 3};
    std::int32_t* d_pos = alloc_and_upload(hpos);
    sample(d_logits, Rows, V, d_scfg, d_pos, kSamplePurposeDecode, d_arg, samp_ws, samp_ws_bytes,
           nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto hsamp = download(d_arg, Rows);
    check_cond(hsamp[0] == 42, "sample greedy match");

    // Stochastic top_k=64 sampling must produce valid token IDs in [0, V)
    scfg.temperature = 1.0f;
    scfg.seed        = 12345ULL;
    CUDA_CHECK(cudaMemcpy(d_scfg, &scfg, sizeof(SamplingConfig), cudaMemcpyHostToDevice));
    sample(d_logits, Rows, V, d_scfg, d_pos, kSamplePurposeDecode, d_arg, samp_ws, samp_ws_bytes,
           nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    hsamp = download(d_arg, Rows);
    for (int r = 0; r < Rows; ++r) {
        check_cond(hsamp[r] >= 0 && hsamp[r] < V, "sample stochastic valid token id");
    }
    std::printf("[head argmax/sample top_k=64] greedy=%d sampled[0]=%d\n", harg[0], hsamp[0]);

    // 5d. dflash_swa_attention (bidirectional within block, is_causal = false) vs CPU oracle
    {
        constexpr int dfQ  = dims::kDflashQHeads;  // 32
        constexpr int dfKV = dims::kDflashKvHeads; // 8
        constexpr int dfD  = dims::kDflashHeadDim; // 128
        constexpr int frontier = 20;
        std::vector<__nv_bfloat16> hq(B * dfQ * dfD), hkb(B * dfKV * dfD), hvb(B * dfKV * dfD);
        std::vector<__nv_bfloat16> hkr(dims::kDflashRingCap * dfKV * dfD, f2bf(0.0f));
        std::vector<__nv_bfloat16> hvr(dims::kDflashRingCap * dfKV * dfD, f2bf(0.0f));
        for (auto& v : hq) v = f2bf(dist(rng) * 0.5f);
        for (auto& v : hkb) v = f2bf(dist(rng) * 0.5f);
        for (auto& v : hvb) v = f2bf(dist(rng) * 0.5f);
        for (int p = 0; p < frontier; ++p) {
            for (int i = 0; i < dfKV * dfD; ++i) {
                hkr[p * dfKV * dfD + i] = f2bf(dist(rng) * 0.5f);
                hvr[p * dfKV * dfD + i] = f2bf(dist(rng) * 0.5f);
            }
        }
        __nv_bfloat16* d_dfq  = alloc_and_upload(hq);
        __nv_bfloat16* d_dfkb = alloc_and_upload(hkb);
        __nv_bfloat16* d_dfvb = alloc_and_upload(hvb);
        __nv_bfloat16* d_dfkr = alloc_and_upload(hkr);
        __nv_bfloat16* d_dfvr = alloc_and_upload(hvr);
        __nv_bfloat16* d_dfo  = nullptr;
        float* d_dfws         = nullptr;
        std::int32_t* d_front = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dfo, B * dfQ * dfD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dfws, dflash_attn_workspace_bytes()));
        CUDA_CHECK(cudaMalloc(&d_front, sizeof(std::int32_t)));
        std::int32_t fhost = frontier;
        CUDA_CHECK(cudaMemcpy(d_front, &fhost, sizeof(std::int32_t), cudaMemcpyHostToDevice));

        dflash_swa_attention(d_dfq, d_dfkb, d_dfvb, d_dfkr, d_dfvr, d_front, B,
                             /*is_causal=*/false, d_dfo, d_dfws, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto got_dfo = download(d_dfo, B * dfQ * dfD);

        // Verify query token t=3 (must attend to all 20 context tokens + all 16 block tokens = 36!)
        const int t   = 3;
        const int qh  = 17;
        const int kvh = qh / (dfQ / dfKV);
        const double scale = 1.0 / std::sqrt(double(dfD));
        const int total = frontier + B;
        std::vector<double> sc(total);
        double mx = -1e30;
        for (int s = 0; s < total; ++s) {
            const auto& ksrc = (s < frontier) ? hkr : hkb;
            const int idx    = (s < frontier) ? s : (s - frontier);
            double dot = 0;
            for (int d = 0; d < dfD; ++d)
                dot += double(bf2f(hq[(t * dfQ + qh) * dfD + d])) *
                       double(bf2f(ksrc[(idx * dfKV + kvh) * dfD + d]));
            sc[s] = dot * scale;
            mx    = std::max(mx, sc[s]);
        }
        double denom = 0;
        for (int s = 0; s < total; ++s) { sc[s] = std::exp(sc[s] - mx); denom += sc[s]; }
        std::vector<float> ref(dfD), got(dfD);
        for (int d = 0; d < dfD; ++d) {
            double acc = 0;
            for (int s = 0; s < total; ++s) {
                const auto& vsrc = (s < frontier) ? hvr : hvb;
                const int idx    = (s < frontier) ? s : (s - frontier);
                acc += (sc[s] / denom) * double(bf2f(vsrc[(idx * dfKV + kvh) * dfD + d]));
            }
            ref[d] = float(acc);
            got[d] = bf2f(got_dfo[(t * dfQ + qh) * dfD + d]);
        }
        float rel_df = max_rel_err(ref, got);
        std::printf("[dflash_swa_attention bidirectional] rel=%.6f\n", rel_df);
        check_cond(rel_df < 0.015f, "dflash_swa_attention bidirectional accuracy");

        // Also verify SWA ring wraparound + per-token window edge masking at frontier = 2100 (> 2048)
        // across both t0 (<8) and t1 (>=8) MMA rows!
        {
            constexpr int frontier_wrap = 2100;
            for (int p = 0; p < dims::kDflashRingCap; ++p) {
                for (int i = 0; i < dfKV * dfD; ++i) {
                    hkr[std::size_t(p) * dfKV * dfD + i] = f2bf(dist(rng) * 0.4f);
                    hvr[std::size_t(p) * dfKV * dfD + i] = f2bf(dist(rng) * 0.4f);
                }
            }
            CUDA_CHECK(cudaMemcpy(d_dfkr, hkr.data(), hkr.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dfvr, hvr.data(), hvr.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
            std::int32_t fw = frontier_wrap;
            CUDA_CHECK(cudaMemcpy(d_front, &fw, sizeof(std::int32_t), cudaMemcpyHostToDevice));
            dflash_swa_attention(d_dfq, d_dfkb, d_dfvb, d_dfkr, d_dfvr, d_front, B,
                                 /*is_causal=*/false, d_dfo, d_dfws, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got_wrap = download(d_dfo, B * dfQ * dfD);
            float max_rel_wrap = 0.0f;
            for (int wt : {0, 3, 8, 15}) {
                const int wqh  = (wt * 3 + 7) % dfQ;
                const int wkvh = wqh / (dfQ / dfKV);
                const int pq   = frontier_wrap + wt;
                const int kbeg = std::max(0, pq - (dims::kDflashSlidingWindow - 1));
                const int kend = frontier_wrap + B;
                std::vector<double> wsc(kend - kbeg);
                double wmx = -1e30;
                for (int kp = kbeg; kp < kend; ++kp) {
                    const auto& ksrc = (kp < frontier_wrap) ? hkr : hkb;
                    const int idx    = (kp < frontier_wrap) ? (kp & (dims::kDflashRingCap - 1))
                                                            : (kp - frontier_wrap);
                    double dot = 0;
                    for (int d = 0; d < dfD; ++d)
                        dot += double(bf2f(hq[(wt * dfQ + wqh) * dfD + d])) *
                               double(bf2f(ksrc[(idx * dfKV + wkvh) * dfD + d]));
                    wsc[kp - kbeg] = dot * scale;
                    wmx            = std::max(wmx, wsc[kp - kbeg]);
                }
                double wden = 0;
                for (double& x : wsc) { x = std::exp(x - wmx); wden += x; }
                std::vector<float> wref(dfD), wgot(dfD);
                for (int d = 0; d < dfD; ++d) {
                    double acc = 0;
                    for (int kp = kbeg; kp < kend; ++kp) {
                        const auto& vsrc = (kp < frontier_wrap) ? hvr : hvb;
                        const int idx    = (kp < frontier_wrap) ? (kp & (dims::kDflashRingCap - 1))
                                                                : (kp - frontier_wrap);
                        acc += (wsc[kp - kbeg] / wden) *
                               double(bf2f(vsrc[(idx * dfKV + wkvh) * dfD + d]));
                    }
                    wref[d] = float(acc);
                    wgot[d] = bf2f(got_wrap[(wt * dfQ + wqh) * dfD + d]);
                }
                max_rel_wrap = std::max(max_rel_wrap, max_rel_err(wref, wgot));
            }
            std::printf("[dflash_swa_attention wraparound frontier=2100] max_rel=%.6f\n",
                        max_rel_wrap);
            check_cond(max_rel_wrap < 0.015f, "dflash_swa_attention wraparound accuracy");
        }

        cudaFree(d_dfq);
        cudaFree(d_dfkb);
        cudaFree(d_dfvb);
        cudaFree(d_dfkr);
        cudaFree(d_dfvr);
        cudaFree(d_dfo);
        cudaFree(d_dfws);
        cudaFree(d_front);
    }

    cudaFree(dx);
    cudaFree(dproj);
    cudaFree(dbase);
    cudaFree(dy);
    cudaFree(d_logits);
    cudaFree(d_tws);
    cudaFree(d_tvals);
    cudaFree(d_tids);
    cudaFree(d_arg);
    cudaFree(samp_ws);
    cudaFree(d_scfg);
    cudaFree(d_pos);
}

} // namespace

int main() {
    mengine::DeviceContext dev(0);
    std::printf("Testing mengine kernels on %s (sm_%d, nvfp4_mma=%d)\n", dev.props.name,
                dev.compute_capability(), int(mengine::current_device_supports_nvfp4_mma()));
    std::mt19937 rng(42);
    test_nvfp4_embed(rng);
    test_nvfp4_gemms(rng);
    test_norm(rng);
    test_attention(rng);
    test_dflash_and_head(rng);
    if (g_failures == 0) {
        std::printf("ALL KERNEL TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "%d kernel tests FAILED!\n", g_failures);
    return 1;
}
