#pragma once

// Exact top-64 warp-register candidate tracking, counter-based RNG, support normalization,
// and exact speculative residual sampling for Muse Glimmer 1.5 (top_k <= 64).

#include "kernels/common/memory.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"

#include <climits>
#include <cstdint>
#include <math_constants.h>

namespace mengine::kernels {

// 64 descending sorted keys distributed across 32 warp lanes:
//   lane l holds rank l in `hi` (0..31) and rank 32 + l in `lo` (32..63).
struct Top64 {
    unsigned long long hi = 0ull;
    unsigned long long lo = 0ull;
};

__device__ __forceinline__ unsigned long long top64_threshold(const Top64& t, int cap) {
    if (cap <= 32) { return __shfl_sync(0xffffffffu, t.hi, cap - 1); }
    return __shfl_sync(0xffffffffu, t.lo, cap - 33);
}

__device__ __forceinline__ Top64 top64_insert1(Top64 t, unsigned long long k_new, int lane) {
    const unsigned gt_hi = __ballot_sync(0xffffffffu, t.hi > k_new);
    if (gt_hi == 0xffffffffu) {
        const unsigned gt_lo = __ballot_sync(0xffffffffu, t.lo > k_new);
        const int pos        = __popc(gt_lo);
        const unsigned long long sh = __shfl_up_sync(0xffffffffu, t.lo, 1);
        t.lo = (lane < pos) ? t.lo : ((lane == pos) ? k_new : sh);
        return t;
    }
    const int pos                 = __popc(gt_hi);
    const unsigned long long spill = __shfl_sync(0xffffffffu, t.hi, 31);
    const unsigned long long sh_hi = __shfl_up_sync(0xffffffffu, t.hi, 1);
    const unsigned long long sh_lo = __shfl_up_sync(0xffffffffu, t.lo, 1);
    t.hi = (lane < pos) ? t.hi : ((lane == pos) ? k_new : sh_hi);
    t.lo = (lane == 0) ? spill : sh_lo;
    return t;
}

__device__ __forceinline__ Top64 top64_merge_from32(Top64 t, unsigned long long in_key, int cap,
                                                    int lane) {
    unsigned long long thresh = top64_threshold(t, cap);
    unsigned int mask         = __ballot_sync(0xffffffffu, in_key > thresh);
    while (mask != 0u) {
        const int src                  = __ffs(mask) - 1;
        mask                          &= mask - 1u;
        const unsigned long long k_new = __shfl_sync(0xffffffffu, in_key, src);
        if (k_new > thresh) {
            t      = top64_insert1(t, k_new, lane);
            thresh = top64_threshold(t, cap);
        }
    }
    return t;
}

__device__ __forceinline__ Top64 top64_merge_top64(Top64 t, Top64 cand, int cap, int lane) {
    t = top64_merge_from32(t, cand.hi, cap, lane);
    if (cap > 32) {
        const unsigned long long thresh = top64_threshold(t, cap);
        const unsigned long long c0     = __shfl_sync(0xffffffffu, cand.lo, 0);
        if (c0 > thresh) { t = top64_merge_from32(t, cand.lo, cap, lane); }
    }
    return t;
}

template <int NumWarps>
__device__ __forceinline__ Top64 sampling_block_merge_top64(
    Top64 t, int cap, int warp, int lane,
    unsigned long long (&smem)[NumWarps][kSamplerCandidateCap]) {
    static_assert((NumWarps & (NumWarps - 1)) == 0);
    smem[warp][lane]      = t.hi;
    smem[warp][lane + 32] = t.lo;
    __syncthreads();
#pragma unroll
    for (int stride = NumWarps >> 1; stride > 0; stride >>= 1) {
        if (warp < stride) {
            Top64 cand{smem[warp + stride][lane], smem[warp + stride][lane + 32]};
            t = top64_merge_top64(t, cand, cap, lane);
            if (stride > 1) {
                smem[warp][lane]      = t.hi;
                smem[warp][lane + 32] = t.lo;
            }
        }
        if (stride > 1) __syncthreads();
    }
    return t;
}

template <int BlockThreads, typename AdjustFn>
__device__ __forceinline__ Top64 sampling_scan_tile_top64(
    const float* __restrict__ row, int t_begin, int t_end, int cap, int warp, int lane,
    bool allow_prefilter, AdjustFn&& adjust) {
    Top64 top{};
    if (allow_prefilter) {
        float thresh_f = -CUDART_INF_F;
        for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += BlockThreads) {
            const int v   = chunk + lane;
            const bool in = v < t_end;
            const float x = in ? row[v] : -CUDART_INF_F;
            if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
                unsigned long long key = 0ull;
                if (in && x >= thresh_f) {
                    const float adj = adjust(x, v);
                    if (adj >= thresh_f) key = score_id_order_key(adj, v);
                }
                top = top64_merge_from32(top, key, cap, lane);
                const unsigned long long tu = top64_threshold(top, cap);
                thresh_f = (tu == 0ull) ? -CUDART_INF_F : score_from_order_key(tu);
            }
        }
        return top;
    }

    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += BlockThreads) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = row[v];
            key             = score_id_order_key(adjust(raw, v), v);
        }
        top = top64_merge_from32(top, key, cap, lane);
    }
    return top;
}

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

__host__ __device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                           int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

template <int N>
__device__ inline int draft_shaped_sample(const float* scores, float temperature, float scale,
                                          float cut, float u, float* probs) {
    float max_s = scores[0];
    for (int c = 1; c < N; ++c) max_s = fmaxf(max_s, scores[c]);
    const float inv_t = 1.0f / (temperature * scale);
    float z           = 0.0f;
    for (int c = 0; c < N; ++c) {
        probs[c] = expf((scores[c] - max_s) * inv_t);
        z += probs[c];
    }
    for (int c = 0; c < N; ++c) probs[c] /= z;
    if (cut < 1.0f) {
        bool keep[N] = {};
        float mass   = 0.0f;
        for (int k = 0; k < N && mass < cut; ++k) {
            int best = -1;
            for (int c = 0; c < N; ++c) {
                if (!keep[c] && (best < 0 || probs[c] > probs[best])) best = c;
            }
            keep[best] = true;
            mass += probs[best];
        }
        for (int c = 0; c < N; ++c) probs[c] = keep[c] ? probs[c] / mass : 0.0f;
    }
    int picked = -1;
    float cdf  = 0.0f;
    for (int c = 0; c < N; ++c) {
        if (!(probs[c] > 0.0f)) continue;
        picked = c;
        cdf += probs[c];
        if (u < cdf) break;
    }
    return picked < 0 ? 0 : picked;
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len             = 0) {
    float x = raw;
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) { return x; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    if (cnt > 0) { x -= c.presence_penalty; }
    if (c.frequency_penalty != 0.0f) { x -= c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        const float inv_temp = 1.0f / cfg.temperature;
        const float m        = cand_val[0] * inv_temp;
        float sum            = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float e = __expf(cand_val[j] * inv_temp - m);
            prob[j]       = e;
            sum += e;
        }
        const float e0           = prob[0];
        const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
        const bool top_p_active  = (cfg.top_p < 1.0f);
        const float top_p_target = cfg.top_p * sum;
        float cum                = 0.0f;
        int support              = 0;
        for (int j = 0; j < n; ++j) {
            if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
            cum += prob[j];
            support = j + 1;
            if (top_p_active && cum >= top_p_target) { break; }
        }
        if (support < 1) { support = 1; }
        float ssum = 0.0f;
        for (int j = 0; j < support; ++j) { ssum += prob[j]; }
        const float inv = 1.0f / ssum;
        for (int j = 0; j < support; ++j) { prob[j] *= inv; }
        *n_support = support;
    }
    __syncthreads();
}

__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) { return cand_idx[0]; }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

__device__ __forceinline__ int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                                      const std::int32_t* q_idx, const float* q_prob,
                                                      int q_n, float u) {
    float residual[kSamplerCandidateCap];
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        float q = 0.0f;
        for (int t = 0; t < q_n; ++t) {
            if (q_idx[t] == cand_idx[j]) {
                q = q_prob[t];
                break;
            }
        }
        residual[j] = prob[j] > q ? prob[j] - q : 0.0f;
        mass += residual[j];
    }
    if (mass <= 0.0f) { return cand_idx[0]; }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (!(residual[j] > 0.0f)) { continue; }
        acc += residual[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

} // namespace mengine::kernels
