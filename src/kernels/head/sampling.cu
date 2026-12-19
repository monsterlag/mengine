#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace mengine::kernels {
namespace {

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const float* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tile           = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base  = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len       = ((token_domain + num_tiles - 1) / num_tiles + 3) & ~3;
    const int t_begin        = tile * tile_len;
    const int t_end          = min(token_domain, t_begin + tile_len);

    pdl_wait();
    const float* row = pdl_coherent(logits) + base;

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw = row[v];
            const float x   = penalties ? sampling_adjusted_logit(raw, v, cfg) : raw;
            const unsigned long long key = sampling_sort_key(x, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        pdl_trigger();
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    auto adjust_fn = [&](float raw, int v) -> float {
        return penalties ? sampling_adjusted_logit(raw, v, cfg) : raw;
    };
    const bool allow_prefilter =
        !penalties || (cfg.presence_penalty >= 0.0f && cfg.frequency_penalty >= 0.0f);
    const Top64 local_top = sampling_scan_tile_top64<kSamplerBlock>(
        row, t_begin, t_end, cap, warp, lane, allow_prefilter, adjust_fn);
    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    const Top64 merged = sampling_block_merge_top64<kSamplerBlock / 32>(local_top, cap, warp, lane, smem);
    pdl_trigger();
    if (warp == 0) {
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged.hi;
        }
        if (lane + 32 < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane + 32)] = merged.lo;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t num_tiles,
    SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    pdl_wait();
    const unsigned long long* partial_keys = pdl_coherent(workspace.partial_keys);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        pdl_trigger();
        if (tid == 0) {
            const int picked = sampling_key_index(best);
            out[col]         = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    Top64 top{};
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        Top64 cand{};
        if (lane < cap) cand.hi = partial_keys[sampling_partial_offset(workspace, col, t, lane)];
        if (lane + 32 < cap)
            cand.lo = partial_keys[sampling_partial_offset(workspace, col, t, lane + 32)];
        top = top64_merge_top64(top, cand, cap, lane);
    }
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    const Top64 merged =
        sampling_block_merge_top64<kSamplerGroupBlock / 32>(top, cap, warp, lane, smem);
    if (warp == 0) {
        if (lane < cap) {
            cand_val[lane] = sampling_key_float(merged.hi);
            cand_idx[lane] = sampling_key_index(merged.hi);
        }
        if (lane + 32 < cap) {
            cand_val[lane + 32] = sampling_key_float(merged.lo);
            cand_idx[lane + 32] = sampling_key_index(merged.lo);
        }
    }
    __syncthreads();
    pdl_trigger();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col], purpose, 0u);
        float acc         = 0.0f;
        int picked        = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                picked = cand_idx[j];
                break;
            }
        }
        out[col] = picked;
        if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
    }
}

void check_sampling_route(std::int32_t token_domain, std::int32_t cols, const char* what) {
    if (token_domain <= 0 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, cols)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (0, 202048] and columns in [1, 16]");
    }
}

} // namespace

std::size_t sampling_workspace_bytes(std::int32_t token_domain, std::int32_t max_columns) {
    check_sampling_route(token_domain, max_columns, "sampling_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_columns).bytes;
}

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (T == 0) { return; }
    check_sampling_route(token_domain, T, "sample");
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, T);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("sample: workspace too small");
    }
    const std::int32_t num_tiles    = sampler_num_tiles(token_domain, T);
    const SamplingWorkspace scratch = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(T));
    CUDA_CHECK(pdl_launch(sampling_partial_topk_kernel, partial_grid, dim3(kSamplerBlock), 0,
                          stream, logits, config, token_domain, dims::kVocab, num_tiles, scratch));
    const dim3 final_grid(1u, static_cast<unsigned int>(T));
    CUDA_CHECK(pdl_launch(sampling_finalize_sample_kernel, final_grid, dim3(kSamplerGroupBlock), 0,
                          stream, out, config, positions, purpose, token_domain, num_tiles,
                          scratch));
}

} // namespace mengine::kernels
