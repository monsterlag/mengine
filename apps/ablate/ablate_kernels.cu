#include "ablate_kernels.h"

#include "core/device.h"
#include "kernels/common/warp.cuh"

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace mengine::ablate {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;
constexpr int kMaxK    = 64;

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_max_256(float v, float (&smem)[kWarps]) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v              = warp_max_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (lane < kWarps) ? smem[lane] : -FLT_MAX;
    if (warp == 0) {
        out = warp_max_f32(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_sum_256(float v, float (&smem)[kWarps]) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v              = kernels::warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (lane < kWarps) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = kernels::warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

// 1 CTA per row: computes exact log-sum-exp, then extracts exact top-K via K sequential
// argmax passes (fast for rows <= 16, K <= 64: ~0.15ms for 16 rows on RTX 5090).
__global__ __launch_bounds__(kThreads) void log_softmax_topk_kernel(
    const float* __restrict__ logits, std::int32_t vocab, std::int32_t k,
    float* __restrict__ out_lp, std::int32_t* __restrict__ out_ids) {
    __shared__ float s_buf[kWarps];
    __shared__ float s_best_v[kWarps];
    __shared__ std::int32_t s_best_i[kWarps];
    __shared__ std::int32_t s_picked[kMaxK];

    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* x = logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab);

    // 1. Row max
    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab; i += kThreads) {
        local_max = fmaxf(local_max, x[i]);
    }
    const float row_max = block_max_256(local_max, s_buf);

    // 2. Row sum-exp
    float local_sum = 0.0f;
    for (int i = tid; i < vocab; i += kThreads) {
        local_sum += expf(x[i] - row_max);
    }
    const float lse = row_max + logf(fmaxf(block_sum_256(local_sum, s_buf), 1e-30f));

    // 3. Top-K extraction (K <= 64)
    for (int j = 0; j < k; ++j) {
        float best_v        = -FLT_MAX;
        std::int32_t best_i = 0;
        for (int i = tid; i < vocab; i += kThreads) {
            bool used = false;
            for (int p = 0; p < j; ++p) {
                if (s_picked[p] == i) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const float v = x[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        // Warp reduce argmax
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov        = __shfl_down_sync(0xffffffffu, best_v, offset);
            const std::int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_v[warp] = best_v;
            s_best_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv        = s_best_v[0];
            std::int32_t gi = s_best_i[0];
            for (int w = 1; w < kWarps; ++w) {
                if (s_best_v[w] > gv || (s_best_v[w] == gv && s_best_i[w] < gi)) {
                    gv = s_best_v[w];
                    gi = s_best_i[w];
                }
            }
            s_picked[j] = gi;
            out_lp[static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + j]  = gv - lse;
            out_ids[static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + j] = gi;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kThreads) void kld_against_kernel(
    const float* __restrict__ logits, const float* __restrict__ ref_lp,
    const std::int32_t* __restrict__ ref_ids, std::int32_t vocab, std::int32_t k,
    float* __restrict__ out_kld) {
    __shared__ float s_buf[kWarps];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x = logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab);

    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab; i += kThreads) {
        local_max = fmaxf(local_max, x[i]);
    }
    const float row_max = block_max_256(local_max, s_buf);

    float local_sum = 0.0f;
    for (int i = tid; i < vocab; i += kThreads) {
        local_sum += expf(x[i] - row_max);
    }
    const float lse = row_max + logf(fmaxf(block_sum_256(local_sum, s_buf), 1e-30f));

    if (tid == 0) {
        const float* rlp        = ref_lp + static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
        const std::int32_t* rid = ref_ids + static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
        double kld        = 0.0;
        double ref_p_sum  = 0.0;
        double cur_p_sum  = 0.0;
        for (int j = 0; j < k; ++j) {
            const double p_ref   = exp(double(rlp[j]));
            const double lp_cur  = double(x[rid[j]]) - double(lse);
            const double p_cur   = exp(lp_cur);
            kld += p_ref * (double(rlp[j]) - lp_cur);
            ref_p_sum += p_ref;
            cur_p_sum += p_cur;
        }
        const double tail_ref = fmax(0.0, 1.0 - ref_p_sum);
        const double tail_cur = fmax(1e-12, 1.0 - cur_p_sum);
        if (tail_ref > 1e-9) {
            kld += tail_ref * log(tail_ref / tail_cur);
        }
        out_kld[row] = static_cast<float>(fmax(0.0, kld));
    }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                   std::size_t count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = idx; i < count; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void accum_stats_f32_kernel(const float* __restrict__ x, std::int32_t rows,
                                       std::int32_t cols, float* __restrict__ sum_out,
                                       float* __restrict__ sq_out) {
    const std::int32_t c =
        static_cast<std::int32_t>(blockIdx.x) * blockDim.x + static_cast<std::int32_t>(threadIdx.x);
    if (c >= cols) return;
    double s  = 0.0;
    double s2 = 0.0;
    for (std::int32_t r = 0; r < rows; ++r) {
        const double v = double(x[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + c]);
        s += v;
        if (sq_out != nullptr) s2 += v * v;
    }
    if (sum_out != nullptr) sum_out[c] += static_cast<float>(s);
    if (sq_out != nullptr) sq_out[c] += static_cast<float>(s2);
}

__global__ void scale_f32_kernel(float* __restrict__ data, float scale, std::size_t count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = idx; i < count; i += stride) {
        data[i] *= scale;
    }
}

inline unsigned grid_for_elems(std::size_t n) {
    const std::size_t b = (n + 255) / 256;
    return static_cast<unsigned>(b > 4096 ? 4096 : (b == 0 ? 1 : b));
}

} // namespace

void ablate_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab,
                             std::int32_t k, float* out_logprobs, std::int32_t* out_ids,
                             cudaStream_t stream) {
    if (rows <= 0) return;
    if (k <= 0 || k > kMaxK) {
        throw std::invalid_argument("ablate_log_softmax_topk: k must be in [1, 64]");
    }
    log_softmax_topk_kernel<<<dim3(unsigned(rows)), dim3(kThreads), 0, stream>>>(
        logits, vocab, k, out_logprobs, out_ids);
    CUDA_CHECK(cudaGetLastError());
}

void ablate_kld_against(const float* logits, const float* ref_logprobs,
                        const std::int32_t* ref_ids, std::int32_t rows, std::int32_t vocab,
                        std::int32_t k, float* out_kld, cudaStream_t stream) {
    if (rows <= 0) return;
    if (k <= 0 || k > kMaxK) {
        throw std::invalid_argument("ablate_kld_against: k must be in [1, 64]");
    }
    kld_against_kernel<<<dim3(unsigned(rows)), dim3(kThreads), 0, stream>>>(
        logits, ref_logprobs, ref_ids, vocab, k, out_kld);
    CUDA_CHECK(cudaGetLastError());
}

void ablate_bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t count,
                        cudaStream_t stream) {
    if (count == 0) return;
    bf16_to_f32_kernel<<<grid_for_elems(count), 256, 0, stream>>>(src, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void ablate_accum_stats_f32(const float* x, std::int32_t rows, std::int32_t cols, float* sum_out,
                            float* sq_out, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const unsigned grid = static_cast<unsigned>((cols + 255) / 256);
    accum_stats_f32_kernel<<<grid, 256, 0, stream>>>(x, rows, cols, sum_out, sq_out);
    CUDA_CHECK(cudaGetLastError());
}

void ablate_scale_f32(float* data, float scale, std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    scale_f32_kernel<<<grid_for_elems(count), 256, 0, stream>>>(data, scale, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mengine::ablate
