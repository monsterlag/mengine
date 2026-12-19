#include "model/step_kernels.h"

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"

#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mengine::model {
namespace {

using kernels::pdl_coherent;
using kernels::pdl_launch;
using kernels::pdl_trigger;
using kernels::pdl_wait;

__global__ __launch_bounds__(128) void step_copy_kernel(uint4* __restrict__ dst,
                                                        const uint4* __restrict__ src,
                                                        std::int32_t nvecs) {
    pdl_wait();
    const uint4* s = pdl_coherent(src);
    for (int i = static_cast<int>(threadIdx.x); i < nvecs; i += 128) {
        dst[i] = s[i];
    }
    pdl_trigger();
}

__global__ __launch_bounds__(32) void step_finish_single_kernel(const StepInDev* __restrict__ in,
                                                                StepOutDev* __restrict__ out) {
    pdl_wait();
    if (threadIdx.x == 0) {
        const StepInDev* ic = pdl_coherent(in);
        const std::int32_t tok = pdl_coherent(out)->target[0];
        out->licensed[0]       = tok;
        out->licensed_count    = 1;
        out->accepted          = 0;
        out->anchor            = tok;
        out->length            = ic->length + 1;
    }
    pdl_trigger();
}

__global__ __launch_bounds__(32) void step_draft_confidence_kernel(
    const kernels::DraftDistribution* __restrict__ dists, StepOutDev* __restrict__ out,
    std::int32_t slots) {
    pdl_wait();
    const int j = static_cast<int>(threadIdx.x);
    if (j < slots) {
        const kernels::DraftDistribution* dc = pdl_coherent(dists);
        const std::int32_t draft_id          = pdl_coherent(out)->dflash_drafts[j];
        const int n                          = dc[j].n;
        if (n == -1) {
            // Greedy live softmax top-1 confidence (draft_conf_expected = -1.0f signals EMA baseline).
            out->draft_conf[j]          = dc[j].probs[0];
            out->draft_conf_expected[j] = -1.0f;
        } else if (n <= 0) {
            out->draft_conf[j]          = 1.0f;
            out->draft_conf_expected[j] = 1.0f;
        } else {
            float p_draft = 0.0f;
            float sum_sq  = 0.0f;
            for (int i = 0; i < n && i < kernels::kDraftSupport; ++i) {
                const float p = dc[j].probs[i];
                sum_sq += p * p;
                if (dc[j].ids[i] == draft_id) p_draft = p;
            }
            out->draft_conf[j]          = p_draft;
            out->draft_conf_expected[j] = sum_sq;
        }
    }
    pdl_trigger();
}

// Single-pass atomic-max greedy argmax per column across `kArgmaxBlocks` CTAs.
constexpr int kArgmaxBlocks = 64;

__global__ __launch_bounds__(256) void greedy_argmax_finish_kernel(
    const float* __restrict__ logits, std::int32_t T, std::int32_t vocab,
    const StepInDev* __restrict__ in, StepOutDev* __restrict__ out, StepScratch* __restrict__ sc) {
    __shared__ unsigned long long warp_best[8];
    const int tile = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const float* row = pdl_coherent(logits) + static_cast<std::size_t>(col) * vocab;

    const int vecs     = vocab >> 2; // 202048 / 4 = 50512 (exact)
    const int stride   = kArgmaxBlocks * 256;
    float best_v       = -CUDART_INF_F;
    std::int32_t best_i = 0;

    for (int v = tile * 256 + tid; v < vecs; v += stride) {
        const float4 f = reinterpret_cast<const float4*>(row)[v];
        const int base = v << 2;
        if (f.x > best_v) { best_v = f.x; best_i = base; }
        if (f.y > best_v) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v) { best_v = f.w; best_i = base + 3; }
    }

    unsigned long long key = kernels::score_id_order_key(best_v, best_i);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, key, off);
        if (o > key) key = o;
    }
    if (lane == 0) warp_best[warp] = key;
    __syncthreads();

    if (tid == 0) {
        unsigned long long blk_key = warp_best[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (warp_best[w] > blk_key) blk_key = warp_best[w];
        }
        atomicMax(&sc->argmax_key[col], blk_key);
        __threadfence();
        const int done = atomicAdd(&sc->argmax_done[col], 1) + 1;
        if (done == kArgmaxBlocks) {
            const std::int32_t tok = kernels::id_from_order_key(sc->argmax_key[col]);
            out->target[col]       = tok;
            sc->argmax_key[col]    = 0;
            sc->argmax_done[col]   = 0;
            __threadfence();

            if (T == 1) {
                const StepInDev* ic = pdl_coherent(in);
                out->licensed[0]    = tok;
                out->licensed_count = 1;
                out->accepted       = 0;
                out->anchor         = tok;
                out->length         = ic->length + 1;
            } else {
                const int cols_done = atomicAdd(&sc->accept_done, 1) + 1;
                if (cols_done == T) {
                    sc->accept_done     = 0;
                    const StepInDev* ic = pdl_coherent(in);
                    if (ic->draft_kind == 2) {
                        // Exact lossless verify-tree walk (0 = root anchor, parents strictly < child).
                        int cur          = 0;
                        int acc          = 0;
                        sc->tree_path[0] = 0;
                        for (int step = 0; step < T; ++step) {
                            const std::int32_t pred = out->target[cur];
                            int matched_child       = -1;
                            for (int c = cur + 1; c < T; ++c) {
                                if (ic->tree_parent[c] == cur && ic->tokens[c] == pred) {
                                    matched_child = c;
                                    break;
                                }
                            }
                            out->licensed[acc] = pred;
                            if (matched_child >= 0) {
                                ++acc;
                                sc->tree_path[acc] = matched_child;
                                cur                = matched_child;
                            } else {
                                break;
                            }
                        }
                        out->accepted       = acc;
                        out->licensed_count = acc + 1;
                        out->anchor         = out->licensed[acc];
                        out->length         = ic->length + acc + 1;
                    } else {
                        const int k = T - 1;
                        int acc     = 0;
                        for (int j = 0; j < k; ++j) {
                            const std::int32_t ttok = out->target[j];
                            if (ttok == ic->drafts[j]) {
                                out->licensed[j] = ttok;
                                ++acc;
                            } else {
                                out->licensed[j] = ttok;
                                break;
                            }
                        }
                        if (acc == k) {
                            out->licensed[k] = out->target[k];
                        }
                        out->accepted       = acc;
                        out->licensed_count = acc + 1;
                        out->anchor         = out->licensed[acc];
                        out->length         = ic->length + acc + 1;
                    }
                }
            }
        }
    }
    pdl_trigger();
}

// ------------------------------------------------------------------ Exact Log-Softmax TopK / Gather
__global__ __launch_bounds__(256) void log_softmax_topk_kernel(
    const float* __restrict__ logits, std::int32_t vocab, std::int32_t K,
    float* __restrict__ out_vals, std::int32_t* __restrict__ out_ids) {
    __shared__ float s_buf[8];
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* x = logits + static_cast<std::size_t>(row) * vocab;

    // Pass 1: row max
    float mx = -CUDART_INF_F;
    for (int i = tid; i < vocab; i += 256) mx = fmaxf(mx, x[i]);
    mx = kernels::warp_max(mx);
    if (lane == 0) s_buf[warp] = mx;
    __syncthreads();
    float row_max = (lane < 8) ? s_buf[lane] : -CUDART_INF_F;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
    row_max = __shfl_sync(0xffffffffu, row_max, 0);

    // Pass 2: sum exp(x - row_max)
    float sum = 0.0f;
    for (int i = tid; i < vocab; i += 256) sum += expf(x[i] - row_max);
    sum = kernels::warp_sum(sum);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    float tot = (lane < 8) ? s_buf[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float lse = row_max + logf(__shfl_sync(0xffffffffu, tot, 0));

    // Pass 3: iterative exact top-K extraction (K <= 128 in abliteration calibration)
    __shared__ unsigned long long s_key[8];
    __shared__ std::int32_t chosen_ids[128];
    const int klim = K < 128 ? K : 128;

    for (int k = 0; k < klim; ++k) {
        float bv       = -CUDART_INF_F;
        std::int32_t bi = 0;
        for (int i = tid; i < vocab; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (chosen_ids[p] == i) {
                    skip = true;
                    break;
                }
            }
            if (!skip && x[i] > bv) {
                bv = x[i];
                bi = i;
            }
        }
        unsigned long long key = kernels::score_id_order_key(bv, bi);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            unsigned long long o = __shfl_xor_sync(0xffffffffu, key, off);
            if (o > key) key = o;
        }
        if (lane == 0) s_key[warp] = key;
        __syncthreads();
        if (tid == 0) {
            unsigned long long best = s_key[0];
            for (int w = 1; w < 8; ++w)
                if (s_key[w] > best) best = s_key[w];
            const std::int32_t win_id = kernels::id_from_order_key(best);
            chosen_ids[k]             = win_id;
            out_ids[static_cast<std::size_t>(row) * K + k]  = win_id;
            out_vals[static_cast<std::size_t>(row) * K + k] = x[win_id] - lse;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void log_softmax_gather_kernel(
    const float* __restrict__ logits, std::int32_t vocab, const std::int32_t* __restrict__ ref_ids,
    std::int32_t K, float* __restrict__ out_logprobs, std::int32_t* __restrict__ out_argmax) {
    __shared__ float s_buf[8];
    __shared__ unsigned long long s_key[8];
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* x = logits + static_cast<std::size_t>(row) * vocab;

    float mx       = -CUDART_INF_F;
    std::int32_t mi = 0;
    for (int i = tid; i < vocab; i += 256) {
        const float v = x[i];
        if (v > mx) {
            mx = v;
            mi = i;
        }
    }
    unsigned long long key = kernels::score_id_order_key(mx, mi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_xor_sync(0xffffffffu, key, off);
        if (o > key) key = o;
    }
    if (lane == 0) s_key[warp] = key;
    __syncthreads();
    if (tid == 0) {
        unsigned long long best = s_key[0];
        for (int w = 1; w < 8; ++w)
            if (s_key[w] > best) best = s_key[w];
        out_argmax[row] = kernels::id_from_order_key(best);
        s_buf[0]        = x[out_argmax[row]];
    }
    __syncthreads();
    const float row_max = s_buf[0];

    float sum = 0.0f;
    for (int i = tid; i < vocab; i += 256) sum += expf(x[i] - row_max);
    sum = kernels::warp_sum(sum);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    float tot = (lane < 8) ? s_buf[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    const float lse = row_max + logf(__shfl_sync(0xffffffffu, tot, 0));

    const std::int32_t* rrow = ref_ids + static_cast<std::size_t>(row) * K;
    float* orow              = out_logprobs + static_cast<std::size_t>(row) * K;
    for (int k = tid; k < K; k += 256) {
        orow[k] = x[rrow[k]] - lse;
    }
}

} // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t stream) {
    if ((bytes % 16) != 0) {
        throw std::invalid_argument("step_copy: bytes must be a multiple of 16");
    }
    const std::int32_t nvecs = static_cast<std::int32_t>(bytes / 16);
    CUDA_CHECK(pdl_launch(step_copy_kernel, dim3(1), dim3(128), 0, stream,
                          static_cast<uint4*>(dst), static_cast<const uint4*>(src), nvecs));
}

void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(step_finish_single_kernel, dim3(1), dim3(32), 0, stream, in, out));
}

void step_draft_confidence(const kernels::DraftDistribution* dists, StepOutDev* out,
                           std::int32_t slots, cudaStream_t stream) {
    CUDA_CHECK(
        pdl_launch(step_draft_confidence_kernel, dim3(1), dim3(32), 0, stream, dists, out, slots));
}

void step_greedy_decode_1(const float* logits, std::int32_t vocab, const StepInDev* in,
                          StepOutDev* out, StepScratch* scratch, cudaStream_t stream) {
    const dim3 grid{unsigned(kArgmaxBlocks), 1u};
    CUDA_CHECK(pdl_launch(greedy_argmax_finish_kernel, grid, dim3(256), 0, stream, logits,
                          std::int32_t(1), vocab, in, out, scratch));
}

void step_greedy_verify_accept(const float* logits, std::int32_t T, std::int32_t vocab,
                               const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                               cudaStream_t stream) {
    const dim3 grid{unsigned(kArgmaxBlocks), unsigned(T)};
    CUDA_CHECK(pdl_launch(greedy_argmax_finish_kernel, grid, dim3(256), 0, stream, logits, T, vocab,
                          in, out, scratch));
}

void step_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab,
                           std::int32_t K, float* out_vals, std::int32_t* out_ids,
                           cudaStream_t stream) {
    if (rows <= 0) return;
    log_softmax_topk_kernel<<<dim3(unsigned(rows)), 256, 0, stream>>>(logits, vocab, K, out_vals,
                                                                      out_ids);
    CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_gather(const float* logits, std::int32_t rows, std::int32_t vocab,
                             const std::int32_t* ref_ids, std::int32_t K, float* out_logprobs,
                             std::int32_t* out_argmax, cudaStream_t stream) {
    if (rows <= 0) return;
    log_softmax_gather_kernel<<<dim3(unsigned(rows)), 256, 0, stream>>>(
        logits, vocab, ref_ids, K, out_logprobs, out_argmax);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mengine::model
