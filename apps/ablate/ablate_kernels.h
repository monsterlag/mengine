#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mengine::ablate {

// Exact log-softmax + top-K over `rows` rows of `logits[rows, vocab]`.
// K must be in [1, 64].
void ablate_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab,
                             std::int32_t k, float* out_logprobs, std::int32_t* out_ids,
                             cudaStream_t stream);

// Exact forward KL divergence per row against reference top-K logprobs `ref_logprobs[rows, k]`
// and token IDs `ref_ids[rows, k]`:
//   kld[r] = sum_{j=0..k-1} exp(ref_lp[j]) * (ref_lp[j] - cur_lp(ref_id[j]))
//            + tail_p * log(max(tail_p, 1e-12) / max(cur_tail_p, 1e-12))
void ablate_kld_against(const float* logits, const float* ref_logprobs,
                        const std::int32_t* ref_ids, std::int32_t rows, std::int32_t vocab,
                        std::int32_t k, float* out_kld, cudaStream_t stream);

// Convert BF16 [rows, cols] -> FP32 [rows, cols].
void ablate_bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t count,
                        cudaStream_t stream);

// Accumulate column-wise sum (mean numerator) and optional diagonal sum-of-squares over
// FP32 [rows, cols] into `sum_out[cols]` and (if non-null) `sq_out[cols]`.
void ablate_accum_stats_f32(const float* x, std::int32_t rows, std::int32_t cols, float* sum_out,
                            float* sq_out, cudaStream_t stream);

// In-place scale FP32 buffer by `scale`.
void ablate_scale_f32(float* data, float scale, std::size_t count, cudaStream_t stream);

} // namespace mengine::ablate
