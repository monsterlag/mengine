#pragma once

// Dense ModelOpt NVFP4 (E2M1 + block-16 E4M3 + scalar FP32 weight_scale_2) kernels for
// Meta Muse Glimmer 1.5 and its DFlash-2 drafter.
//
// Multi-arch support (sm_86 Ampere, sm_89 Ada, sm_120a / sm_121a Blackwell):
//   - T == 1:     Streaming warp GEMV (native cvt on Blackwell, bit-exact PRMT on Ampere/Ada)
//   - T == 2..16: Register-direct W4A16 BF16-MMA (reads weights ONCE across all T tokens)
//   - T > 16:     Native Blackwell W4A4 (or 2-term W4A16) mma.nvfp4 on sm_100+,
//                 double-buffered cp.async W4A16 BF16-MMA + PRMT on sm_86/sm_89 (and validation)
//
// All kernels are CUDA-graph capturable.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mengine::kernels {

struct Nvfp4Matrix {
    const std::uint8_t* codes  = nullptr; // [N, K/2] packed E2M1 (even elem in low nibble)
    const std::uint8_t* scales = nullptr; // [N, K/16] FP8 E4M3FN block scales
    float scale2               = 1.0f;    // scalar per-tensor weight_scale_2 (amax / 2688.0)
    std::int32_t N             = 0;       // output rows (multiple of 16)
    std::int32_t K             = 0;       // input cols (multiple of 128)
};

// Scratch buffers for Blackwell W4A4 / 2-term W4A16 activation quantization during prefill.
struct Nvfp4ActScratch {
    std::uint8_t* a_hi = nullptr; // [max_T, max_K/2]
    std::uint8_t* a_lo = nullptr; // [max_T, max_K/2] (used only in 2-term W4A16 mode)
    std::uint8_t* s_hi = nullptr; // [max_T, max_K/16]
    std::uint8_t* s_lo = nullptr; // [max_T, max_K/16]
    float* scale2      = nullptr; // [max_T]
};

[[nodiscard]] std::size_t nvfp4_act_scratch_bytes(std::int32_t max_tokens, std::int32_t max_k);
Nvfp4ActScratch bind_nvfp4_act_scratch(void* base, std::int32_t max_tokens, std::int32_t max_k);

// ------------------------------------------------------------------ Embedding gather
// Gathers T token embeddings directly from NVFP4 embed_tokens [vocab, 6656].
// If `apply_weightless_rmsnorm` is true (target model), applies weightless RMSNorm (eps=1e-5).
// If false (DFlash-2 drafter), writes raw dequantized BF16 embeddings.
void nvfp4_embed_gather(const Nvfp4Matrix& embed_table, const std::int32_t* tokens, std::int32_t T,
                        bool apply_weightless_rmsnorm, float rms_eps, __nv_bfloat16* out,
                        cudaStream_t stream);

// DFlash-2 fused block embedding: row 0 = embed[*anchor_dev], rows 1..B-1 = embed[mask_token_id]
// (WITHOUT target embed_norm!), writes raw embeddings to `x_out` [B, 6656], applies layer-0 plain
// RMSNorm into `norm0_out` [B, 6656], and optionally computes `*frontier_out = *pos0_dev + *add_dev`.
void nvfp4_dflash_embed_block(const Nvfp4Matrix& embed_table, const std::int32_t* anchor_dev,
                              std::int32_t mask_token_id, const __nv_bfloat16* ln0_w,
                              std::int32_t B, float eps, __nv_bfloat16* x_out,
                              __nv_bfloat16* norm0_out, const std::int32_t* pos0_dev,
                              const std::int32_t* add_count_dev, std::int32_t* frontier_out,
                              cudaStream_t stream);

// ------------------------------------------------------------------ Dense linear projections
// Generic Y[T, N] = X[T, K] * W[N, K]^T (BF16 in/out).
// When `use_w4a4` is true and GPU supports sm_100+ NVFP4 MMA and T > 16, uses native 1-term W4A4
// dynamic per-token FP4 MMA (for QAT-trained MLPs). When `use_w4a4` is false and `scratch.a_lo`
// is non-null on sm_100+ with T > 32, uses 2-term residual W4A16 FP4 MMA.
void nvfp4_linear_bf16(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                       __nv_bfloat16* out, bool use_w4a4, const Nvfp4ActScratch* scratch,
                       cudaStream_t stream);

// Fused QKV + Gate projection for Muse Glimmer 1.5 attention:
//   W is [8704, 6656] packed as [Q(4096) | K(256) | V(256) | Gate(4096)].
//   Writes q_out [T, 4096], k_out [T, 256], v_out [T, 256], gate_out [T, 4096].
void nvfp4_qkvg_proj(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                     __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                     __nv_bfloat16* gate_out, const Nvfp4ActScratch* scratch, cudaStream_t stream);

// Fused interleaved Gate+Up projection + SwiGLU:
//   W is [2*I, K] with row 2*j = gate[j] and row 2*j+1 = up[j].
//   Writes out [T, I] = bf16(silu(gate) * up).
void nvfp4_gate_up_swiglu(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                          __nv_bfloat16* out, bool use_w4a4, const Nvfp4ActScratch* scratch,
                          cudaStream_t stream);

// LM head: Y[T, N] = softcap * tanh((X[T, K] * W[N, K]^T) * (output_mult / softcap)) in FP32.
// If `softcap <= 0`, skips tanh and just multiplies by `output_mult`.
// If `use_one_term_fp4` is true (e.g. DFlash-2 proposal head), uses fast 1-term W4A4 MMA on sm_100+.
void nvfp4_lm_head_logits(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                          float output_mult, float softcap, float* logits_out,
                          cudaStream_t stream, const Nvfp4ActScratch* scratch = nullptr,
                          bool use_one_term_fp4 = false);

// ------------------------------------------------------------------ Startup / utility kernels
// Interleaves separate gate [I, K] and up [I, K] NVFP4 codes & scales into [2*I, K] where
// dst[2*j] = gate[j] and dst[2*j+1] = up[j].
void nvfp4_interleave_gate_up(const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
                              const std::uint8_t* up_codes, const std::uint8_t* up_scales,
                              std::int32_t I, std::int32_t K, std::uint8_t* dst_codes,
                              std::uint8_t* dst_scales, cudaStream_t stream);

// Exact reference dequantization of NVFP4 matrix [N, K] -> BF16 [N, K] (used in unit tests).
void nvfp4_dequant_to_bf16(const Nvfp4Matrix& w, __nv_bfloat16* out, cudaStream_t stream);

} // namespace mengine::kernels
