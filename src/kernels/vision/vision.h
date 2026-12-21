#pragma once

// CUDA kernels for the Meta Muse Glimmer 1.5 native vision encoder:
//   - 50-layer ViT (hidden=1536, inter=8960, 16 heads x 96, MXFP8 attn/fc2 + NVFP4 fc1)
//   - Hybrid window_attention (32x32 patch windows) + full_attention (layers 3,7,...,47,49)
//   - Bilinear 32x32 pos_embed (align_corners=False, padding="zeros", ij or xy order)
//   - 2D axial NeoX RoPE (theta=10000, spatial_dim=48, 1-indexed flipped coords)
//   - Variable-length bidirectional BF16 MMA FlashAttention (head_dim=96, sm_80+)
//   - Fused window un-permute + 2x2 pixel_shuffle (with exact permute(0,2,1) channel grouping)
//   - 2-layer exact-GELU vision_adapter (6144 -> 4096 -> 4096) + vision_projection (-> 6656)
//   - Weightless perception_emb_norm RMSNorm (6656, eps=1e-5)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mengine::kernels {

enum class VisionGemmEpilogue : std::uint8_t {
    None,
    Bias,
};

// Lightweight cuBLASLt BF16 GEMM context for ViT shapes:
//   D[M][N] = epilogue(X[M][K] @ W[N][K]^T + bias)  (row-major BF16, FP32 accumulation).
class VisionCublas {
public:
    VisionCublas();
    ~VisionCublas();
    VisionCublas(const VisionCublas&)            = delete;
    VisionCublas& operator=(const VisionCublas&) = delete;

    // Returns true if the requested epilogue was fused inside cuBLASLt; returns false if it fell
    // back to a plain GEMM (caller must apply bias separately).
    bool gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   std::int32_t m, std::int32_t n, std::int32_t k, void* workspace,
                   std::size_t workspace_bytes, cudaStream_t stream,
                   const __nv_bfloat16* bias = nullptr,
                   VisionGemmEpilogue epilogue = VisionGemmEpilogue::None);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

inline constexpr std::size_t kVisionCublasWorkspaceBytes = 32ULL << 20;

// Work tile for variable-length bidirectional vision attention (window or full).
struct VisionAttnTile {
    std::int32_t q_start;
    std::int32_t q_end;
    std::int32_t kv_start;
    std::int32_t kv_end;
};

// Dequantizes an MXFP8 weight matrix (FP8 E4M3FN codes [N, K] + block-32 E8M0 uint8 scales
// [N, K/32]) into BF16 [N, K]. Works identically across sm_80..sm_121a.
void vision_dequant_mxfp8_to_bf16(const std::uint8_t* codes_e4m3, const std::uint8_t* scales_e8m0,
                                  __nv_bfloat16* out, std::int32_t N, std::int32_t K,
                                  cudaStream_t stream);

// Adds bilinearly interpolated 32x32 pos_embed (align_corners=false, padding="zeros") in-place
// onto x[grid_h * grid_w, 1536].
void vision_pos_embed_add(__nv_bfloat16* x, const __nv_bfloat16* pos_embed, std::int32_t grid_h,
                          std::int32_t grid_w, bool use_ij_pos_encoding, cudaStream_t stream);

// Standard LayerNorm (exact two-pass mean + variance, eps=1e-5) over [rows, 1536] BF16 -> BF16.
void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t rows,
                      cudaStream_t stream);

// Gathers rows: dst[i, 0..1536) = src[indices[i], 0..1536).
void vision_gather_rows_1536(const __nv_bfloat16* src, const std::int32_t* indices,
                             __nv_bfloat16* dst, std::int32_t rows, cudaStream_t stream);

// Fused residual add (+ optional bias) + LayerNorm (eps=1e-5) over [rows, 1536] BF16.
void vision_residual_add_layernorm(__nv_bfloat16* residual, const __nv_bfloat16* delta,
                                   const __nv_bfloat16* delta_bias, const __nv_bfloat16* norm_w,
                                   const __nv_bfloat16* norm_b, __nv_bfloat16* norm_out,
                                   std::int32_t rows, cudaStream_t stream);

// Splits packed qkv [N, 4608] ([Q(1536)|K(1536)|V(1536)]) + optional bias into head-major
// Q, K, V [16, N, 96] and applies 2D axial NeoX RoPE (theta=10000, spatial_dim=48) using
// pos_xy [N, 2] = (w + 1, h + 1).
void vision_qkv_rope_split(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                           const std::int32_t* pos_xy, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                           __nv_bfloat16* v_out, std::int32_t n_patches, cudaStream_t stream);

// Variable-length bidirectional tiled BF16 FlashAttention (m16n8k16 MMA, head_dim=96, sm_80+).
// Q, K, V: [16, N, 96] BF16 -> out: [N, 1536] BF16 (token-major).
void vision_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, const VisionAttnTile* tiles,
                                 std::int32_t num_tiles, std::int32_t n_patches,
                                 __nv_bfloat16* out, cudaStream_t stream);

// Exact erf GELU (+ optional bias): out[i] = bf16(gelu_erf(float(x[i]) + bias[i % cols])).
// Safe for in-place (out == x) and bias == nullptr.
void vision_bias_gelu_exact(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                            std::int32_t rows, std::int32_t cols, cudaStream_t stream);

// Fused window un-permute + 2x2 pixel_shuffle with exact .permute(0, 2, 1) channel grouping:
//   src_win [N, 1536] -> out [(grid_h/2)*(grid_w/2), 6144].
void vision_unpermute_pixel_shuffle(const __nv_bfloat16* src_win,
                                    const std::int32_t* inv_window_index, std::int32_t grid_h,
                                    std::int32_t grid_w, __nv_bfloat16* out, cudaStream_t stream);

// Weightless RMSNorm (perception_emb_norm) over [rows, 6656] BF16 -> BF16 (safe in-place).
void vision_weightless_rmsnorm_6656(const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t rows,
                                    float eps, cudaStream_t stream);

} // namespace mengine::kernels
