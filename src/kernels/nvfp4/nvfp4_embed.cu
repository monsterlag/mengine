#include "kernels/nvfp4/nvfp4.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace mengine::kernels {
namespace {

constexpr int kEmbedH      = dims::kHidden;       // 6656
constexpr int kEmbedBlocks = kEmbedH / 16;        // 416 = 13 warps
constexpr int kEmbedWarps  = kEmbedBlocks / 32;   // 13

static_assert(kEmbedH == 6656 && kEmbedBlocks == 416 && kEmbedWarps == 13);

__device__ __forceinline__ float block_sum_416(float v, float* warp_smem) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) warp_smem[warp] = v;
    __syncthreads();
    float tot = (lane < kEmbedWarps) ? warp_smem[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ void decode_block16_to_float(const std::uint8_t* codes8,
                                                        std::uint8_t scale_u8, float scale2,
                                                        float (&v)[16]) {
    const uint2 q = *reinterpret_cast<const uint2*>(codes8);
    std::uint32_t b0[4], b1[4];
    bf16x2_from_e2m1x4(q.x, b0);
    bf16x2_from_e2m1x4(q.y, b1);
    const float sc = float2_from_e4m3x2(static_cast<std::uint16_t>(scale_u8)).x * scale2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0[i]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1[i]));
        v[2 * i + 0]     = f0.x * sc;
        v[2 * i + 1]     = f0.y * sc;
        v[8 + 2 * i + 0] = f1.x * sc;
        v[8 + 2 * i + 1] = f1.y * sc;
    }
}

__device__ __forceinline__ void store_16_bf16(const float (&v)[16], __nv_bfloat16* dst) {
    uint4 o0, o1;
    auto* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    auto* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p0[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
        p1[i] = __floats2bfloat162_rn(v[8 + 2 * i], v[8 + 2 * i + 1]);
    }
    auto* out4 = reinterpret_cast<uint4*>(dst);
    out4[0]    = o0;
    out4[1]    = o1;
}

template <bool ApplyWeightlessNorm>
__global__ __launch_bounds__(kEmbedBlocks) void nvfp4_embed_gather_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales, float scale2,
    const std::int32_t* __restrict__ tokens, std::int32_t vocab, float rms_eps,
    __nv_bfloat16* __restrict__ out) {
    __shared__ float smem[kEmbedWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..415 (1 block of 16 elements per thread)
    pdl_wait();
    const std::int32_t tok = pdl_coherent(tokens)[t];
    const std::int32_t safe_tok = (tok >= 0 && tok < vocab) ? tok : 0;

    float v[16];
    const std::uint8_t* crow = codes + static_cast<std::int64_t>(safe_tok) * (kEmbedH / 2) + tid * 8;
    const std::uint8_t sc_u8 = scales[static_cast<std::int64_t>(safe_tok) * kEmbedBlocks + tid];
    decode_block16_to_float(crow, sc_u8, scale2, v);

    if constexpr (ApplyWeightlessNorm) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
        const float rstd = rsqrtf(block_sum_416(ss, smem) * (1.0f / float(kEmbedH)) + rms_eps);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= rstd;
    }

    pdl_trigger();
    store_16_bf16(v, out + static_cast<std::int64_t>(t) * kEmbedH + tid * 16);
}

__global__ __launch_bounds__(kEmbedBlocks) void nvfp4_dflash_embed_block_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales, float scale2,
    std::int32_t vocab, const std::int32_t* __restrict__ anchor_dev, std::int32_t mask_token_id,
    const __nv_bfloat16* __restrict__ ln0_w, float eps, __nv_bfloat16* __restrict__ x_out,
    __nv_bfloat16* __restrict__ norm0_out, const std::int32_t* __restrict__ pos0_dev,
    const std::int32_t* __restrict__ add_count_dev, std::int32_t* __restrict__ frontier_out) {
    __shared__ float smem[kEmbedWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..415

    const uint4* w4 = reinterpret_cast<const uint4*>(ln0_w + tid * 16);
    const uint4 w0  = w4[0];
    const uint4 w1  = w4[1];

    pdl_wait();
    const std::int32_t* anchor_c = pdl_coherent(anchor_dev);
    const std::int32_t* pos0_c   = pos0_dev ? pdl_coherent(pos0_dev) : nullptr;
    const std::int32_t* add_c    = add_count_dev ? pdl_coherent(add_count_dev) : nullptr;
    if (t == 0 && tid == 0 && frontier_out != nullptr) {
        const std::int32_t p0  = pos0_c ? *pos0_c : 0;
        const std::int32_t add = add_c ? *add_c : 0;
        *frontier_out          = p0 + add;
    }

    const std::int32_t tok      = (t == 0) ? *anchor_c : mask_token_id;
    const std::int32_t safe_tok = (tok >= 0 && tok < vocab) ? tok : 0;

    float v[16];
    const std::uint8_t* crow = codes + static_cast<std::int64_t>(safe_tok) * (kEmbedH / 2) + tid * 8;
    const std::uint8_t sc_u8 = scales[static_cast<std::int64_t>(safe_tok) * kEmbedBlocks + tid];
    decode_block16_to_float(crow, sc_u8, scale2, v);

    // DFlash-2 uses raw target embeddings (WITHOUT target embed_norm, matching sglang_muse_glimmer.py).
    store_16_bf16(v, x_out + static_cast<std::int64_t>(t) * kEmbedH + tid * 16);

    // Round to BF16 before layer-0 RMSNorm to match exact residual representation.
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
        ss   = fmaf(v[i], v[i], ss);
    }
    const float rstd = rsqrtf(block_sum_416(ss, smem) * (1.0f / float(kEmbedH)) + eps);

    const auto* wb0 = reinterpret_cast<const __nv_bfloat16*>(&w0);
    const auto* wb1 = reinterpret_cast<const __nv_bfloat16*>(&w1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i]     = v[i] * rstd * __bfloat162float(wb0[i]);
        v[8 + i] = v[8 + i] * rstd * __bfloat162float(wb1[i]);
    }
    pdl_trigger();
    store_16_bf16(v, norm0_out + static_cast<std::int64_t>(t) * kEmbedH + tid * 16);
}

__global__ void nvfp4_interleave_gate_up_kernel(const std::uint8_t* __restrict__ g_codes,
                                                const std::uint8_t* __restrict__ g_scales,
                                                const std::uint8_t* __restrict__ u_codes,
                                                const std::uint8_t* __restrict__ u_scales,
                                                std::int32_t I, std::int32_t K,
                                                std::uint8_t* __restrict__ dst_codes,
                                                std::uint8_t* __restrict__ dst_scales) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= I) return;
    const std::int32_t code_bytes  = K / 2;
    const std::int32_t scale_bytes = K / 16;
    const std::int32_t vec_bytes   = code_bytes / 16;

    const auto* gc = reinterpret_cast<const uint4*>(g_codes + static_cast<std::size_t>(row) * code_bytes);
    const auto* uc = reinterpret_cast<const uint4*>(u_codes + static_cast<std::size_t>(row) * code_bytes);
    auto* dc0      = reinterpret_cast<uint4*>(dst_codes + static_cast<std::size_t>(2 * row) * code_bytes);
    auto* dc1      = reinterpret_cast<uint4*>(dst_codes + static_cast<std::size_t>(2 * row + 1) * code_bytes);
    for (int i = static_cast<int>(threadIdx.x); i < vec_bytes; i += static_cast<int>(blockDim.x)) {
        dc0[i] = gc[i];
        dc1[i] = uc[i];
    }

    const std::uint8_t* gs = g_scales + static_cast<std::size_t>(row) * scale_bytes;
    const std::uint8_t* us = u_scales + static_cast<std::size_t>(row) * scale_bytes;
    std::uint8_t* ds0      = dst_scales + static_cast<std::size_t>(2 * row) * scale_bytes;
    std::uint8_t* ds1      = dst_scales + static_cast<std::size_t>(2 * row + 1) * scale_bytes;
    for (int i = static_cast<int>(threadIdx.x); i < scale_bytes; i += static_cast<int>(blockDim.x)) {
        ds0[i] = gs[i];
        ds1[i] = us[i];
    }
}

__global__ void nvfp4_dequant_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ scales, float scale2,
                                             std::int32_t N, std::int32_t K,
                                             __nv_bfloat16* __restrict__ out) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= N) return;
    const std::int32_t blocks = K / 16;
    for (int b = static_cast<int>(threadIdx.x); b < blocks; b += static_cast<int>(blockDim.x)) {
        float v[16];
        decode_block16_to_float(codes + static_cast<std::size_t>(row) * (K / 2) + b * 8,
                                scales[static_cast<std::size_t>(row) * blocks + b], scale2, v);
        store_16_bf16(v, out + static_cast<std::size_t>(row) * K + b * 16);
    }
}

} // namespace

void nvfp4_embed_gather(const Nvfp4Matrix& embed_table, const std::int32_t* tokens, std::int32_t T,
                        bool apply_weightless_rmsnorm, float rms_eps, __nv_bfloat16* out,
                        cudaStream_t stream) {
    if (T <= 0) return;
    if (embed_table.K != kEmbedH) {
        throw std::invalid_argument("nvfp4_embed_gather: expected K == 6656");
    }
    if (apply_weightless_rmsnorm) {
        CUDA_CHECK(pdl_launch(nvfp4_embed_gather_kernel<true>, dim3(unsigned(T)),
                              dim3(kEmbedBlocks), 0, stream, embed_table.codes, embed_table.scales,
                              embed_table.scale2, tokens, embed_table.N, rms_eps, out));
    } else {
        CUDA_CHECK(pdl_launch(nvfp4_embed_gather_kernel<false>, dim3(unsigned(T)),
                              dim3(kEmbedBlocks), 0, stream, embed_table.codes, embed_table.scales,
                              embed_table.scale2, tokens, embed_table.N, rms_eps, out));
    }
}

void nvfp4_dflash_embed_block(const Nvfp4Matrix& embed_table, const std::int32_t* anchor_dev,
                              std::int32_t mask_token_id, const __nv_bfloat16* ln0_w,
                              std::int32_t B, float eps, __nv_bfloat16* x_out,
                              __nv_bfloat16* norm0_out, const std::int32_t* pos0_dev,
                              const std::int32_t* add_count_dev, std::int32_t* frontier_out,
                              cudaStream_t stream) {
    if (B <= 0) return;
    if (embed_table.K != kEmbedH) {
        throw std::invalid_argument("nvfp4_dflash_embed_block: expected K == 6656");
    }
    CUDA_CHECK(pdl_launch(nvfp4_dflash_embed_block_kernel, dim3(unsigned(B)), dim3(kEmbedBlocks),
                          0, stream, embed_table.codes, embed_table.scales, embed_table.scale2,
                          embed_table.N, anchor_dev, mask_token_id, ln0_w, eps, x_out, norm0_out,
                          pos0_dev, add_count_dev, frontier_out));
}

void nvfp4_interleave_gate_up(const std::uint8_t* gate_codes, const std::uint8_t* gate_scales,
                              const std::uint8_t* up_codes, const std::uint8_t* up_scales,
                              std::int32_t I, std::int32_t K, std::uint8_t* dst_codes,
                              std::uint8_t* dst_scales, cudaStream_t stream) {
    if (I <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::invalid_argument("nvfp4_interleave_gate_up: invalid dimensions");
    }
    nvfp4_interleave_gate_up_kernel<<<dim3(unsigned(I)), 256, 0, stream>>>(
        gate_codes, gate_scales, up_codes, up_scales, I, K, dst_codes, dst_scales);
    CUDA_CHECK(cudaGetLastError());
}

void nvfp4_dequant_to_bf16(const Nvfp4Matrix& w, __nv_bfloat16* out, cudaStream_t stream) {
    if (w.N <= 0 || w.K <= 0 || (w.K % 16) != 0) {
        throw std::invalid_argument("nvfp4_dequant_to_bf16: invalid dimensions");
    }
    nvfp4_dequant_to_bf16_kernel<<<dim3(unsigned(w.N)), 256, 0, stream>>>(
        w.codes, w.scales, w.scale2, w.N, w.K, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mengine::kernels
