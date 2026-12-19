#pragma once

// Unit-scale block-16 NVFP4 KV-cache codec for Muse Glimmer 1.5 global NoPE layers (D = 128).
// Exact match to Meta's qat_quantization_spec.json:
//   - element_format: fp4_e2m1 (block_size = 16)
//   - block_scale_format: fp8_e4m3fn, clamped to [2^-9, 448.0]
//   - global_scale: 1.0 (fixed unit scale)
// Works across sm_86, sm_89, sm_120a, sm_121a via kernels/common/nvfp4_codec.cuh.

#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace mengine::kernels {

inline constexpr std::int32_t kGlobalKvHeadDim     = dims::kHeadDim; // 128
inline constexpr std::int32_t kGlobalKvHeads       = dims::kKvHeads; // 2
inline constexpr float kKvNvfp4MaxFinite           = 6.0f;
inline constexpr float kKvNvfp4ScaleMin            = 0x1p-9f;
inline constexpr float kKvNvfp4ScaleMax            = 448.0f;

// PageMajor layout: [page][kv_head][token_in_page (0..63)][elem (0..Stride-1)]
template <std::int32_t ElemStride>
__host__ __device__ __forceinline__ std::int64_t
global_kv_offset(std::int32_t pos, std::int32_t kv_head, std::int32_t elem) {
    const std::int64_t page = pos >> 6;
    const std::int64_t off  = pos & 63;
    return (((page * kGlobalKvHeads + kv_head) * kGlobalKvPageSize + off) * ElemStride) + elem;
}

struct KvNvfp4Block16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KvNvfp4Block16 kv_nvfp4_quantize_16(const float (&vals)[16]) {
    float max_abs = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { max_abs = fmaxf(max_abs, fabsf(vals[i])); }

    KvNvfp4Block16 out{};
    if (max_abs == 0.0f) return out;

    const float raw_scale = max_abs / kKvNvfp4MaxFinite;
    const float bounded   = fminf(kKvNvfp4ScaleMax, fmaxf(kKvNvfp4ScaleMin, raw_scale));
    out.scale             = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float sc_rep    = float2_from_e4m3x2(static_cast<std::uint16_t>(out.scale)).x;
    const float inv_sc    = 1.0f / sc_rep;

    std::uint8_t b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = quant_e2m1_pair(vals[2 * i] * inv_sc, vals[2 * i + 1] * inv_sc);
    }
    out.codes_lo = std::uint32_t(b[0]) | (std::uint32_t(b[1]) << 8) | (std::uint32_t(b[2]) << 16) |
                   (std::uint32_t(b[3]) << 24);
    out.codes_hi = std::uint32_t(b[4]) | (std::uint32_t(b[5]) << 8) | (std::uint32_t(b[6]) << 16) |
                   (std::uint32_t(b[7]) << 24);
    return out;
}

// Decodes 4 consecutive E2M1 elements (2 bytes) with E4M3 scale byte into float4.
__device__ __forceinline__ float4 kv_nvfp4_dequant_4_f32(std::uint16_t two_bytes,
                                                         std::uint8_t scale_u8) {
    std::uint32_t h0, h1;
    bf16x2_from_e2m1x2_pair(two_bytes & 0xffu, (two_bytes >> 8) & 0xffu, h0, h1);
    const float sc  = float2_from_e4m3x2(static_cast<std::uint16_t>(scale_u8)).x;
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1));
    return make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
}

// Decodes 4 consecutive E2M1 elements (2 bytes) with E4M3 scale byte into 2 packed BF16x2 words.
__device__ __forceinline__ uint2 kv_nvfp4_dequant_4_bf16(std::uint16_t two_bytes,
                                                         std::uint8_t scale_u8) {
    std::uint32_t h0, h1;
    bf16x2_from_e2m1x2_pair(two_bytes & 0xffu, (two_bytes >> 8) & 0xffu, h0, h1);
    const float sc           = float2_from_e4m3x2(static_cast<std::uint16_t>(scale_u8)).x;
    const __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);
    const __nv_bfloat162 r0  = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), sc2);
    const __nv_bfloat162 r1  = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), sc2);
    return make_uint2(*reinterpret_cast<const std::uint32_t*>(&r0),
                      *reinterpret_cast<const std::uint32_t*>(&r1));
}

} // namespace mengine::kernels
