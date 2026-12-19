#include "kernels/attention/attention.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/kv_nvfp4_d128.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/rope500k.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mengine::kernels {
namespace {

// Exact D=128 RoPE inverse frequencies for theta = 500,000.0 from shared __constant__ LUT.
__device__ __forceinline__ float2 rope500k_sincos(std::int32_t pos, int pair) {
    return rope500k_sincos_lut(pos, pair);
}

// ------------------------------------------------------------------ Local SWA QK-norm + RoPE + Ring
// Grid: (T, kQHeads + kKvHeads + kKvHeads) = (T, 36):
//   blockIdx.y in [0, 32): Q head (weightless RMSNorm + NeoX RoPE in-place)
//   blockIdx.y in [32, 34): K head (weightless RMSNorm + NeoX RoPE -> k_inout and/or k_ring)
//   blockIdx.y in [34, 36): V head (copy to v_ring when WriteRing is true)
// Block: 32 threads (1 warp -> 2 NeoX pairs/lane = 4 dims/lane, zero SMEM, zero __syncthreads()!).
template <bool WriteRing>
__global__ __launch_bounds__(32) void qk_norm_rope_local_kernel(
    __nv_bfloat16* __restrict__ q_inout, __nv_bfloat16* __restrict__ k_inout,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring, std::int32_t pos0_host,
    const std::int32_t* __restrict__ pos0_dev,
    const std::int32_t* __restrict__ rope_positions_dev) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 -> pairs (2*lane, 2*lane+1)

    pdl_wait();
    const std::int32_t pos_slot = (pos0_dev ? *pdl_coherent(pos0_dev) : pos0_host) + t;
    const std::int32_t pos      = rope_positions_dev ? pdl_coherent(rope_positions_dev)[t] : pos_slot;
    const std::int32_t slot     = pos_slot & (dims::kSwaRingCap - 1);

    if (head >= dims::kQHeads + dims::kKvHeads) {
        if constexpr (WriteRing) {
            const int vh    = head - (dims::kQHeads + dims::kKvHeads);
            const auto* src = reinterpret_cast<const uint2*>(
                pdl_coherent(v_in) + static_cast<std::size_t>(t) * dims::kKvDim +
                vh * dims::kHeadDim);
            auto* dst = reinterpret_cast<uint2*>(
                v_ring + static_cast<std::size_t>(slot) * dims::kKvDim + vh * dims::kHeadDim);
            dst[lane] = src[lane];
        }
        pdl_trigger();
        return;
    }

    const bool is_q = (head < dims::kQHeads);
    __nv_bfloat16* ptr =
        is_q ? (pdl_coherent(q_inout) + static_cast<std::size_t>(t) * dims::kQDim +
                head * dims::kHeadDim)
             : (pdl_coherent(k_inout) + static_cast<std::size_t>(t) * dims::kKvDim +
                (head - dims::kQHeads) * dims::kHeadDim);

    const __nv_bfloat162 x_lo = reinterpret_cast<const __nv_bfloat162*>(ptr)[lane];
    const __nv_bfloat162 x_hi = reinterpret_cast<const __nv_bfloat162*>(ptr + 64)[lane];
    const float2 f_lo         = __bfloat1622float2(x_lo);
    const float2 f_hi         = __bfloat1622float2(x_hi);
    const float ss =
        warp_reduce_sum(f_lo.x * f_lo.x + f_lo.y * f_lo.y + f_hi.x * f_hi.x + f_hi.y * f_hi.y);
    const float rstd = rsqrtf(ss * (1.0f / float(dims::kHeadDim)) + dims::kRmsEps);

    const float2 sc0 = rope500k_sincos(pos, 2 * lane);
    const float2 sc1 = rope500k_sincos(pos, 2 * lane + 1);
    const float n0l  = f_lo.x * rstd;
    const float n1l  = f_lo.y * rstd;
    const float n0h  = f_hi.x * rstd;
    const float n1h  = f_hi.y * rstd;

    const __nv_bfloat162 y_lo =
        __floats2bfloat162_rn(n0l * sc0.y - n0h * sc0.x, n1l * sc1.y - n1h * sc1.x);
    const __nv_bfloat162 y_hi =
        __floats2bfloat162_rn(n0h * sc0.y + n0l * sc0.x, n1h * sc1.y + n1l * sc1.x);

    if (is_q) {
        reinterpret_cast<__nv_bfloat162*>(ptr)[lane]      = y_lo;
        reinterpret_cast<__nv_bfloat162*>(ptr + 64)[lane] = y_hi;
    } else {
        const int kh = head - dims::kQHeads;
        if constexpr (WriteRing) {
            __nv_bfloat16* kdst =
                k_ring + static_cast<std::size_t>(slot) * dims::kKvDim + kh * dims::kHeadDim;
            reinterpret_cast<__nv_bfloat162*>(kdst)[lane]      = y_lo;
            reinterpret_cast<__nv_bfloat162*>(kdst + 64)[lane] = y_hi;
        } else {
            reinterpret_cast<__nv_bfloat162*>(ptr)[lane]      = y_lo;
            reinterpret_cast<__nv_bfloat162*>(ptr + 64)[lane] = y_hi;
        }
    }
    pdl_trigger();
}

__global__ __launch_bounds__(64) void swa_kv_ring_commit_kernel(
    const __nv_bfloat16* __restrict__ k_chunk, const __nv_bfloat16* __restrict__ v_chunk,
    __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
    std::int32_t start_t, std::int32_t pos0_host) {
    const int idx  = static_cast<int>(blockIdx.x);
    const int t    = start_t + idx;
    const int head = static_cast<int>(blockIdx.y); // 0..1 = K, 2..3 = V
    const int tid  = static_cast<int>(threadIdx.x); // 0..31 used (uint2 = 4 BF16s x 32 = 128)
    if (tid >= 32) return;
    const std::int32_t slot = (pos0_host + t) & (dims::kSwaRingCap - 1);
    const bool is_k         = (head < dims::kKvHeads);
    const int h             = is_k ? head : (head - dims::kKvHeads);
    const auto* src         = reinterpret_cast<const uint2*>(
        (is_k ? k_chunk : v_chunk) + static_cast<std::size_t>(t) * dims::kKvDim +
        h * dims::kHeadDim);
    auto* dst = reinterpret_cast<uint2*>(
        (is_k ? k_ring : v_ring) + static_cast<std::size_t>(slot) * dims::kKvDim +
        h * dims::kHeadDim);
    dst[tid] = src[tid];
}

// ------------------------------------------------------------------ Global NoPE QK-norm + KV write
// Grid: (T, kQHeads + kKvHeads + kKvHeads) = (T, 36):
//   blockIdx.y in [0, 32): Q head (weightless RMSNorm in-place, NO RoPE)
//   blockIdx.y in [32, 34): K head (weightless RMSNorm -> paged NVFP4 or BF16 KV cache)
//   blockIdx.y in [34, 36): V head (paged NVFP4 or BF16 KV cache)
// Block: 32 threads (1 warp -> 4 elements per thread = 128 dims!).
template <bool IsNvfp4>
__global__ __launch_bounds__(32) void qk_norm_global_kv_write_kernel(
    __nv_bfloat16* __restrict__ q_inout, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, GlobalKvLayer gkv, std::int32_t pos0_host,
    const std::int32_t* __restrict__ pos0_dev) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 0..31, owns 4 contiguous dims [4*lane..4*lane+3]

    pdl_wait();
    const std::int32_t pos = (pos0_dev ? *pdl_coherent(pos0_dev) : pos0_host) + t;

    if (head < dims::kQHeads) {
        __nv_bfloat16* qptr = pdl_coherent(q_inout) + static_cast<std::size_t>(t) * dims::kQDim +
                              head * dims::kHeadDim;
        const uint2 raw     = reinterpret_cast<const uint2*>(qptr)[lane];
        const auto* b2      = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0     = __bfloat1622float2(b2[0]);
        const float2 f1     = __bfloat1622float2(b2[1]);
        const float ss      = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        const float rstd    = rsqrtf(ss * (1.0f / float(dims::kHeadDim)) + dims::kRmsEps);
        uint2 out;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out);
        ob[0]    = __floats2bfloat162_rn(f0.x * rstd, f0.y * rstd);
        ob[1]    = __floats2bfloat162_rn(f1.x * rstd, f1.y * rstd);
        reinterpret_cast<uint2*>(qptr)[lane] = out;
        pdl_trigger();
        return;
    }

    const bool is_k = (head < dims::kQHeads + dims::kKvHeads);
    const int kh    = is_k ? (head - dims::kQHeads) : (head - dims::kQHeads - dims::kKvHeads);
    const __nv_bfloat16* src =
        (is_k ? pdl_coherent(k_in) : pdl_coherent(v_in)) +
        static_cast<std::size_t>(t) * dims::kKvDim + kh * dims::kHeadDim;

    const uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
    const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0       = __bfloat1622float2(b2[0]);
    float2 f1       = __bfloat1622float2(b2[1]);

    if (is_k) {
        const float ss   = warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
        const float rstd = rsqrtf(ss * (1.0f / float(dims::kHeadDim)) + dims::kRmsEps);
        f0.x *= rstd;
        f0.y *= rstd;
        f1.x *= rstd;
        f1.y *= rstd;
    }

    if constexpr (!IsNvfp4) {
        uint2 out;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out);
        ob[0]    = __floats2bfloat162_rn(f0.x, f0.y);
        ob[1]    = __floats2bfloat162_rn(f1.x, f1.y);
        __nv_bfloat16* dst = (is_k ? gkv.k_bf16 : gkv.v_bf16) +
                             global_kv_offset<kGlobalKvHeadDim>(pos, kh, 0);
        reinterpret_cast<uint2*>(dst)[lane] = out;
    } else {
        // 4 contiguous lanes (group = lane >> 2, sub = lane & 3) form one 16-element NVFP4 block.
        // Round K to BF16 first if matching PyTorch post-qk_norm BF16 -> NVFP4 KV semantics.
        if (is_k) {
            f0 = __bfloat1622float2(__floats2bfloat162_rn(f0.x, f0.y));
            f1 = __bfloat1622float2(__floats2bfloat162_rn(f1.x, f1.y));
        }
        float bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        bmax       = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax       = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

        std::uint8_t sc_u8 = 0;
        float inv_sc       = 0.0f;
        if (bmax > 0.0f) {
            const float bounded =
                fminf(kKvNvfp4ScaleMax, fmaxf(kKvNvfp4ScaleMin, bmax / kKvNvfp4MaxFinite));
            sc_u8        = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
            const float sc = float2_from_e4m3x2(static_cast<std::uint16_t>(sc_u8)).x;
            inv_sc       = 1.0f / sc;
        }
        const std::uint8_t c0 = quant_e2m1_pair(f0.x * inv_sc, f0.y * inv_sc);
        const std::uint8_t c1 = quant_e2m1_pair(f1.x * inv_sc, f1.y * inv_sc);
        const std::uint16_t c01 = std::uint16_t(c0) | (std::uint16_t(c1) << 8);

        std::uint8_t* dst_codes = (is_k ? gkv.k_codes : gkv.v_codes) +
                                  global_kv_offset<kKvNvfp4CodeBytes>(pos, kh, 0);
        reinterpret_cast<std::uint16_t*>(dst_codes)[lane] = c01;

        if ((lane & 3) == 0) {
            const int grp = lane >> 2;
            std::uint8_t* dst_scales = (is_k ? gkv.k_scales : gkv.v_scales) +
                                       global_kv_offset<kKvNvfp4Groups>(pos, kh, 0);
            dst_scales[grp] = sc_u8;
        }
    }
    pdl_trigger();
}

} // namespace

void qk_norm_rope_local(__nv_bfloat16* q_inout, __nv_bfloat16* k_inout, const __nv_bfloat16* v_in,
                        const SwaKvLayer& swa, std::int32_t T, std::int32_t pos0_host,
                        const std::int32_t* pos0_dev, bool write_ring, cudaStream_t stream,
                        const std::int32_t* rope_positions_dev) {
    if (T <= 0) return;
    const dim3 grid(unsigned(T), unsigned(dims::kQHeads + 2 * dims::kKvHeads));
    if (write_ring) {
        CUDA_CHECK(pdl_launch(qk_norm_rope_local_kernel<true>, grid, dim3(32), 0, stream, q_inout,
                              k_inout, v_in, swa.k_ring, swa.v_ring, pos0_host, pos0_dev,
                              rope_positions_dev));
    } else {
        CUDA_CHECK(pdl_launch(qk_norm_rope_local_kernel<false>, grid, dim3(32), 0, stream, q_inout,
                              k_inout, v_in, swa.k_ring, swa.v_ring, pos0_host, pos0_dev,
                              rope_positions_dev));
    }
}

void swa_kv_ring_commit(const __nv_bfloat16* k_chunk, const __nv_bfloat16* v_chunk,
                        const SwaKvLayer& swa, std::int32_t T, std::int32_t pos0_host,
                        cudaStream_t stream) {
    if (T <= 0) return;
    const std::int32_t keep    = T < dims::kSwaRingCap ? T : dims::kSwaRingCap;
    const std::int32_t start_t = T - keep;
    const dim3 grid(unsigned(keep), unsigned(2 * dims::kKvHeads));
    swa_kv_ring_commit_kernel<<<grid, 64, 0, stream>>>(k_chunk, v_chunk, swa.k_ring, swa.v_ring,
                                                       start_t, pos0_host);
    CUDA_CHECK(cudaGetLastError());
}

void qk_norm_global_kv_write(__nv_bfloat16* q_inout, const __nv_bfloat16* k_in,
                             const __nv_bfloat16* v_in, const GlobalKvLayer& global_kv,
                             std::int32_t T, std::int32_t pos0_host, const std::int32_t* pos0_dev,
                             cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(unsigned(T), unsigned(dims::kQHeads + 2 * dims::kKvHeads));
    if (global_kv.format == KvCacheStorage::NVFP4) {
        CUDA_CHECK(pdl_launch(qk_norm_global_kv_write_kernel<true>, grid, dim3(32), 0, stream,
                              q_inout, k_in, v_in, global_kv, pos0_host, pos0_dev));
    } else {
        CUDA_CHECK(pdl_launch(qk_norm_global_kv_write_kernel<false>, grid, dim3(32), 0, stream,
                              q_inout, k_in, v_in, global_kv, pos0_host, pos0_dev));
    }
}

} // namespace mengine::kernels
