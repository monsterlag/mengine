#include "kernels/dflash/dflash.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/rope500k.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/head/sampling_device.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mengine::kernels {
namespace {

constexpr int kH          = dims::kDflashHidden;        // 6656
constexpr int kGroups     = dims::kDflashConvGroups;    // 416 (13 warps)
constexpr int kWarps416   = kGroups / 32;               // 13
constexpr int kConvOut    = dims::kDflashConvProjOut;   // 1664
constexpr int kQHeads     = dims::kDflashQHeads;        // 32
constexpr int kKvHeads    = dims::kDflashKvHeads;       // 8
constexpr int kGqa        = kQHeads / kKvHeads;         // 4
constexpr int kD          = dims::kDflashHeadDim;       // 128
constexpr int kQDim       = dims::kDflashQDim;          // 4096
constexpr int kKvDim      = dims::kDflashKvDim;         // 1024
constexpr int kQkvDim     = dims::kDflashQkvDim;        // 6144
constexpr int kRingMask   = dims::kDflashRingCap - 1;   // 2047
constexpr int kRank       = dims::kDflashSelectorRank;  // 256
constexpr int kTopK       = dims::kDflashSelectorTopK;  // 16
constexpr float kAttnScale = 0.08838834764831845f;      // 1 / sqrt(128)

__device__ __forceinline__ float2 df_rope500k_sincos(std::int32_t pos, int pair) {
    return rope500k_sincos_lut(pos, pair);
}

__device__ __forceinline__ float block_sum_416(float v, float* smem) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < kWarps416) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ void load16_bf16(const __nv_bfloat16* p, float (&v)[16]) {
    const auto* u  = reinterpret_cast<const uint4*>(p);
    const uint4 q0 = u[0], q1 = u[1];
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&q0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&q1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0  = __bfloat1622float2(b0[i]);
        const float2 f1  = __bfloat1622float2(b1[i]);
        v[2 * i + 0]     = f0.x;
        v[2 * i + 1]     = f0.y;
        v[8 + 2 * i + 0] = f1.x;
        v[8 + 2 * i + 1] = f1.y;
    }
}

__device__ __forceinline__ void store16_bf16(const float (&v)[16], __nv_bfloat16* p) {
    uint4 o0, o1;
    auto* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    auto* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        b0[i] = __floats2bfloat162_rn(v[2 * i + 0], v[2 * i + 1]);
        b1[i] = __floats2bfloat162_rn(v[8 + 2 * i + 0], v[8 + 2 * i + 1]);
    }
    auto* u = reinterpret_cast<uint4*>(p);
    u[0]    = o0;
    u[1]    = o1;
}

// ------------------------------------------------------------------ 1. Context KV Ring Write
__global__ __launch_bounds__(64) void dflash_context_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_raw, const __nv_bfloat16* __restrict__ k_norm_w,
    const std::int32_t* __restrict__ pos0_dev, const std::int32_t* __restrict__ valid_count_dev,
    std::int32_t pos0_host, float eps, __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y); // 0..7 = K, 8..15 = V
    const int tid  = static_cast<int>(threadIdx.x);

    pdl_wait();
    if (valid_count_dev != nullptr && t >= *pdl_coherent(valid_count_dev)) {
        pdl_trigger();
        return;
    }
    const std::int32_t pos  = (pos0_dev ? *pdl_coherent(pos0_dev) : pos0_host) + t;
    const std::int32_t slot = pos & kRingMask;

    const __nv_bfloat16* row =
        pdl_coherent(kv_raw) + static_cast<std::size_t>(t) * (2 * kKvDim);

    if (head >= kKvHeads) {
        if (tid < 32) {
            const int vh    = head - kKvHeads;
            const auto* src = reinterpret_cast<const uint2*>(row + kKvDim + vh * kD);
            auto* dst =
                reinterpret_cast<uint2*>(v_ring + static_cast<std::size_t>(slot) * kKvDim + vh * kD);
            dst[tid] = src[tid];
        }
        pdl_trigger();
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kD;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    const float ss           = warp_reduce_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kD)) + eps);
    const float n0   = x0 * rstd * __bfloat162float(k_norm_w[tid]);
    const float n1   = x1 * rstd * __bfloat162float(k_norm_w[tid + 64]);
    const float2 sc  = df_rope500k_sincos(pos, tid);

    __nv_bfloat16* dst = k_ring + static_cast<std::size_t>(slot) * kKvDim + head * kD;
    dst[tid]           = __float2bfloat16_rn(n0 * sc.y - n1 * sc.x);
    dst[tid + 64]      = __float2bfloat16_rn(n1 * sc.y + n0 * sc.x);
    pdl_trigger();
}

__global__ __launch_bounds__(64) void dflash_context_kv_write_all_kernel(
    const __nv_bfloat16* __restrict__ kv_raw_all, std::int32_t T_stride,
    DflashCtxRingLayerPtrs ptrs, const std::int32_t* __restrict__ pos0_dev,
    const std::int32_t* __restrict__ valid_count_dev, const std::int32_t* __restrict__ row_map_dev,
    std::int32_t pos0_host, float eps) {
    const int t     = static_cast<int>(blockIdx.x);
    const int head  = static_cast<int>(blockIdx.y); // 0..7 = K, 8..15 = V
    const int layer = static_cast<int>(blockIdx.z); // 0..4
    const int tid   = static_cast<int>(threadIdx.x);

    pdl_wait();
    if (valid_count_dev != nullptr && t >= *pdl_coherent(valid_count_dev)) {
        pdl_trigger();
        return;
    }
    const std::int32_t pos  = (pos0_dev ? *pdl_coherent(pos0_dev) : pos0_host) + t;
    const std::int32_t slot = pos & kRingMask;
    const std::int32_t src_t = row_map_dev ? pdl_coherent(row_map_dev)[t] : t;

    const std::size_t layer_elems = static_cast<std::size_t>(T_stride) * (2 * kKvDim);
    const __nv_bfloat16* row =
        pdl_coherent(kv_raw_all) + static_cast<std::size_t>(layer) * layer_elems +
        static_cast<std::size_t>(src_t) * (2 * kKvDim);

    if (head >= kKvHeads) {
        if (tid < 32) {
            const int vh    = head - kKvHeads;
            const auto* src = reinterpret_cast<const uint2*>(row + kKvDim + vh * kD);
            auto* dst = reinterpret_cast<uint2*>(
                ptrs.v_ring[layer] + static_cast<std::size_t>(slot) * kKvDim + vh * kD);
            dst[tid] = src[tid];
        }
        pdl_trigger();
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kD;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    const float ss           = warp_reduce_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const __nv_bfloat16* knw = ptrs.k_norm_w[layer];
    const float rstd         = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kD)) + eps);
    const float n0           = x0 * rstd * __bfloat162float(knw[tid]);
    const float n1           = x1 * rstd * __bfloat162float(knw[tid + 64]);
    const float2 sc          = df_rope500k_sincos(pos, tid);

    __nv_bfloat16* dst = ptrs.k_ring[layer] + static_cast<std::size_t>(slot) * kKvDim + head * kD;
    dst[tid]           = __float2bfloat16_rn(n0 * sc.y - n1 * sc.x);
    dst[tid + 64]      = __float2bfloat16_rn(n1 * sc.y + n0 * sc.x);
    pdl_trigger();
}

// ------------------------------------------------------------------ 2. Small-B BF16 MMA Linear
// Y[B, N] = X[B, 6656] * W[N, 6656]^T for B <= 16, N % 16 == 0 (N = 1664 or 256).
// 4 warps/CTA, 16 output rows/CTA, double-buffered L2::evict_first streaming weight loads overlapped
// ahead of pdl_wait() with mma_bf16 over K=6656.
template <bool OutFp32, int kWarps = 12, int kMinBlk = 2>
__global__ __launch_bounds__(kWarps * 32, kMinBlk) void dflash_bf16_linear_small_b_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, std::int32_t B,
    std::int32_t N, __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32) {
    __shared__ float red[kWarps][8][32];

    const int tile = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int row0 = tile * 16 + g;
    if (tile * 16 >= N) return;

    const __nv_bfloat16* wrow0 = w + static_cast<std::size_t>(row0) * kH;
    const __nv_bfloat16* wrow1 = w + static_cast<std::size_t>(row0 + 8) * kH;
    const std::uint64_t pol    = l2::policy<l2::Evict::first>();

    // Issue the first weight loads BEFORE pdl_wait() so DRAM fetch overlaps the preceding kernel!
    constexpr int kChunks = kH / 32; // 208
    const int c0          = 4 * warp + t;
    uint4 nxt_wa          = (c0 < kChunks) ? l2::ld_stream<l2::Evict::first>(wrow0 + (c0 << 5), pol) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nxt_wb          = (c0 < kChunks) ? l2::ld_stream<l2::Evict::first>(wrow1 + (c0 << 5), pol) : make_uint4(0u, 0u, 0u, 0u);

    pdl_wait();
    const __nv_bfloat16* xc    = pdl_coherent(x);
    const __nv_bfloat16* xrow0 = (g < B) ? (xc + static_cast<std::size_t>(g) * kH) : nullptr;
    const __nv_bfloat16* xrow1 =
        (g + 8 < B) ? (xc + static_cast<std::size_t>(g + 8) * kH) : nullptr;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int c = c0; c < kChunks; c += 4 * kWarps) {
        const uint4* wp0 = reinterpret_cast<const uint4*>(wrow0 + (c << 5));
        const uint4* wp1 = reinterpret_cast<const uint4*>(wrow1 + (c << 5));
        const uint4* xp0 = xrow0 ? reinterpret_cast<const uint4*>(xrow0 + (c << 5)) : nullptr;
        const uint4* xp1 = xrow1 ? reinterpret_cast<const uint4*>(xrow1 + (c << 5)) : nullptr;
        const int nc     = c + 4 * kWarps;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 wa = nxt_wa;
            const uint4 wb = nxt_wb;
            if (v < 3) {
                nxt_wa = l2::ld_stream<l2::Evict::first>(wp0 + (v + 1), pol);
                nxt_wb = l2::ld_stream<l2::Evict::first>(wp1 + (v + 1), pol);
            } else if (nc < kChunks) {
                nxt_wa = l2::ld_stream<l2::Evict::first>(wrow0 + (nc << 5), pol);
                nxt_wb = l2::ld_stream<l2::Evict::first>(wrow1 + (nc << 5), pol);
            }
            const uint4 x0 = xp0 ? xp0[v] : make_uint4(0u, 0u, 0u, 0u);
            mma_bf16(d0[0], d0[1], d0[2], d0[3], wa.x, wb.x, wa.y, wb.y, x0.x, x0.y);
            mma_bf16(d0[0], d0[1], d0[2], d0[3], wa.z, wb.z, wa.w, wb.w, x0.z, x0.w);
            if (B > 8) {
                const uint4 x1 = xp1 ? xp1[v] : make_uint4(0u, 0u, 0u, 0u);
                mma_bf16(d1[0], d1[1], d1[2], d1[3], wa.x, wb.x, wa.y, wb.y, x1.x, x1.y);
                mma_bf16(d1[0], d1[1], d1[2], d1[3], wa.z, wb.z, wa.w, wb.w, x1.z, x1.w);
            }
        }
    }

    red[warp][0][lane] = d0[0];
    red[warp][1][lane] = d0[1];
    red[warp][2][lane] = d0[2];
    red[warp][3][lane] = d0[3];
    red[warp][4][lane] = d1[0];
    red[warp][5][lane] = d1[1];
    red[warp][6][lane] = d1[2];
    red[warp][7][lane] = d1[3];
    __syncthreads();
    pdl_trigger();

    if (warp != 0) return;

    auto write_batch = [&](int tok_base, int r_off) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) {
            s[0] += red[ww][r_off + 0][lane];
            s[1] += red[ww][r_off + 1][lane];
            s[2] += red[ww][r_off + 2][lane];
            s[3] += red[ww][r_off + 3][lane];
        }
        const int tok0 = tok_base + 2 * t;
        const int tok1 = tok0 + 1;
        if constexpr (OutFp32) {
            if (tok0 < B) {
                out_f32[static_cast<std::size_t>(tok0) * N + row0]     = s[0];
                out_f32[static_cast<std::size_t>(tok0) * N + row0 + 8] = s[2];
            }
            if (tok1 < B) {
                out_f32[static_cast<std::size_t>(tok1) * N + row0]     = s[1];
                out_f32[static_cast<std::size_t>(tok1) * N + row0 + 8] = s[3];
            }
        } else {
            if (tok0 < B) {
                out_bf16[static_cast<std::size_t>(tok0) * N + row0]     = __float2bfloat16_rn(s[0]);
                out_bf16[static_cast<std::size_t>(tok0) * N + row0 + 8] = __float2bfloat16_rn(s[2]);
            }
            if (tok1 < B) {
                out_bf16[static_cast<std::size_t>(tok1) * N + row0]     = __float2bfloat16_rn(s[1]);
                out_bf16[static_cast<std::size_t>(tok1) * N + row0 + 8] = __float2bfloat16_rn(s[3]);
            }
        }
    };
    write_batch(0, 0);
    if (B > 8) write_batch(8, 4);
}

// ------------------------------------------------------------------ 3. Grouped 2-Tap Convolutions
// 416 threads = 13 warps -> 1 group of 16 channels per thread!
__global__ __launch_bounds__(kGroups) void dflash_conv_prepare_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ y_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int g   = static_cast<int>(threadIdx.x); // 0..415 (group index, owns channels 16*g..16*g+15)
    const int off = g * 16;

    float b0[16], b1[16];
    load16_bf16(base_kernel + 0 * kH + off, b0);
    load16_bf16(base_kernel + 1 * kH + off, b1);

    pdl_wait();
    const __nv_bfloat16* xc   = pdl_coherent(x);
    const __nv_bfloat16* prjc = pdl_coherent(proj_out) + static_cast<std::size_t>(t) * kConvOut;
    const float d0            = __bfloat162float(prjc[0 * kGroups + g]);
    const float d1            = __bfloat162float(prjc[1 * kGroups + g]);

    float x0[16];
    load16_bf16(xc + static_cast<std::size_t>(t) * kH + off, x0);
    float x1[16];
    if (t >= 1) { load16_bf16(xc + static_cast<std::size_t>(t - 1) * kH + off, x1); }

    float out[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float acc = (b0[i] + d0) * x0[i];
        if (t >= 1) acc = fmaf(b1[i] + d1, x1[i], acc);
        out[i] = acc;
    }
    pdl_trigger();
    store16_bf16(out, y_out + static_cast<std::size_t>(t) * kH + off);
}

__global__ __launch_bounds__(kGroups) void dflash_conv_finish_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ norm_w, std::int32_t norm_start_row, float eps,
    __nv_bfloat16* __restrict__ norm_out) {
    __shared__ float smem[kWarps416];
    const int t   = static_cast<int>(blockIdx.x);
    const int g   = static_cast<int>(threadIdx.x); // 0..415
    const int off = g * 16;

    // side = 1: base_kernel[1, 0..1, off..off+15]
    float b0[16], b1[16];
    load16_bf16(base_kernel + 2 * kH + off, b0);
    load16_bf16(base_kernel + 3 * kH + off, b1);
    float nw[16];
    if (t >= norm_start_row && norm_w != nullptr) { load16_bf16(norm_w + off, nw); }

    pdl_wait();
    const __nv_bfloat16* sc   = pdl_coherent(sub_out);
    const __nv_bfloat16* prjc = pdl_coherent(proj_out) + static_cast<std::size_t>(t) * kConvOut;
    const float d0            = __bfloat162float(prjc[2 * kGroups + g]);
    const float d1            = __bfloat162float(prjc[3 * kGroups + g]);

    float s0[16];
    load16_bf16(sc + static_cast<std::size_t>(t) * kH + off, s0);
    float s1[16];
    if (t >= 1) { load16_bf16(sc + static_cast<std::size_t>(t - 1) * kH + off, s1); }

    float res[16];
    __nv_bfloat16* rptr = residual_inout + static_cast<std::size_t>(t) * kH + off;
    load16_bf16(rptr, res);

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float c = (b0[i] + d0) * s0[i];
        if (t >= 1) c = fmaf(b1[i] + d1, s1[i], c);
        const float cb = __bfloat162float(__float2bfloat16_rn(c));
        const float rv = __bfloat162float(__float2bfloat16_rn(res[i] + cb));
        res[i]         = rv;
        ss             = fmaf(rv, rv, ss);
    }
    store16_bf16(res, rptr);

    if (t >= norm_start_row && norm_out != nullptr) {
        const float rstd = rsqrtf(block_sum_416(ss, smem) * (1.0f / float(kH)) + eps);
#pragma unroll
        for (int i = 0; i < 16; ++i) res[i] = res[i] * rstd * nw[i];
        pdl_trigger();
        store16_bf16(res, norm_out + static_cast<std::size_t>(t - norm_start_row) * kH + off);
    } else {
        pdl_trigger();
    }
}

// ------------------------------------------------------------------ 4. Block QK-norm + RoPE + V split
__global__ __launch_bounds__(64) void dflash_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, const std::int32_t* __restrict__ frontier_dev,
    float eps, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y); // 0..31 Q, 32..39 K, 40..47 V
    const int tid  = static_cast<int>(threadIdx.x);

    pdl_wait();
    const __nv_bfloat16* row = pdl_coherent(qkv) + static_cast<std::size_t>(t) * kQkvDim;
    if (head >= kQHeads + kKvHeads) {
        if (tid < 32) {
            const int vh    = head - (kQHeads + kKvHeads);
            const auto* src = reinterpret_cast<const uint2*>(row + kQDim + kKvDim + vh * kD);
            auto* dst       = reinterpret_cast<uint2*>(v_out + static_cast<std::size_t>(t) * kKvDim +
                                                 vh * kD);
            dst[tid]        = src[tid];
        }
        pdl_trigger();
        return;
    }

    __shared__ float warp_ss[2];
    const bool is_q = (head < kQHeads);
    const __nv_bfloat16* src =
        is_q ? (row + head * kD) : (row + kQDim + (head - kQHeads) * kD);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    const float x0   = __bfloat162float(src[tid]);
    const float x1   = __bfloat162float(src[tid + 64]);
    const float ss   = warp_reduce_sum(x0 * x0 + x1 * x1);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kD)) + eps);

    const float n0   = x0 * rstd * __bfloat162float(nw[tid]);
    const float n1   = x1 * rstd * __bfloat162float(nw[tid + 64]);
    const std::int32_t pos = *pdl_coherent(frontier_dev) + t;
    const float2 sc        = df_rope500k_sincos(pos, tid);

    __nv_bfloat16* dst = is_q ? (q_out + static_cast<std::size_t>(t) * kQDim + head * kD)
                              : (k_out + static_cast<std::size_t>(t) * kKvDim + (head - kQHeads) * kD);
    dst[tid]           = __float2bfloat16_rn(n0 * sc.y - n1 * sc.x);
    dst[tid + 64]      = __float2bfloat16_rn(n1 * sc.y + n0 * sc.x);
    pdl_trigger();
}

// ------------------------------------------------------------------ 5. DFlash-2 SWA GQA-4 Tensor Core MMA Attention
__device__ __forceinline__ int df_swz256b(int row, int seg16) {
    return row * 256 + ((seg16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ std::uint32_t df_pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

// Grid: (splits, 8 kv_heads) = 128 CTAs, Block: 128 threads (4 warps = 4 Q heads per KV head).
// Each warp handles 1 Q-head x ALL B <= 16 block tokens as the 16 M-rows of m16n8k16 BF16 MMA!
// All 4 Q-heads x 16 tokens (= 64 queries) share ONE cooperative cp.async load of sK[32][128] +
// sV[32][128], cutting KV ring reads 16x vs scalar per-token attention.
template <bool IsCausal>
__global__ __launch_bounds__(128, 3) void dflash_swa_mma_split_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_block,
    const __nv_bfloat16* __restrict__ v_block, const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring, const std::int32_t* __restrict__ frontier_dev,
    std::int32_t B, std::int32_t splits, float* __restrict__ split_ws) {
    constexpr int kBN = 32;
    __shared__ __align__(128) unsigned char smem[2 * kBN * kD * sizeof(__nv_bfloat16)]; // 16 KB
    unsigned char* sK = smem;
    unsigned char* sV = smem + kBN * kD * sizeof(__nv_bfloat16);

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5; // 0..3 = local Q head within GQA-4 group
    const int lane    = tid & 31;
    const int g       = lane >> 2; // 0..7 -> block token t0 = g, t1 = g + 8
    const int tc      = lane & 3;  // 0..3
    const int qh      = kv_head * kGqa + warp;

    const int t0 = g;
    const int t1 = g + 8;

    pdl_wait();
    const std::int32_t frontier = *pdl_coherent(frontier_dev);
    const std::int32_t cta_beg  = max(0, frontier - (dims::kDflashSlidingWindow - 1));
    const std::int32_t cta_end  = frontier + B;
    const std::int32_t total    = cta_end - cta_beg;
    const std::int32_t chunk    = (total + splits - 1) / splits;
    const std::int32_t s_beg    = cta_beg + split * chunk;
    const std::int32_t s_end    = min(cta_end, s_beg + chunk);

    if (s_beg >= s_end) {
        if (tc == 0) {
            if (t0 < B) {
                float* d0 = split_ws +
                            static_cast<std::size_t>((t0 * kQHeads + qh) * splits + split) *
                                kDfAttnSplitStride;
                d0[kD]     = -CUDART_INF_F;
                d0[kD + 1] = 0.0f;
            }
            if (t1 < B) {
                float* d1 = split_ws +
                            static_cast<std::size_t>((t1 * kQHeads + qh) * splits + split) *
                                kDfAttnSplitStride;
                d1[kD]     = -CUDART_INF_F;
                d1[kD + 1] = 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    // 1. Stage Q[4 warps][16 tokens][128] into the 16 KB SMEM, then load into warp registers.
    const __nv_bfloat16* qc = pdl_coherent(q);
    unsigned char* my_sq    = smem + warp * (16 * kD * sizeof(__nv_bfloat16));
    for (int idx = lane; idx < 16 * 16; idx += 32) {
        const int tok = idx >> 4;
        const int seg = idx & 15;
        uint4 qv      = make_uint4(0u, 0u, 0u, 0u);
        if (tok < B) {
            qv = reinterpret_cast<const uint4*>(qc + static_cast<std::size_t>(tok) * kQDim +
                                                qh * kD)[seg];
        }
        *reinterpret_cast<uint4*>(my_sq + df_swz256b(tok, seg)) = qv;
    }
    __syncwarp();

    unsigned q_frag[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int r   = lane & 15; // token 0..15
        const int seg = kk * 2 + (lane >> 4);
        ldmatrix_x4(q_frag[kk][0], q_frag[kk][1], q_frag[kk][2], q_frag[kk][3],
                    smem_addr(my_sq + df_swz256b(r, seg)));
    }
    __syncthreads();

    // 2. Per-token exact SWA-2048 window + causal/bidirectional bounds.
    const std::int32_t p_q0   = frontier + t0;
    const std::int32_t p_q1   = frontier + t1;
    const std::int32_t k_min0 = max(0, p_q0 - (dims::kDflashSlidingWindow - 1));
    const std::int32_t k_min1 = max(0, p_q1 - (dims::kDflashSlidingWindow - 1));
    const std::int32_t k_max0 = IsCausal ? (p_q0 + 1) : (frontier + B);
    const std::int32_t k_max1 = IsCausal ? (p_q1 + 1) : (frontier + B);

    const __nv_bfloat16* kb_c = pdl_coherent(k_block);
    const __nv_bfloat16* vb_c = pdl_coherent(v_block);
    const __nv_bfloat16* kr_c = pdl_coherent(k_ring);
    const __nv_bfloat16* vr_c = pdl_coherent(v_ring);
    const std::uint64_t pol_r = l2::policy<l2::Evict::first>();
    const std::uint64_t pol_b = l2::policy<l2::Evict::normal>();

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    float O[16][4] = {};

    const int load_row_off = tid >> 4; // 0..7
    const int load_seg16   = tid & 15; // 0..15

    for (std::int32_t kb = s_beg; kb < s_end; kb += kBN) {
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j          = pass * 8 + load_row_off;
            const std::int32_t kp = kb + j;
            void* dst_k          = sK + df_swz256b(j, load_seg16);
            void* dst_v          = sV + df_swz256b(j, load_seg16);
            if (kp < s_end) {
                if (kp < frontier) {
                    const std::int32_t slot = kp & kRingMask;
                    const std::size_t off =
                        static_cast<std::size_t>(slot) * kKvDim + kv_head * kD + load_seg16 * 8;
                    l2::cp_async16<l2::Evict::first>(dst_k, kr_c + off, pol_r);
                    l2::cp_async16<l2::Evict::first>(dst_v, vr_c + off, pol_r);
                } else {
                    const std::int32_t bt = kp - frontier;
                    const std::size_t off =
                        static_cast<std::size_t>(bt) * kKvDim + kv_head * kD + load_seg16 * 8;
                    l2::cp_async16<l2::Evict::normal>(dst_k, kb_c + off, pol_b);
                    l2::cp_async16<l2::Evict::normal>(dst_v, vb_c + off, pol_b);
                }
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        // QK^T: [16 tokens, 128] x [32 keys, 128]^T -> S[4][4]
        float S[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr   = nt * 8 + (lane & 7);
                const int kseg = kk * 2 + ((lane >> 3) & 1);
                unsigned kb0, kb1;
                ldmatrix_x2(kb0, kb1, smem_addr(sK + df_swz256b(kr, kseg)));
                mma_bf16(S[nt][0], S[nt][1], S[nt][2], S[nt][3], q_frag[kk][0], q_frag[kk][1],
                         q_frag[kk][2], q_frag[kk][3], kb0, kb1);
            }
        }

        float rm0 = m0, rm1 = m1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const std::int32_t kp0 = kb + nt * 8 + tc * 2;
            const std::int32_t kp1 = kp0 + 1;
            const bool v00         = (t0 < B) && (kp0 < s_end) && (kp0 >= k_min0) && (kp0 < k_max0);
            const bool v01         = (t0 < B) && (kp1 < s_end) && (kp1 >= k_min0) && (kp1 < k_max0);
            const bool v10         = (t1 < B) && (kp0 < s_end) && (kp0 >= k_min1) && (kp0 < k_max1);
            const bool v11         = (t1 < B) && (kp1 < s_end) && (kp1 >= k_min1) && (kp1 < k_max1);
            S[nt][0]               = v00 ? (S[nt][0] * kAttnScale) : -CUDART_INF_F;
            S[nt][1]               = v01 ? (S[nt][1] * kAttnScale) : -CUDART_INF_F;
            S[nt][2]               = v10 ? (S[nt][2] * kAttnScale) : -CUDART_INF_F;
            S[nt][3]               = v11 ? (S[nt][3] * kAttnScale) : -CUDART_INF_F;
            rm0                    = fmaxf(rm0, fmaxf(S[nt][0], S[nt][1]));
            rm1                    = fmaxf(rm1, fmaxf(S[nt][2], S[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));

        const float alpha0 = (m0 > -1e30f) ? __expf(m0 - rm0) : 0.0f;
        const float alpha1 = (m1 > -1e30f) ? __expf(m1 - rm1) : 0.0f;
        m0                 = rm0;
        m1                 = rm1;
        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            O[dn][0] *= alpha0;
            O[dn][1] *= alpha0;
            O[dn][2] *= alpha1;
            O[dn][3] *= alpha1;
        }

        float rl0 = 0.0f, rl1 = 0.0f;
        unsigned p_frag[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = (S[nt][0] > -1e30f) ? __expf(S[nt][0] - m0) : 0.0f;
            const float p1 = (S[nt][1] > -1e30f) ? __expf(S[nt][1] - m0) : 0.0f;
            const float p2 = (S[nt][2] > -1e30f) ? __expf(S[nt][2] - m1) : 0.0f;
            const float p3 = (S[nt][3] > -1e30f) ? __expf(S[nt][3] - m1) : 0.0f;
            rl0 += p0 + p1;
            rl1 += p2 + p3;
            const int kk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[kk][0] = df_pack_bf16x2_rn(p0, p1);
                p_frag[kk][1] = df_pack_bf16x2_rn(p2, p3);
            } else {
                p_frag[kk][2] = df_pack_bf16x2_rn(p0, p1);
                p_frag[kk][3] = df_pack_bf16x2_rn(p2, p3);
            }
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        l0 += rl0;
        l1 += rl1;

        // PV: [16 tokens, 32 keys] x [32 keys, 128] -> O[16][4]
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int vr = kk * 16 + (lane & 15);
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                unsigned vb0, vb1;
                ldmatrix_x2_t(vb0, vb1, smem_addr(sV + df_swz256b(vr, dn)));
                mma_bf16(O[dn][0], O[dn][1], O[dn][2], O[dn][3], p_frag[kk][0], p_frag[kk][1],
                         p_frag[kk][2], p_frag[kk][3], vb0, vb1);
            }
        }
        __syncthreads();
    }

    pdl_trigger();
    if (t0 < B) {
        float* d0 = split_ws +
                    static_cast<std::size_t>((t0 * kQHeads + qh) * splits + split) *
                        kDfAttnSplitStride;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int c0 = dn * 8 + tc * 2;
            d0[c0]       = O[dn][0];
            d0[c0 + 1]   = O[dn][1];
        }
        if (tc == 0) {
            d0[kD]     = m0;
            d0[kD + 1] = l0;
        }
    }
    if (t1 < B) {
        float* d1 = split_ws +
                    static_cast<std::size_t>((t1 * kQHeads + qh) * splits + split) *
                        kDfAttnSplitStride;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int c0 = dn * 8 + tc * 2;
            d1[c0]       = O[dn][2];
            d1[c0 + 1]   = O[dn][3];
        }
        if (tc == 0) {
            d1[kD]     = m1;
            d1[kD + 1] = l1;
        }
    }
}

__global__ __launch_bounds__(128, 8) void dflash_swa_merge_kernel(
    const float* __restrict__ split_ws, std::int32_t splits,
    __nv_bfloat16* __restrict__ attn_out) {
    const int qh = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    const int d  = static_cast<int>(threadIdx.x);
    pdl_wait();
    const float* base = pdl_coherent(split_ws) +
                        static_cast<std::size_t>(t * kQHeads + qh) * splits * kDfAttnSplitStride;
    float m_max = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) {
        if (base[s * kDfAttnSplitStride + kD + 1] > 0.0f) {
            m_max = fmaxf(m_max, base[s * kDfAttnSplitStride + kD]);
        }
    }
    float l_sum = 0.0f, o_sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ls = base[s * kDfAttnSplitStride + kD + 1];
        if (ls > 0.0f) {
            const float w = __expf(base[s * kDfAttnSplitStride + kD] - m_max);
            l_sum         = fmaf(ls, w, l_sum);
            o_sum         = fmaf(base[s * kDfAttnSplitStride + d], w, o_sum);
        }
    }
    pdl_trigger();
    attn_out[static_cast<std::size_t>(t) * kQDim + qh * kD + d] =
        __float2bfloat16_rn(l_sum > 0.0f ? (o_sum / l_sum) : 0.0f);
}

// ------------------------------------------------------------------ 6. Exact 2-Stage Top-16
__device__ __forceinline__ unsigned long long warp_insert_top16(unsigned long long top16,
                                                                unsigned long long k_new,
                                                                int lane) {
    const unsigned gt_mask           = __ballot_sync(0xffffffffu, lane < 16 && top16 > k_new);
    const int pos                    = __popc(gt_mask);
    const unsigned long long shifted = __shfl_up_sync(0xffffffffu, top16, 1);
    return (lane < pos) ? top16 : ((lane == pos) ? k_new : shifted);
}

__device__ __forceinline__ unsigned long long warp_merge_top16(unsigned long long top16,
                                                               unsigned long long in_key,
                                                               int lane) {
    unsigned long long thresh = __shfl_sync(0xffffffffu, top16, 15);
    unsigned int mask         = __ballot_sync(0xffffffffu, in_key > thresh);
    while (mask != 0u) {
        const int src                  = __ffs(mask) - 1;
        mask                          &= mask - 1u;
        const unsigned long long k_new = __shfl_sync(0xffffffffu, in_key, src);
        if (k_new > thresh) {
            top16  = warp_insert_top16(top16, k_new, lane);
            thresh = __shfl_sync(0xffffffffu, top16, 15);
        }
    }
    return top16;
}

__global__ __launch_bounds__(256) void dflash_topk16_stage1_kernel(
    const float* __restrict__ logits, std::int32_t vocab, std::int32_t num_tiles,
    unsigned long long* __restrict__ tile_ws) {
    __shared__ unsigned long long warp_top[8][16];
    const int tile = static_cast<int>(blockIdx.x);
    const int row  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_len = (vocab + num_tiles - 1) / num_tiles;
    const int beg      = tile * tile_len;
    const int end      = min(vocab, beg + tile_len);

    pdl_wait();
    const float* rptr = pdl_coherent(logits) + static_cast<std::size_t>(row) * vocab;

    unsigned long long top16 = 0ull;
    float thresh_f           = -CUDART_INF_F;
    // Vectorized float4 fast path (4x fewer load instructions per row on 12.1 MB logits!).
    // All loops use warp-uniform bounds so __any_sync(0xffffffffu, ...) never diverges.
    const int vec_beg = (beg + 3) & ~3;
    const int vec_end = end & ~3;
    if (vec_beg > beg) {
        const int v   = beg + warp * 32 + lane;
        const bool in = (v < vec_beg);
        const float x = in ? rptr[v] : -CUDART_INF_F;
        if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
            const unsigned long long key = (in && x >= thresh_f) ? score_id_order_key(x, v) : 0ull;
            top16                        = warp_merge_top16(top16, key, lane);
            const unsigned long long tu  = __shfl_sync(0xffffffffu, top16, 15);
            thresh_f = (tu == 0ull) ? -CUDART_INF_F : score_from_order_key(tu);
        }
    }
    for (int chunk = vec_beg + warp * 128; chunk < vec_end; chunk += 1024) {
        const int v0  = chunk + lane * 4;
        const bool in = (v0 < vec_end);
        float4 xf     = make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
        if (in) { xf = *reinterpret_cast<const float4*>(rptr + v0); }
        const float mx4 = fmaxf(fmaxf(xf.x, xf.y), fmaxf(xf.z, xf.w));
        if (__any_sync(0xffffffffu, in && mx4 >= thresh_f)) {
            const float xs[4] = {xf.x, xf.y, xf.z, xf.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (__any_sync(0xffffffffu, in && xs[i] >= thresh_f)) {
                    const unsigned long long key =
                        (in && xs[i] >= thresh_f) ? score_id_order_key(xs[i], v0 + i) : 0ull;
                    top16                       = warp_merge_top16(top16, key, lane);
                    const unsigned long long tu = __shfl_sync(0xffffffffu, top16, 15);
                    thresh_f = (tu == 0ull) ? -CUDART_INF_F : score_from_order_key(tu);
                }
            }
        }
    }
    if (end > vec_end) {
        const int v   = vec_end + warp * 32 + lane;
        const bool in = (v < end);
        const float x = in ? rptr[v] : -CUDART_INF_F;
        if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
            const unsigned long long key = (in && x >= thresh_f) ? score_id_order_key(x, v) : 0ull;
            top16                        = warp_merge_top16(top16, key, lane);
            const unsigned long long tu  = __shfl_sync(0xffffffffu, top16, 15);
            thresh_f = (tu == 0ull) ? -CUDART_INF_F : score_from_order_key(tu);
        }
    }

    if (lane < 16) warp_top[warp][lane] = top16;
    __syncthreads();
    if (warp == 0) {
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? warp_top[w][lane] : 0ull;
            top16                         = warp_merge_top16(top16, cand, lane);
        }
        pdl_trigger();
        if (lane < 16) {
            tile_ws[(static_cast<std::size_t>(row) * num_tiles + tile) * kTopK + lane] = top16;
        }
    }
}

__global__ __launch_bounds__(256) void dflash_topk16_stage2_kernel(
    const unsigned long long* __restrict__ tile_ws, std::int32_t num_tiles, float output_mult,
    float softcap, float* __restrict__ out_vals, std::int32_t* __restrict__ out_ids) {
    __shared__ unsigned long long warp_top[8][16];
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const unsigned long long* base =
        pdl_coherent(tile_ws) + static_cast<std::size_t>(row) * num_tiles * kTopK;

    unsigned long long top16 = 0ull;
    for (int t = warp; t < num_tiles; t += 8) {
        const unsigned long long cand = (lane < 16) ? base[t * kTopK + lane] : 0ull;
        top16                         = warp_merge_top16(top16, cand, lane);
    }
    if (lane < 16) warp_top[warp][lane] = top16;
    __syncthreads();
    if (warp == 0) {
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? warp_top[w][lane] : 0ull;
            top16                         = warp_merge_top16(top16, cand, lane);
        }
        pdl_trigger();
        if (lane < 16) {
            float v = score_from_order_key(top16);
            if (output_mult != 1.0f) v *= output_mult;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            out_vals[static_cast<std::size_t>(row) * kTopK + lane] = v;
            out_ids[static_cast<std::size_t>(row) * kTopK + lane]  = id_from_order_key(top16);
        }
    }
}

// ------------------------------------------------------------------ 7. CandidateSelector Walk
// 1 CTA, 512 threads = 16 warps (1 warp per candidate c=0..15, 32 lanes x 8 rank dims = 256!).
// Issues ALL 16 cold successor-codebook DRAM row loads IN PARALLEL per slot (16x fewer serial DRAM
// round-trips and 16x fewer __syncthreads() barriers!).
__global__ __launch_bounds__(512) void dflash_select_candidates_kernel(
    const float* __restrict__ topk_vals, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ g_proj, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ config, std::int32_t slots,
    std::int32_t* __restrict__ drafts_out, DraftDistribution* __restrict__ dists_out,
    std::int32_t* __restrict__ tree_alts_out) {
    __shared__ float s_scores[kTopK];
    __shared__ std::int32_t s_prev_tok;
    __shared__ std::int32_t s_alt0;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15 = candidate c
    const int lane = tid & 31;                      // 0..31 -> rank dims [8*lane .. 8*lane+7]

    pdl_wait();
    const float* tv_c            = pdl_coherent(topk_vals);
    const std::int32_t* ti_c     = pdl_coherent(topk_ids);
    const float* gp_c            = pdl_coherent(g_proj);
    const std::int32_t frontier  = frontier_dev ? *pdl_coherent(frontier_dev) : 0;
    const std::uint32_t draw_seq = seq_dev ? *pdl_coherent(seq_dev) : 0u;

    if (tid == 0) { s_prev_tok = *pdl_coherent(anchor_dev); }
    __syncthreads();

    for (int s = 0; s < slots; ++s) {
        const std::int32_t prev      = s_prev_tok;
        const std::int32_t* slot_ids = ti_c + static_cast<std::size_t>(s) * kTopK;
        const float* slot_vals       = tv_c + static_cast<std::size_t>(s) * kTopK;
        const std::int32_t cid       = slot_ids[warp];

        // All 16 warps simultaneously fetch their candidate's successor codebook row + shared
        // predecessor row & g_proj vector (8 elements per lane = 256 dims per warp!).
        const uint4 b_raw = *reinterpret_cast<const uint4*>(
            succ_cb + static_cast<std::size_t>(cid) * kRank + lane * 8);
        const uint4 p_raw = *reinterpret_cast<const uint4*>(
            pred_cb + static_cast<std::size_t>(prev) * kRank + lane * 8);
        const float4 g0 = *reinterpret_cast<const float4*>(
            gp_c + static_cast<std::size_t>(s) * kRank + lane * 8);
        const float4 g1 = *reinterpret_cast<const float4*>(
            gp_c + static_cast<std::size_t>(s) * kRank + lane * 8 + 4);

        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
        const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&p_raw);
        const float2 bf0 = __bfloat1622float2(b2[0]), pf0 = __bfloat1622float2(p2[0]);
        const float2 bf1 = __bfloat1622float2(b2[1]), pf1 = __bfloat1622float2(p2[1]);
        const float2 bf2 = __bfloat1622float2(b2[2]), pf2 = __bfloat1622float2(p2[2]);
        const float2 bf3 = __bfloat1622float2(b2[3]), pf3 = __bfloat1622float2(p2[3]);

        float acc = (pf0.x * g0.x) * bf0.x;
        acc       = fmaf(pf0.y * g0.y, bf0.y, acc);
        acc       = fmaf(pf1.x * g0.z, bf1.x, acc);
        acc       = fmaf(pf1.y * g0.w, bf1.y, acc);
        acc       = fmaf(pf2.x * g1.x, bf2.x, acc);
        acc       = fmaf(pf2.y * g1.y, bf2.y, acc);
        acc       = fmaf(pf3.x * g1.z, bf3.x, acc);
        acc       = fmaf(pf3.y * g1.w, bf3.y, acc);

        const float dot = warp_reduce_sum(acc);
        if (lane == 0) { s_scores[warp] = slot_vals[warp] + dot; }
        __syncthreads();

        if (tid == 0) {
            const float temp = config->temperature;
            const bool greedy = !(temp > 0.0f);
            int chosen_c = 0;
            if (greedy) {
                int best_c = 0, sec_c = 1, thr_c = 2;
                float b0 = -CUDART_INF_F, b1 = -CUDART_INF_F, b2 = -CUDART_INF_F;
                for (int c = 0; c < kTopK; ++c) {
                    const float sc = s_scores[c];
                    if (sc > b0) {
                        b2 = b1; thr_c = sec_c;
                        b1 = b0; sec_c = best_c;
                        b0 = sc; best_c = c;
                    } else if (sc > b1) {
                        b2 = b1; thr_c = sec_c;
                        b1 = sc; sec_c = c;
                    } else if (sc > b2) {
                        b2 = sc; thr_c = c;
                    }
                }
                chosen_c = best_c;
                if (tree_alts_out != nullptr) {
                    if (s == 0) {
                        s_alt0           = slot_ids[sec_c];
                        tree_alts_out[0] = slot_ids[sec_c]; // alt0_2nd
                        tree_alts_out[2] = slot_ids[thr_c]; // alt0_3rd
                    } else if (s == 1) {
                        tree_alts_out[3] = slot_ids[sec_c]; // alt1_2nd
                    } else if (s == 2) {
                        tree_alts_out[4] = slot_ids[sec_c]; // alt2_2nd
                    }
                }
                if (dists_out != nullptr) { dists_out[s].n = 0; }
            } else {
                float probs[kTopK];
                const float u = sampling_uniform(config->seed, frontier + s + 1,
                                                 kSamplePurposeDraft, draw_seq);
                chosen_c = draft_shaped_sample<kTopK>(s_scores, temp, config->draft_temp_scale[s],
                                                      config->draft_cut[s], u, probs);
                if (dists_out != nullptr) {
                    dists_out[s].n = kTopK;
                    for (int c = 0; c < kTopK; ++c) {
                        dists_out[s].ids[c]   = slot_ids[c];
                        dists_out[s].probs[c] = probs[c];
                    }
                }
            }
            const std::int32_t picked = slot_ids[chosen_c];
            drafts_out[s]             = picked;
            s_prev_tok                = picked;
        }
        __syncthreads();

        // Reuse already-loaded succ_cb (b_raw) & g_proj (g0/g1) at slot 1 to score the best
        // continuation token after alt0_2nd (zero extra succ_cb or g_proj DRAM reads!).
        if (s == 1 && tree_alts_out != nullptr && !(config->temperature > 0.0f)) {
            const uint4 pa_raw = *reinterpret_cast<const uint4*>(
                pred_cb + static_cast<std::size_t>(s_alt0) * kRank + lane * 8);
            const auto* pa2  = reinterpret_cast<const __nv_bfloat162*>(&pa_raw);
            const float2 af0 = __bfloat1622float2(pa2[0]);
            const float2 af1 = __bfloat1622float2(pa2[1]);
            const float2 af2 = __bfloat1622float2(pa2[2]);
            const float2 af3 = __bfloat1622float2(pa2[3]);
            float aacc       = (af0.x * g0.x) * bf0.x;
            aacc             = fmaf(af0.y * g0.y, bf0.y, aacc);
            aacc             = fmaf(af1.x * g0.z, bf1.x, aacc);
            aacc             = fmaf(af1.y * g0.w, bf1.y, aacc);
            aacc             = fmaf(af2.x * g1.x, bf2.x, aacc);
            aacc             = fmaf(af2.y * g1.y, bf2.y, aacc);
            aacc             = fmaf(af3.x * g1.z, bf3.x, aacc);
            aacc             = fmaf(af3.y * g1.w, bf3.y, aacc);
            const float adot = warp_reduce_sum(aacc);
            if (lane == 0) { s_scores[warp] = slot_vals[warp] + adot; }
            __syncthreads();
            if (tid == 0) {
                int bc = 0;
                float bv = s_scores[0];
                for (int c = 1; c < kTopK; ++c) {
                    if (s_scores[c] > bv) { bv = s_scores[c]; bc = c; }
                }
                tree_alts_out[1] = slot_ids[bc]; // alt0_2nd_next
            }
            __syncthreads();
        }
    }
    pdl_trigger();
}

} // namespace

void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, float eps,
                             __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(unsigned(T), unsigned(2 * kKvHeads));
    CUDA_CHECK(pdl_launch(dflash_context_kv_write_kernel, grid, dim3(64), 0, stream, kv_raw,
                          k_norm_w, pos0_dev, valid_count_dev, pos0_host, eps, k_ring, v_ring));
}

void dflash_context_kv_write_all(const __nv_bfloat16* kv_raw_all, std::int32_t T_stride,
                                 const DflashCtxRingLayerPtrs& ptrs, const std::int32_t* pos0_dev,
                                 const std::int32_t* valid_count_dev,
                                 const std::int32_t* row_map_dev, std::int32_t T,
                                 std::int32_t pos0_host, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(unsigned(T), unsigned(2 * kKvHeads), unsigned(dims::kDflashLayers));
    CUDA_CHECK(pdl_launch(dflash_context_kv_write_all_kernel, grid, dim3(64), 0, stream, kv_raw_all,
                          T_stride, ptrs, pos0_dev, valid_count_dev, row_map_dev, pos0_host, eps));
}

void dflash_bf16_linear_small_b(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t B,
                                std::int32_t N, __nv_bfloat16* out_bf16, float* out_f32,
                                cudaStream_t stream) {
    if (B <= 0 || B > 16 || N <= 0 || (N % 16) != 0) {
        throw std::invalid_argument("dflash_bf16_linear_small_b: invalid B or N");
    }
    if (out_f32 != nullptr) {
        CUDA_CHECK(pdl_launch(dflash_bf16_linear_small_b_kernel<true, 12, 2>, dim3(unsigned(N / 16)),
                              dim3(384), 0, stream, x, w, B, N, nullptr, out_f32));
    } else {
        CUDA_CHECK(pdl_launch(dflash_bf16_linear_small_b_kernel<false, 12, 2>, dim3(unsigned(N / 16)),
                              dim3(384), 0, stream, x, w, B, N, out_bf16, nullptr));
    }
}

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream) {
    if (B <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_conv_prepare_kernel, dim3(unsigned(B)), dim3(kGroups), 0, stream,
                          x, proj_out, base_kernel, y_out));
}

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream) {
    if (B <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_conv_finish_add_rmsnorm_kernel, dim3(unsigned(B)), dim3(kGroups),
                          0, stream, sub_out, proj_out, base_kernel, residual_inout, norm_w,
                          norm_start_row, eps, norm_out));
}

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream) {
    if (B <= 0) return;
    const dim3 grid(unsigned(B), unsigned(kQHeads + 2 * kKvHeads));
    CUDA_CHECK(pdl_launch(dflash_qk_norm_rope_kernel, grid, dim3(64), 0, stream, qkv, q_norm_w,
                          k_norm_w, frontier_dev, eps, q_out, k_out, v_out));
}

void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream) {
    if (B <= 0) return;
    if (B > dims::kDflashBlockSize) {
        throw std::invalid_argument("dflash_swa_attention: B exceeds kDflashBlockSize (16)");
    }
    const std::int32_t splits = kDfAttnSplits;
    const dim3 split_grid{unsigned(splits), unsigned(kKvHeads)};
    if (is_causal) {
        CUDA_CHECK(pdl_launch(dflash_swa_mma_split_kernel<true>, split_grid, dim3(128), 0, stream, q,
                              k_block, v_block, k_ring, v_ring, frontier_dev, B, splits, split_ws));
    } else {
        CUDA_CHECK(pdl_launch(dflash_swa_mma_split_kernel<false>, split_grid, dim3(128), 0, stream,
                              q, k_block, v_block, k_ring, v_ring, frontier_dev, B, splits,
                              split_ws));
    }
    const dim3 merge_grid{unsigned(kQHeads), unsigned(B)};
    CUDA_CHECK(pdl_launch(dflash_swa_merge_kernel, merge_grid, dim3(128), 0, stream, split_ws,
                          splits, attn_out));
}

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   unsigned long long* tile_ws, float* out_vals, std::int32_t* out_ids,
                   cudaStream_t stream, float output_mult, float softcap) {
    if (rows <= 0) return;
    const dim3 s1_grid{unsigned(kDfTopkTiles), unsigned(rows)};
    CUDA_CHECK(pdl_launch(dflash_topk16_stage1_kernel, s1_grid, dim3(256), 0, stream, logits, vocab,
                          kDfTopkTiles, tile_ws));
    CUDA_CHECK(pdl_launch(dflash_topk16_stage2_kernel, dim3(unsigned(rows)), dim3(256), 0, stream,
                          tile_ws, kDfTopkTiles, output_mult, softcap, out_vals, out_ids));
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t* tree_alts_out) {
    if (slots <= 0 || slots > dims::kDflashDraftSlots) {
        throw std::invalid_argument("dflash_select_candidates: slots must be in [1, 15]");
    }
    CUDA_CHECK(pdl_launch(dflash_select_candidates_kernel, dim3(1), dim3(512), 0, stream,
                          topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev,
                          seq_dev, config, slots, drafts_out, dists_out, tree_alts_out));
}

} // namespace mengine::kernels
