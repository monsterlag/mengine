#include "kernels/vision/vision.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/nvfp4_codec.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace mengine::kernels {
namespace {

constexpr int kVisHidden    = dims::kVisionHidden;    // 1536
constexpr int kVisHeads     = dims::kVisionHeads;     // 16
constexpr int kVisHeadDim   = dims::kVisionHeadDim;   // 96
constexpr int kVisQkvDim    = dims::kVisionQkvDim;    // 4608
constexpr int kVisPosGrid   = dims::kVisionPosGrid;   // 32
constexpr int kVisOutHidden = dims::kVisionOutHidden; // 6144
constexpr int kTextHidden   = dims::kHidden;          // 6656

constexpr unsigned kFullWarpMask = 0xFFFFFFFFu;

static_assert(kVisHidden == 1536 && kVisHeads == 16 && kVisHeadDim == 96);
static_assert(kVisOutHidden == 6144 && kTextHidden == 6656);

void cublas_check(cublasStatus_t st, const char* op) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("vision cuBLASLt ") + op +
                                 " failed with status " + std::to_string(static_cast<int>(st)));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kFullWarpMask, v, offset);
    }
    return v;
}

__device__ __forceinline__ void mma_bf16(float& d0, float& d1, float& d2, float& d3,
                                         unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------------------------
// 1. MXFP8 (FP8 E4M3FN + block-32 E8M0 uint8 scale) -> BF16 dequantization.
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_dequant_mxfp8_to_bf16_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, std::int64_t total_vec8, std::int32_t k_vec8,
    std::int32_t k_blocks) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;

    const std::int64_t row = idx / k_vec8;
    const std::int32_t v8  = static_cast<std::int32_t>(idx - row * k_vec8);
    const std::int32_t blk = v8 >> 2; // 4 vec8 (32 elems) per E8M0 block

    const std::uint8_t e8m0 = scales[row * k_blocks + blk];
    const float sc =
        (e8m0 == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<std::uint32_t>(e8m0) << 23);

    const uint2 q = reinterpret_cast<const uint2*>(codes)[idx];
    const float4 f0 = float4_from_e4m3x4(q.x);
    const float4 f1 = float4_from_e4m3x4(q.y);

    uint4 packed;
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
    pairs[0]    = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    pairs[1]    = __floats2bfloat162_rn(f0.z * sc, f0.w * sc);
    pairs[2]    = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    pairs[3]    = __floats2bfloat162_rn(f1.z * sc, f1.w * sc);
    reinterpret_cast<uint4*>(out)[idx] = packed;
}

// ---------------------------------------------------------------------------------------------
// 2. Bilinear 32x32 position embedding add (align_corners=false, padding="zeros").
//    192 threads = 6 warps, 8 BF16 elements (uint4) per thread -> 1536 channels.
// ---------------------------------------------------------------------------------------------
constexpr int kLnThreads = kVisHidden / 8; // 192
constexpr int kLnWarps   = kLnThreads / 32; // 6

__global__ __launch_bounds__(kLnThreads) void vision_pos_embed_add_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ pos_embed,
    std::int32_t grid_h, std::int32_t grid_w, bool use_ij) {
    const std::int32_t idx = static_cast<std::int32_t>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);

    const std::int32_t h_axis = use_ij ? grid_h : grid_w;
    const std::int32_t w_axis = use_ij ? grid_w : grid_h;
    const std::int32_t row    = idx / w_axis;
    const std::int32_t col    = idx - row * w_axis;

    const float src_h  = (static_cast<float>(row) + 0.5f) * static_cast<float>(kVisPosGrid) /
                             static_cast<float>(h_axis) -
                         0.5f;
    const float fh     = floorf(src_h);
    const int raw_h0   = static_cast<int>(fh);
    const int raw_h1   = raw_h0 + 1;
    const int h0       = max(0, min(kVisPosGrid - 1, raw_h0));
    const int h1       = max(0, min(kVisPosGrid - 1, raw_h1));
    const float wh0 =
        (raw_h0 >= 0 && raw_h0 < kVisPosGrid) ? fmaxf(0.0f, 1.0f - fabsf(src_h - fh)) : 0.0f;
    const float wh1 = (raw_h1 >= 0 && raw_h1 < kVisPosGrid)
                          ? fmaxf(0.0f, 1.0f - fabsf(src_h - fh - 1.0f))
                          : 0.0f;

    const float src_w  = (static_cast<float>(col) + 0.5f) * static_cast<float>(kVisPosGrid) /
                             static_cast<float>(w_axis) -
                         0.5f;
    const float fw     = floorf(src_w);
    const int raw_w0   = static_cast<int>(fw);
    const int raw_w1   = raw_w0 + 1;
    const int w0       = max(0, min(kVisPosGrid - 1, raw_w0));
    const int w1       = max(0, min(kVisPosGrid - 1, raw_w1));
    const float ww0 =
        (raw_w0 >= 0 && raw_w0 < kVisPosGrid) ? fmaxf(0.0f, 1.0f - fabsf(src_w - fw)) : 0.0f;
    const float ww1 = (raw_w1 >= 0 && raw_w1 < kVisPosGrid)
                          ? fmaxf(0.0f, 1.0f - fabsf(src_w - fw - 1.0f))
                          : 0.0f;

    const float k00 = wh0 * ww0;
    const float k01 = wh0 * ww1;
    const float k10 = wh1 * ww0;
    const float k11 = wh1 * ww1;

    const int i00 = h0 * kVisPosGrid + w0;
    const int i01 = h0 * kVisPosGrid + w1;
    const int i10 = h1 * kVisPosGrid + w0;
    const int i11 = h1 * kVisPosGrid + w1;

    const auto* pos4 = reinterpret_cast<const uint4*>(pos_embed);
    const uint4 p00  = pos4[static_cast<std::int64_t>(i00) * kLnThreads + tid];
    const uint4 p01  = pos4[static_cast<std::int64_t>(i01) * kLnThreads + tid];
    const uint4 p10  = pos4[static_cast<std::int64_t>(i10) * kLnThreads + tid];
    const uint4 p11  = pos4[static_cast<std::int64_t>(i11) * kLnThreads + tid];

    auto* x4       = reinterpret_cast<uint4*>(x);
    uint4 cur      = x4[static_cast<std::int64_t>(idx) * kLnThreads + tid];
    auto* cur_p    = reinterpret_cast<__nv_bfloat162*>(&cur);
    const auto* a0 = reinterpret_cast<const __nv_bfloat162*>(&p00);
    const auto* a1 = reinterpret_cast<const __nv_bfloat162*>(&p01);
    const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&p10);
    const auto* a3 = reinterpret_cast<const __nv_bfloat162*>(&p11);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f00 = __bfloat1622float2(a0[i]);
        const float2 f01 = __bfloat1622float2(a1[i]);
        const float2 f10 = __bfloat1622float2(a2[i]);
        const float2 f11 = __bfloat1622float2(a3[i]);
        const float px   = k00 * f00.x + k01 * f01.x + k10 * f10.x + k11 * f11.x;
        const float py   = k00 * f00.y + k01 * f01.y + k10 * f10.y + k11 * f11.y;
        const float2 pb  = __bfloat1622float2(__floats2bfloat162_rn(px, py));
        const float2 cx  = __bfloat1622float2(cur_p[i]);
        cur_p[i]         = __floats2bfloat162_rn(cx.x + pb.x, cx.y + pb.y);
    }
    x4[static_cast<std::int64_t>(idx) * kLnThreads + tid] = cur;
}

// ---------------------------------------------------------------------------------------------
// 3. LayerNorm (H=1536, eps=1e-5, exact two-pass variance in registers) + fused residual add.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float block_sum_6w(float v, float* smem) {
    v = warp_sum(v);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < kLnWarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(kFullWarpMask, tot, off);
    return __shfl_sync(kFullWarpMask, tot, 0);
}

__global__ __launch_bounds__(kLnThreads) void vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out) {
    __shared__ float smem[kLnWarps];
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);

    const uint4 xv = reinterpret_cast<const uint4*>(x)[row * kLnThreads + tid];
    const uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const uint4 bv = reinterpret_cast<const uint4*>(bias)[tid];

    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float v[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(xp[i]);
        v[2 * i + 0]   = f.x;
        v[2 * i + 1]   = f.y;
        sum += f.x + f.y;
    }
    const float mean = block_sum_6w(sum, smem) * (1.0f / static_cast<float>(kVisHidden));

    float var_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = v[i] - mean;
        var_sum       = fmaf(d, d, var_sum);
    }
    const float rstd = rsqrtf(block_sum_6w(var_sum, smem) * (1.0f / static_cast<float>(kVisHidden)) +
                              dims::kVisionLayerNormEps);

    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 ov;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wp[i]);
        const float2 bf = __bfloat1622float2(bp[i]);
        op[i]           = __floats2bfloat162_rn((v[2 * i + 0] - mean) * rstd * wf.x + bf.x,
                                                (v[2 * i + 1] - mean) * rstd * wf.y + bf.y);
    }
    reinterpret_cast<uint4*>(out)[row * kLnThreads + tid] = ov;
}

__global__ __launch_bounds__(kLnThreads) void vision_residual_add_layernorm_kernel(
    __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ delta_bias, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ norm_b, __nv_bfloat16* __restrict__ norm_out) {
    __shared__ float smem[kLnWarps];
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);

    auto* res4     = reinterpret_cast<uint4*>(residual);
    const uint4 rv = res4[row * kLnThreads + tid];
    const uint4 dv = reinterpret_cast<const uint4*>(delta)[row * kLnThreads + tid];
    uint4 dbv{};
    if (delta_bias != nullptr) dbv = reinterpret_cast<const uint4*>(delta_bias)[tid];

    const auto* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const auto* dp  = reinterpret_cast<const __nv_bfloat162*>(&dv);
    const auto* dbp = reinterpret_cast<const __nv_bfloat162*>(&dbv);

    uint4 new_rv;
    auto* nrp = reinterpret_cast<__nv_bfloat162*>(&new_rv);
    float v[8];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(rp[i]);
        float2 df       = __bfloat1622float2(dp[i]);
        if (delta_bias != nullptr) {
            const float2 dbf = __bfloat1622float2(dbp[i]);
            df               = __bfloat1622float2(__floats2bfloat162_rn(df.x + dbf.x, df.y + dbf.y));
        }
        const __nv_bfloat162 r_bf = __floats2bfloat162_rn(rf.x + df.x, rf.y + df.y);
        nrp[i]                    = r_bf;
        const float2 f            = __bfloat1622float2(r_bf);
        v[2 * i + 0]              = f.x;
        v[2 * i + 1]              = f.y;
        sum += f.x + f.y;
    }
    res4[row * kLnThreads + tid] = new_rv;

    const float mean = block_sum_6w(sum, smem) * (1.0f / static_cast<float>(kVisHidden));

    float var_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = v[i] - mean;
        var_sum       = fmaf(d, d, var_sum);
    }
    const float rstd = rsqrtf(block_sum_6w(var_sum, smem) * (1.0f / static_cast<float>(kVisHidden)) +
                              dims::kVisionLayerNormEps);

    const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[tid];
    const uint4 bv = reinterpret_cast<const uint4*>(norm_b)[tid];
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);

    uint4 ov;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wp[i]);
        const float2 bf = __bfloat1622float2(bp[i]);
        op[i]           = __floats2bfloat162_rn((v[2 * i + 0] - mean) * rstd * wf.x + bf.x,
                                                (v[2 * i + 1] - mean) * rstd * wf.y + bf.y);
    }
    reinterpret_cast<uint4*>(norm_out)[row * kLnThreads + tid] = ov;
}

__global__ __launch_bounds__(kLnThreads) void vision_gather_rows_1536_kernel(
    const __nv_bfloat16* __restrict__ src, const std::int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst) {
    const std::int64_t out_row = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t in_row  = static_cast<std::int64_t>(indices[out_row]);
    const int tid              = static_cast<int>(threadIdx.x);
    reinterpret_cast<uint4*>(dst)[out_row * kLnThreads + tid] =
        reinterpret_cast<const uint4*>(src)[in_row * kLnThreads + tid];
}

// ---------------------------------------------------------------------------------------------
// 4. QKV split + 2D axial NeoX RoPE (head_dim=96, 24 freqs per axis, 1-indexed flipped coords).
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_qkv_rope_split_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qkv_bias,
    const std::int32_t* __restrict__ pos_xy, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, std::int32_t N) {
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);

    const float pos_x = static_cast<float>(pos_xy[static_cast<std::int64_t>(tok) * 2 + 0]);
    const float pos_y = static_cast<float>(pos_xy[static_cast<std::int64_t>(tok) * 2 + 1]);

    const __nv_bfloat16* row = qkv + static_cast<std::int64_t>(tok) * kVisQkvDim;
    constexpr int kHalf      = kVisHeadDim / 2; // 48
    constexpr int kQuarter   = kVisHeadDim / 4; // 24

    for (int idx = tid; idx < kVisHeads * kHalf; idx += 256) {
        const int h = idx / kHalf;
        const int d = idx - h * kHalf; // 0..47

        const float coord    = (d < kQuarter) ? pos_x : pos_y;
        const int freq_idx   = (d < kQuarter) ? d : (d - kQuarter);
        const float inv_freq = powf(dims::kVisionRopeTheta, -static_cast<float>(2 * freq_idx) / 48.0f);
        float s, c;
        sincosf(coord * inv_freq, &s, &c);

        const int q0_i = h * kVisHeadDim + d;
        const int q1_i = q0_i + kHalf;
        const int k0_i = kVisHidden + q0_i;
        const int k1_i = kVisHidden + q1_i;
        const int v0_i = 2 * kVisHidden + q0_i;
        const int v1_i = 2 * kVisHidden + q1_i;

        float q0 = __bfloat162float(row[q0_i]);
        float q1 = __bfloat162float(row[q1_i]);
        float k0 = __bfloat162float(row[k0_i]);
        float k1 = __bfloat162float(row[k1_i]);
        float v0 = __bfloat162float(row[v0_i]);
        float v1 = __bfloat162float(row[v1_i]);
        if (qkv_bias != nullptr) {
            q0 = __bfloat162float(__float2bfloat16_rn(q0 + __bfloat162float(qkv_bias[q0_i])));
            q1 = __bfloat162float(__float2bfloat16_rn(q1 + __bfloat162float(qkv_bias[q1_i])));
            k0 = __bfloat162float(__float2bfloat16_rn(k0 + __bfloat162float(qkv_bias[k0_i])));
            k1 = __bfloat162float(__float2bfloat16_rn(k1 + __bfloat162float(qkv_bias[k1_i])));
            v0 = __bfloat162float(__float2bfloat16_rn(v0 + __bfloat162float(qkv_bias[v0_i])));
            v1 = __bfloat162float(__float2bfloat16_rn(v1 + __bfloat162float(qkv_bias[v1_i])));
        }

        const std::int64_t dst_base =
            (static_cast<std::int64_t>(h) * N + static_cast<std::int64_t>(tok)) * kVisHeadDim;
        q_out[dst_base + d]         = __float2bfloat16_rn(q0 * c - q1 * s);
        q_out[dst_base + d + kHalf] = __float2bfloat16_rn(q1 * c + q0 * s);
        k_out[dst_base + d]         = __float2bfloat16_rn(k0 * c - k1 * s);
        k_out[dst_base + d + kHalf] = __float2bfloat16_rn(k1 * c + k0 * s);
        v_out[dst_base + d]         = __float2bfloat16_rn(v0);
        v_out[dst_base + d + kHalf] = __float2bfloat16_rn(v1);
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Variable-length bidirectional tiled BF16 FlashAttention (head_dim=96, zero padding, sm_80+).
// ---------------------------------------------------------------------------------------------
constexpr int kFaWarps    = 4;
constexpr int kFaBc       = 64; // 64 keys/values per KV tile
constexpr int kFaKt       = 6;   // 96 / 16 K-tiles (zero padding!)
constexpr int kFaDBlocks  = 12;  // 96 / 8 N-tiles for O
constexpr int kFaVtStride = 72;  // 64 + 8 padding to avoid SMEM bank conflicts

__device__ __forceinline__ unsigned pack_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    unsigned u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__global__ __launch_bounds__(kFaWarps * 32) void vision_flash_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const VisionAttnTile* __restrict__ tiles,
    __nv_bfloat16* __restrict__ O, std::int32_t N) {
    __shared__ alignas(16) __nv_bfloat16 sK[kFaBc][kVisHeadDim];      // 64 x 96 x 2B = 12,288 B
    __shared__ alignas(16) __nv_bfloat16 sVt[kVisHeadDim][kFaVtStride]; // 96 x 72 x 2B = 13,824 B

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3
    const int head = static_cast<int>(blockIdx.y);

    const VisionAttnTile tile = tiles[blockIdx.x];
    const int q_base          = tile.q_start + warp * 16;

    const __nv_bfloat16* Q_h = Q + static_cast<std::int64_t>(head) * N * kVisHeadDim;
    const __nv_bfloat16* K_h = K + static_cast<std::int64_t>(head) * N * kVisHeadDim;
    const __nv_bfloat16* V_h = V + static_cast<std::int64_t>(head) * N * kVisHeadDim;

    unsigned q_frag[kFaKt][4];
    const int q_row0 = q_base + g;
    const int q_row1 = q_base + g + 8;
    const bool q_ok0 = q_row0 < tile.q_end;
    const bool q_ok1 = q_row1 < tile.q_end;
#pragma unroll
    for (int kt = 0; kt < kFaKt; ++kt) {
        const int col0 = kt * 16 + 2 * c;
        const int col1 = col0 + 8;
        auto load_pair = [&](int row, bool ok, int col) -> unsigned {
            if (!ok) return 0u;
            const __nv_bfloat16* ptr = Q_h + static_cast<std::int64_t>(row) * kVisHeadDim + col;
            unsigned u;
            memcpy(&u, ptr, sizeof(u));
            return u;
        };
        q_frag[kt][0] = load_pair(q_row0, q_ok0, col0);
        q_frag[kt][1] = load_pair(q_row1, q_ok1, col0);
        q_frag[kt][2] = load_pair(q_row0, q_ok0, col1);
        q_frag[kt][3] = load_pair(q_row1, q_ok1, col1);
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[kFaDBlocks][4];
#pragma unroll
    for (int db = 0; db < kFaDBlocks; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }

    constexpr float kLog2E = 1.4426950408889634074f;
    const float scale      = rsqrtf(static_cast<float>(kVisHeadDim)) * kLog2E;
    constexpr int kKVVecs  = kVisHeadDim / 8; // 12

    for (int j = tile.kv_start; j < tile.kv_end; j += kFaBc) {
        for (int idx = tid; idx < kFaBc * kKVVecs; idx += kFaWarps * 32) {
            const int r   = idx / kKVVecs;
            const int col = (idx - r * kKVVecs) * 8;
            const int kv  = j + r;
            uint4 kv_val{};
            uint4 vv_val{};
            if (kv < tile.kv_end) {
                kv_val = *reinterpret_cast<const uint4*>(
                    K_h + static_cast<std::int64_t>(kv) * kVisHeadDim + col);
                vv_val = *reinterpret_cast<const uint4*>(
                    V_h + static_cast<std::int64_t>(kv) * kVisHeadDim + col);
            }
            *reinterpret_cast<uint4*>(&sK[r][col]) = kv_val;
            const auto* vb                         = reinterpret_cast<const __nv_bfloat16*>(&vv_val);
#pragma unroll
            for (int u = 0; u < 8; ++u) sVt[col + u][r] = vb[u];
        }
        __syncthreads();

        float S[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f;
            S[nt][1] = 0.0f;
            S[nt][2] = 0.0f;
            S[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < kFaKt; ++kt) {
            const int col0 = kt * 16 + 2 * c;
            const int col1 = col0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + g;
                unsigned b0, b1;
                memcpy(&b0, &sK[k_row][col0], sizeof(b0));
                memcpy(&b1, &sK[k_row][col1], sizeof(b1));
                mma_bf16(S[nt][0], S[nt][1], S[nt][2], S[nt][3], q_frag[kt][0], q_frag[kt][1],
                         q_frag[kt][2], q_frag[kt][3], b0, b1);
            }
        }

        float tile_m0 = -1e30f;
        float tile_m1 = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = j + nt * 8 + 2 * c;
            const int c1 = c0 + 1;
            S[nt][0]     = (c0 < tile.kv_end) ? S[nt][0] * scale : -1e30f;
            S[nt][1]     = (c1 < tile.kv_end) ? S[nt][1] * scale : -1e30f;
            S[nt][2]     = (c0 < tile.kv_end) ? S[nt][2] * scale : -1e30f;
            S[nt][3]     = (c1 < tile.kv_end) ? S[nt][3] * scale : -1e30f;
            tile_m0      = fmaxf(tile_m0, fmaxf(S[nt][0], S[nt][1]));
            tile_m1      = fmaxf(tile_m1, fmaxf(S[nt][2], S[nt][3]));
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(kFullWarpMask, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(kFullWarpMask, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(kFullWarpMask, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(kFullWarpMask, tile_m1, 2));

        const float new_m0 = fmaxf(m0, tile_m0);
        const float new_m1 = fmaxf(m1, tile_m1);
        const float alpha0 = exp2f(m0 - new_m0);
        const float alpha1 = exp2f(m1 - new_m1);

#pragma unroll
        for (int db = 0; db < kFaDBlocks; ++db) {
            o_acc[db][0] *= alpha0;
            o_acc[db][1] *= alpha0;
            o_acc[db][2] *= alpha1;
            o_acc[db][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = new_m0;
        m1 = new_m1;

        float tile_l0 = 0.0f;
        float tile_l1 = 0.0f;
        unsigned p_frag[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int n0    = 2 * ks;
            const int n1    = 2 * ks + 1;
            const float p00 = exp2f(S[n0][0] - new_m0);
            const float p01 = exp2f(S[n0][1] - new_m0);
            const float p02 = exp2f(S[n0][2] - new_m1);
            const float p03 = exp2f(S[n0][3] - new_m1);
            const float p10 = exp2f(S[n1][0] - new_m0);
            const float p11 = exp2f(S[n1][1] - new_m0);
            const float p12 = exp2f(S[n1][2] - new_m1);
            const float p13 = exp2f(S[n1][3] - new_m1);
            tile_l0 += (p00 + p01) + (p10 + p11);
            tile_l1 += (p02 + p03) + (p12 + p13);
            p_frag[ks][0] = pack_bf162_u32(p00, p01);
            p_frag[ks][1] = pack_bf162_u32(p02, p03);
            p_frag[ks][2] = pack_bf162_u32(p10, p11);
            p_frag[ks][3] = pack_bf162_u32(p12, p13);
        }
        tile_l0 += __shfl_xor_sync(kFullWarpMask, tile_l0, 1);
        tile_l0 += __shfl_xor_sync(kFullWarpMask, tile_l0, 2);
        tile_l1 += __shfl_xor_sync(kFullWarpMask, tile_l1, 1);
        tile_l1 += __shfl_xor_sync(kFullWarpMask, tile_l1, 2);
        l0 += tile_l0;
        l1 += tile_l1;

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = ks * 16 + 2 * c;
            const int k1 = k0 + 8;
#pragma unroll
            for (int db = 0; db < kFaDBlocks; ++db) {
                const int d_row = db * 8 + g;
                unsigned b0, b1;
                memcpy(&b0, &sVt[d_row][k0], sizeof(b0));
                memcpy(&b1, &sVt[d_row][k1], sizeof(b1));
                mma_bf16(o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3], p_frag[ks][0],
                         p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const int head_col = head * kVisHeadDim;
    if (q_ok0) {
        __nv_bfloat16* dst0 = O + static_cast<std::int64_t>(q_row0) * kVisHidden + head_col;
#pragma unroll
        for (int db = 0; db < kFaDBlocks; ++db) {
            const int col          = db * 8 + 2 * c;
            const __nv_bfloat162 v = __floats2bfloat162_rn(o_acc[db][0] * inv_l0,
                                                           o_acc[db][1] * inv_l0);
            memcpy(dst0 + col, &v, sizeof(v));
        }
    }
    if (q_ok1) {
        __nv_bfloat16* dst1 = O + static_cast<std::int64_t>(q_row1) * kVisHidden + head_col;
#pragma unroll
        for (int db = 0; db < kFaDBlocks; ++db) {
            const int col          = db * 8 + 2 * c;
            const __nv_bfloat162 v = __floats2bfloat162_rn(o_acc[db][2] * inv_l1,
                                                           o_acc[db][3] * inv_l1);
            memcpy(dst1 + col, &v, sizeof(v));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Exact erf GELU (+ optional bias), fused unpermute + pixel_shuffle, perception_emb_norm.
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_bias_gelu_exact_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, std::int64_t total, std::int32_t cols) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = __bfloat162float(x[i]);
    if (bias != nullptr) {
        const std::int32_t c = static_cast<std::int32_t>(i % cols);
        v                    = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(bias[c])));
    }
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    out[i]                    = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * kInvSqrt2)));
}

__global__ __launch_bounds__(256) void vision_unpermute_pixel_shuffle_kernel(
    const __nv_bfloat16* __restrict__ src_win, const std::int32_t* __restrict__ inv_window_index,
    std::int32_t grid_w, std::int32_t merged_w, __nv_bfloat16* __restrict__ out) {
    const std::int32_t m_idx = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t mh    = m_idx / merged_w;
    const std::int32_t mw    = m_idx - mh * merged_w;

    const std::int64_t w0 = inv_window_index[(2 * mh + 0) * grid_w + (2 * mw + 0)];
    const std::int64_t w1 = inv_window_index[(2 * mh + 0) * grid_w + (2 * mw + 1)];
    const std::int64_t w2 = inv_window_index[(2 * mh + 1) * grid_w + (2 * mw + 0)];
    const std::int64_t w3 = inv_window_index[(2 * mh + 1) * grid_w + (2 * mw + 1)];

    const __nv_bfloat16* r0 = src_win + w0 * kVisHidden;
    const __nv_bfloat16* r1 = src_win + w1 * kVisHidden;
    const __nv_bfloat16* r2 = src_win + w2 * kVisHidden;
    const __nv_bfloat16* r3 = src_win + w3 * kVisHidden;
    auto* dst               = reinterpret_cast<uint2*>(out + static_cast<std::int64_t>(m_idx) * kVisOutHidden);

    for (int ch = static_cast<int>(threadIdx.x); ch < kVisHidden; ch += 256) {
        __nv_bfloat16 quad[4] = {r0[ch], r1[ch], r2[ch], r3[ch]};
        uint2 packed;
        memcpy(&packed, quad, sizeof(packed));
        dst[ch] = packed;
    }
}

constexpr int kRms6656Threads = kTextHidden / 16; // 416 = 13 warps
constexpr int kRms6656Warps   = kRms6656Threads / 32; // 13

__global__ __launch_bounds__(kRms6656Threads) void vision_weightless_rmsnorm_6656_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, float eps) {
    __shared__ float smem[kRms6656Warps];
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int tid          = static_cast<int>(threadIdx.x);

    const auto* x4 = reinterpret_cast<const uint4*>(x + row * kTextHidden + tid * 16);
    const uint4 a0 = x4[0];
    const uint4 a1 = x4[1];
    const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);

    float v[16];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0  = __bfloat1622float2(p0[i]);
        const float2 f1  = __bfloat1622float2(p1[i]);
        v[2 * i + 0]     = f0.x;
        v[2 * i + 1]     = f0.y;
        v[8 + 2 * i + 0] = f1.x;
        v[8 + 2 * i + 1] = f1.y;
        ss               = fmaf(f0.x, f0.x, ss);
        ss               = fmaf(f0.y, f0.y, ss);
        ss               = fmaf(f1.x, f1.x, ss);
        ss               = fmaf(f1.y, f1.y, ss);
    }

    ss             = warp_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    float tot = (lane < kRms6656Warps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(kFullWarpMask, tot, off);
    const float rstd =
        rsqrtf(__shfl_sync(kFullWarpMask, tot, 0) * (1.0f / static_cast<float>(kTextHidden)) + eps);

    uint4 o0, o1;
    auto* op0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    auto* op1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        op0[i] = __floats2bfloat162_rn(v[2 * i + 0] * rstd, v[2 * i + 1] * rstd);
        op1[i] = __floats2bfloat162_rn(v[8 + 2 * i + 0] * rstd, v[8 + 2 * i + 1] * rstd);
    }
    auto* out4 = reinterpret_cast<uint4*>(out + row * kTextHidden + tid * 16);
    out4[0]    = o0;
    out4[1]    = o1;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// VisionCublas
// ---------------------------------------------------------------------------------------------
struct VisionCublasPlan {
    cublasLtMatmulDesc_t op  = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool fused = false;
};

struct VisionCublas::Impl {
    cublasLtHandle_t handle = nullptr;
    std::map<std::tuple<std::int32_t, std::int32_t, std::int32_t, std::uint8_t>, VisionCublasPlan>
        plans;
};

VisionCublas::VisionCublas() : impl_(new Impl) {
    try {
        cublas_check(cublasLtCreate(&impl_->handle), "create");
    } catch (...) {
        delete impl_;
        throw;
    }
}

VisionCublas::~VisionCublas() {
    if (impl_) {
        for (auto& [k, p] : impl_->plans) {
            if (p.a) cublasLtMatrixLayoutDestroy(p.a);
            if (p.b) cublasLtMatrixLayoutDestroy(p.b);
            if (p.d) cublasLtMatrixLayoutDestroy(p.d);
            if (p.op) cublasLtMatmulDescDestroy(p.op);
        }
        if (impl_->handle) cublasLtDestroy(impl_->handle);
        delete impl_;
    }
}

bool VisionCublas::gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                             std::int32_t m, std::int32_t n, std::int32_t k, void* workspace,
                             std::size_t workspace_bytes, cudaStream_t stream,
                             const __nv_bfloat16* bias, VisionGemmEpilogue epilogue) {
    if (m <= 0 || n <= 0 || k <= 0) return true;
    const VisionGemmEpilogue req_ep = (bias != nullptr) ? epilogue : VisionGemmEpilogue::None;
    const auto key                  = std::make_tuple(m, n, k, static_cast<std::uint8_t>(req_ep));
    auto it                         = impl_->plans.find(key);
    if (it == impl_->plans.end()) {
        VisionCublasPlan plan{};
        const cublasOperation_t trans_a = CUBLAS_OP_T;
        const cublasOperation_t trans_b = CUBLAS_OP_N;
        try {
            cublas_check(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_16BF, k, n, k), "layout a");
            cublas_check(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_16BF, k, m, k), "layout b");
            cublas_check(cublasLtMatrixLayoutCreate(&plan.d, CUDA_R_16BF, n, m, n), "layout d");

            auto try_build = [&](VisionGemmEpilogue ep) -> bool {
                cublasLtMatmulDesc_t op = nullptr;
                cublas_check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                             "desc create");
                cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
                                                            &trans_a, sizeof(trans_a)),
                             "transa");
                cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB,
                                                            &trans_b, sizeof(trans_b)),
                             "transb");
                if (ep == VisionGemmEpilogue::Bias) {
                    const cublasLtEpilogue_t lt_ep = CUBLASLT_EPILOGUE_BIAS;
                    const cudaDataType_t bias_dt   = CUDA_R_16BF;
                    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                                &lt_ep, sizeof(lt_ep)),
                                 "epilogue");
                    cublas_check(cublasLtMatmulDescSetAttribute(
                                     op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt,
                                     sizeof(bias_dt)),
                                 "bias dt");
                    cublas_check(cublasLtMatmulDescSetAttribute(
                                     op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                                 "bias ptr");
                }
                cublasLtMatmulPreference_t pref = nullptr;
                cublas_check(cublasLtMatmulPreferenceCreate(&pref), "pref create");
                const std::uint64_t ws = workspace_bytes;
                cublas_check(cublasLtMatmulPreferenceSetAttribute(
                                 pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)),
                             "pref ws");
                cublasLtMatmulHeuristicResult_t res{};
                int found = 0;
                const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                    impl_->handle, op, plan.a, plan.b, plan.d, plan.d, pref, 1, &res, &found);
                cublasLtMatmulPreferenceDestroy(pref);
                if (st == CUBLAS_STATUS_SUCCESS && found > 0) {
                    plan.op    = op;
                    plan.algo  = res.algo;
                    plan.fused = (ep != VisionGemmEpilogue::None);
                    return true;
                }
                cublasLtMatmulDescDestroy(op);
                return false;
            };

            if (!try_build(req_ep)) {
                if (req_ep == VisionGemmEpilogue::None || !try_build(VisionGemmEpilogue::None)) {
                    throw std::runtime_error("vision cuBLASLt: no algorithm for M=" +
                                             std::to_string(m) + " N=" + std::to_string(n) +
                                             " K=" + std::to_string(k));
                }
            }
            it = impl_->plans.emplace(key, plan).first;
        } catch (...) {
            if (plan.a) cublasLtMatrixLayoutDestroy(plan.a);
            if (plan.b) cublasLtMatrixLayoutDestroy(plan.b);
            if (plan.d) cublasLtMatrixLayoutDestroy(plan.d);
            if (plan.op) cublasLtMatmulDescDestroy(plan.op);
            throw;
        }
    }
    VisionCublasPlan& plan = it->second;
    if (plan.fused) {
        cublas_check(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                    &bias, sizeof(bias)),
                     "bias ptr");
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublas_check(cublasLtMatmul(impl_->handle, plan.op, &alpha, w, plan.a, x, plan.b, &beta, out,
                                plan.d, out, plan.d, &plan.algo, workspace, workspace_bytes,
                                stream),
                 "matmul");
    return plan.fused || (req_ep == VisionGemmEpilogue::None);
}

// ---------------------------------------------------------------------------------------------
// Launch Wrappers
// ---------------------------------------------------------------------------------------------
void vision_dequant_mxfp8_to_bf16(const std::uint8_t* codes_e4m3, const std::uint8_t* scales_e8m0,
                                  __nv_bfloat16* out, std::int32_t N, std::int32_t K,
                                  cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 32) != 0) {
        throw std::invalid_argument("vision_dequant_mxfp8_to_bf16: invalid dimensions");
    }
    const std::int32_t k_vec8     = K / 8;
    const std::int32_t k_blocks   = K / 32;
    const std::int64_t total_vec8 = static_cast<std::int64_t>(N) * k_vec8;
    const dim3 grid(static_cast<unsigned>((total_vec8 + 255) / 256));
    vision_dequant_mxfp8_to_bf16_kernel<<<grid, dim3(256), 0, stream>>>(
        codes_e4m3, scales_e8m0, out, total_vec8, k_vec8, k_blocks);
    CUDA_CHECK(cudaGetLastError());
}

void vision_pos_embed_add(__nv_bfloat16* x, const __nv_bfloat16* pos_embed, std::int32_t grid_h,
                          std::int32_t grid_w, bool use_ij_pos_encoding, cudaStream_t stream) {
    const std::int32_t n = grid_h * grid_w;
    if (n <= 0) return;
    vision_pos_embed_add_kernel<<<dim3(static_cast<unsigned>(n)), dim3(kLnThreads), 0, stream>>>(
        x, pos_embed, grid_h, grid_w, use_ij_pos_encoding);
    CUDA_CHECK(cudaGetLastError());
}

void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t rows,
                      cudaStream_t stream) {
    if (rows <= 0) return;
    vision_layernorm_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(kLnThreads), 0, stream>>>(
        x, weight, bias, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_gather_rows_1536(const __nv_bfloat16* src, const std::int32_t* indices,
                             __nv_bfloat16* dst, std::int32_t rows, cudaStream_t stream) {
    if (rows <= 0) return;
    vision_gather_rows_1536_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(kLnThreads), 0,
                                     stream>>>(src, indices, dst);
    CUDA_CHECK(cudaGetLastError());
}

void vision_residual_add_layernorm(__nv_bfloat16* residual, const __nv_bfloat16* delta,
                                   const __nv_bfloat16* delta_bias, const __nv_bfloat16* norm_w,
                                   const __nv_bfloat16* norm_b, __nv_bfloat16* norm_out,
                                   std::int32_t rows, cudaStream_t stream) {
    if (rows <= 0) return;
    vision_residual_add_layernorm_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(kLnThreads), 0,
                                           stream>>>(residual, delta, delta_bias, norm_w, norm_b,
                                                     norm_out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_rope_split(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                           const std::int32_t* pos_xy, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                           __nv_bfloat16* v_out, std::int32_t n_patches, cudaStream_t stream) {
    if (n_patches <= 0) return;
    vision_qkv_rope_split_kernel<<<dim3(static_cast<unsigned>(n_patches)), dim3(256), 0, stream>>>(
        qkv, qkv_bias, pos_xy, q_out, k_out, v_out, n_patches);
    CUDA_CHECK(cudaGetLastError());
}

void vision_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, const VisionAttnTile* tiles,
                                 std::int32_t num_tiles, std::int32_t n_patches,
                                 __nv_bfloat16* out, cudaStream_t stream) {
    if (num_tiles <= 0 || n_patches <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tiles), static_cast<unsigned>(kVisHeads));
    vision_flash_attention_bf16_kernel<<<grid, dim3(kFaWarps * 32), 0, stream>>>(
        q, k, v, tiles, out, n_patches);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_gelu_exact(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                            std::int32_t rows, std::int32_t cols, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(rows) * cols;
    if (total <= 0) return;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    vision_bias_gelu_exact_kernel<<<grid, dim3(256), 0, stream>>>(x, bias, out, total, cols);
    CUDA_CHECK(cudaGetLastError());
}

void vision_unpermute_pixel_shuffle(const __nv_bfloat16* src_win,
                                    const std::int32_t* inv_window_index, std::int32_t grid_h,
                                    std::int32_t grid_w, __nv_bfloat16* out, cudaStream_t stream) {
    const std::int32_t merged_h = grid_h / 2;
    const std::int32_t merged_w = grid_w / 2;
    const std::int32_t m_tokens = merged_h * merged_w;
    if (m_tokens <= 0) return;
    vision_unpermute_pixel_shuffle_kernel<<<dim3(static_cast<unsigned>(m_tokens)), dim3(256), 0,
                                            stream>>>(src_win, inv_window_index, grid_w, merged_w,
                                                      out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_weightless_rmsnorm_6656(const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t rows,
                                    float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    vision_weightless_rmsnorm_6656_kernel<<<dim3(static_cast<unsigned>(rows)),
                                            dim3(kRms6656Threads), 0, stream>>>(x, out, eps);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mengine::kernels
