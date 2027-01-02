#include "kernels/attention/attention.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/kv_nvfp4_d128.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mengine::kernels {
namespace {

constexpr int kD            = dims::kHeadDim;        // 128
constexpr int kQHeads       = dims::kQHeads;         // 32
constexpr int kKvHeads      = dims::kKvHeads;        // 2
constexpr int kGqa          = dims::kGqaGroup;       // 16
constexpr int kSwaMask      = dims::kSwaRingCap - 1; // 2047
constexpr int kSplitStride  = kD + 4;                // 132 floats (128 O + m + l + 2 pad)

enum class KvSourceMode : int {
    SwaBf16 = 0,
    GlobalBf16 = 1,
    GlobalNvfp4 = 2,
};

__device__ __forceinline__ int swz256b(int row, int seg16) {
    // 16 segments of 16 bytes (128 BF16s = 256 B/row): XOR low 3 bits of seg16 with row & 7.
    return row * 256 + ((seg16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src, int src_bytes = 8) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(smem_addr(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ std::uint32_t pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

// Merge splits + fused sigmoid(gate) output write.
// Grid: (32 q_heads, T tokens), Block: 128 threads (1 thread per head_dim element).
__global__ __launch_bounds__(128, 8) void attn_decode_merge_gate_kernel(
    const float* __restrict__ split_ws, const __nv_bfloat16* __restrict__ gate,
    std::int32_t splits, __nv_bfloat16* __restrict__ attn_out) {
    __shared__ float s_m[kAttnMaxDecodeSplits];
    __shared__ float s_l[kAttnMaxDecodeSplits];

    const int qh = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    const int d  = static_cast<int>(threadIdx.x); // 0..127

    pdl_wait();
    const float* base = pdl_coherent(split_ws) +
                        static_cast<std::size_t>(t * kQHeads + qh) * splits * kSplitStride;

    // Load all splits' (m, l) ONCE into SMEM across the first `splits` threads (eliminates 128x
    // redundant strided global loads!).
    if (d < splits) {
        s_m[d] = base[d * kSplitStride + kD];
        s_l[d] = base[d * kSplitStride + kD + 1];
    }
    __syncthreads();

    float m_max = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) {
        if (s_l[s] > 0.0f) { m_max = fmaxf(m_max, s_m[s]); }
    }

    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ls = s_l[s];
        if (ls > 0.0f) {
            const float w = __expf(s_m[s] - m_max);
            l_sum         = fmaf(ls, w, l_sum);
            o_sum         = fmaf(base[s * kSplitStride + d], w, o_sum);
        }
    }

    float val = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const std::size_t out_off = static_cast<std::size_t>(t) * dims::kQDim + qh * kD + d;
    if (gate != nullptr) {
        const float gv = __bfloat162float(pdl_coherent(gate)[out_off]);
        val *= 1.0f / (1.0f + __expf(-gv));
    }
    pdl_trigger();
    attn_out[out_off] = __float2bfloat16_rn(val);
}

// ------------------------------------------------------------------ Prefill FlashAttention-2 GQA-16 MMA
// Grid: (div_up(T, 4), 2 kv_heads), Block: 128 threads (4 warps).
// Each warp handles 1 query token x all 16 GQA Q-heads = 16 MMA rows (exact m16n8k16 fit!).
// Shared memory: 16 KB (reused for Q prologue staging, then sK[32][128] + sV[32][128]).
template <KvSourceMode Mode>
__global__ __launch_bounds__(128, 3) void attn_prefill_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_chunk,
    const __nv_bfloat16* __restrict__ v_chunk, const __nv_bfloat16* __restrict__ gate,
    SwaKvLayer swa, GlobalKvLayer gkv, std::int32_t T, std::int32_t pos0_host,
    __nv_bfloat16* __restrict__ attn_out) {
    constexpr int kBN        = 32;
    constexpr int kStages    = (Mode == KvSourceMode::GlobalNvfp4) ? 1 : 2;
    constexpr int kTileBytes = kBN * kD * sizeof(__nv_bfloat16); // 8 KB
    constexpr int kFp4RawBytes =
        (Mode == KvSourceMode::GlobalNvfp4) ? (2 * 2 * kBN * (kKvNvfp4CodeBytes + kKvNvfp4Groups)) : 0; // 9216 B
    __shared__ __align__(128) unsigned char smem[kStages * 2 * kTileBytes + kFp4RawBytes];
    unsigned char* sK_base = smem;
    unsigned char* sV_base = smem + kStages * kTileBytes;
    unsigned char* sRaw_k  = sV_base + kStages * kTileBytes; // [2][32][64]
    unsigned char* sRaw_v  = sRaw_k + 2 * kBN * kKvNvfp4CodeBytes;
    unsigned char* sRaw_ks = sRaw_v + 2 * kBN * kKvNvfp4CodeBytes;
    unsigned char* sRaw_vs = sRaw_ks + 2 * kBN * kKvNvfp4Groups;

    const int tok_block = static_cast<int>(blockIdx.x) * 4;
    const int kv_head   = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2; // 0..7
    const int tc        = lane & 3;  // 0..3

    const int my_t      = tok_block + warp;
    const bool t_valid  = (my_t < T);
    const int q_pos     = pos0_host + my_t;
    const int q_min =
        (Mode == KvSourceMode::SwaBf16) ? max(0, q_pos - (dims::kSlidingWindow - 1)) : 0;

    // 1. Stage Q[4 warps][16 heads][128] into the 16 KB SMEM, then load into warp registers.
    unsigned char* my_sq = smem + warp * (kGqa * kD * sizeof(__nv_bfloat16));
    if (t_valid) {
        const __nv_bfloat16* q_src =
            q + static_cast<std::size_t>(my_t) * dims::kQDim + kv_head * kGqa * kD;
        // 16 heads x 16 uint4s = 256 uint4 loads / 32 lanes = 8 iterations.
        for (int idx = lane; idx < kGqa * 16; idx += 32) {
            const int h   = idx >> 4;
            const int seg = idx & 15;
            *reinterpret_cast<uint4*>(my_sq + swz256b(h, seg)) =
                reinterpret_cast<const uint4*>(q_src + h * kD)[seg];
        }
    }
    __syncwarp();

    unsigned q_frag[8][4];
    if (t_valid) {
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int r   = lane & 15;
            const int seg = kk * 2 + (lane >> 4);
            ldmatrix_x4(q_frag[kk][0], q_frag[kk][1], q_frag[kk][2], q_frag[kk][3],
                        smem_addr(my_sq + swz256b(r, seg)));
        }
    }
    __syncthreads();

    // 2. Main FlashAttention KV tile loop over [k_start, k_limit).
    const int cta_q_min =
        (Mode == KvSourceMode::SwaBf16) ? max(0, (pos0_host + tok_block) - (dims::kSlidingWindow - 1)) : 0;
    const int cta_q_max = pos0_host + min(T, tok_block + 4);

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    float O[16][4] = {};

    const int load_row_off       = tid >> 4; // 0..7
    const int load_seg16         = tid & 15; // 0..15 (8 BF16s per segment = 16 bytes)
    const std::uint64_t pol_norm = l2::policy<l2::Evict::normal>();

    auto stage_prefill_bf16 = [&](int st, int kb) {
        unsigned char* sK = sK_base + st * kTileBytes;
        unsigned char* sV = sV_base + st * kTileBytes;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j  = pass * 8 + load_row_off;
            const int kp = kb + j;
            void* dst_k  = sK + swz256b(j, load_seg16);
            void* dst_v  = sV + swz256b(j, load_seg16);
            if (kp < cta_q_max) {
                if constexpr (Mode == KvSourceMode::SwaBf16) {
                    if (kp < pos0_host) {
                        const int slot        = kp & kSwaMask;
                        const std::size_t off = static_cast<std::size_t>(slot) * dims::kKvDim +
                                                kv_head * kD + load_seg16 * 8;
                        l2::cp_async16<l2::Evict::normal>(dst_k, swa.k_ring + off, pol_norm);
                        l2::cp_async16<l2::Evict::normal>(dst_v, swa.v_ring + off, pol_norm);
                    } else {
                        const int ct          = kp - pos0_host;
                        const std::size_t off = static_cast<std::size_t>(ct) * dims::kKvDim +
                                                kv_head * kD + load_seg16 * 8;
                        l2::cp_async16<l2::Evict::normal>(dst_k, k_chunk + off, pol_norm);
                        l2::cp_async16<l2::Evict::normal>(dst_v, v_chunk + off, pol_norm);
                    }
                } else {
                    const std::int64_t off =
                        global_kv_offset<kGlobalKvHeadDim>(kp, kv_head, load_seg16 * 8);
                    l2::cp_async16<l2::Evict::normal>(dst_k, gkv.k_bf16 + off, pol_norm);
                    l2::cp_async16<l2::Evict::normal>(dst_v, gkv.v_bf16 + off, pol_norm);
                }
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    };

    auto stage_prefill_fp4 = [&](int st, int kb) {
        const int r_row = tid >> 2; // 0..31
        const int r_col = tid & 3;  // 0..3 (16 B each = 64 B!)
        const int kp    = kb + r_row;
        unsigned char* dk = sRaw_k + (st * kBN + r_row) * kKvNvfp4CodeBytes + r_col * 16;
        unsigned char* dv = sRaw_v + (st * kBN + r_row) * kKvNvfp4CodeBytes + r_col * 16;
        if (kp < cta_q_max) {
            const std::int64_t coff = global_kv_offset<kKvNvfp4CodeBytes>(kp, kv_head, r_col * 16);
            l2::cp_async16<l2::Evict::normal>(dk, gkv.k_codes + coff, pol_norm);
            l2::cp_async16<l2::Evict::normal>(dv, gkv.v_codes + coff, pol_norm);
        } else {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kBN) {
            const int skp = kb + tid;
            unsigned char* dks = sRaw_ks + (st * kBN + tid) * kKvNvfp4Groups;
            unsigned char* dvs = sRaw_vs + (st * kBN + tid) * kKvNvfp4Groups;
            if (skp < cta_q_max) {
                const std::int64_t soff = global_kv_offset<kKvNvfp4Groups>(skp, kv_head, 0);
                cp_async8(dks, gkv.k_scales + soff, 8);
                cp_async8(dvs, gkv.v_scales + soff, 8);
            } else {
                *reinterpret_cast<uint2*>(dks) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(dvs) = make_uint2(0u, 0u);
            }
        }
        cp_commit();
    };

    if constexpr (kStages == 2) {
        if (cta_q_min < cta_q_max) { stage_prefill_bf16(0, cta_q_min); }
    } else if constexpr (Mode == KvSourceMode::GlobalNvfp4) {
        if (cta_q_min < cta_q_max) { stage_prefill_fp4(0, cta_q_min); }
    }

    for (int kb = cta_q_min, it = 0; kb < cta_q_max; kb += kBN, ++it) {
        int cur_st = 0;
        if constexpr (kStages == 2) {
            cur_st = it & 1;
            if (kb + kBN < cta_q_max) {
                stage_prefill_bf16(cur_st ^ 1, kb + kBN);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        } else {
            const int raw_st = it & 1;
            if (kb + kBN < cta_q_max) {
                stage_prefill_fp4(raw_st ^ 1, kb + kBN);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            unsigned char* sK = sK_base;
            unsigned char* sV = sV_base;
            const unsigned char* rk = sRaw_k + raw_st * kBN * kKvNvfp4CodeBytes;
            const unsigned char* rv = sRaw_v + raw_st * kBN * kKvNvfp4CodeBytes;
            const unsigned char* rks = sRaw_ks + raw_st * kBN * kKvNvfp4Groups;
            const unsigned char* rvs = sRaw_vs + raw_st * kBN * kKvNvfp4Groups;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int j            = pass * 8 + load_row_off;
                const std::uint32_t kc = *reinterpret_cast<const std::uint32_t*>(rk + j * kKvNvfp4CodeBytes + load_seg16 * 4);
                const std::uint32_t vc = *reinterpret_cast<const std::uint32_t*>(rv + j * kKvNvfp4CodeBytes + load_seg16 * 4);
                const std::uint8_t ks  = rks[j * kKvNvfp4Groups + (load_seg16 >> 1)];
                const std::uint8_t vs  = rvs[j * kKvNvfp4Groups + (load_seg16 >> 1)];
                const uint2 k0 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(kc & 0xffffu), ks);
                const uint2 k1 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(kc >> 16), ks);
                const uint2 v0 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(vc & 0xffffu), vs);
                const uint2 v1 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(vc >> 16), vs);
                *reinterpret_cast<uint4*>(sK + swz256b(j, load_seg16)) = make_uint4(k0.x, k0.y, k1.x, k1.y);
                *reinterpret_cast<uint4*>(sV + swz256b(j, load_seg16)) = make_uint4(v0.x, v0.y, v1.x, v1.y);
            }
        }
        __syncthreads();

        const unsigned char* sK = sK_base + cur_st * kTileBytes;
        const unsigned char* sV = sV_base + cur_st * kTileBytes;

        if (t_valid && kb <= q_pos && kb + kBN > q_min) {
            // QK^T: [16, 128] x [32, 128]^T -> S[4][4]
            float S[4][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr   = nt * 8 + (lane & 7);
                    const int kseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned kb0, kb1;
                    ldmatrix_x2(kb0, kb1, smem_addr(sK + swz256b(kr, kseg)));
                    mma_bf16(S[nt][0], S[nt][1], S[nt][2], S[nt][3], q_frag[kk][0], q_frag[kk][1],
                             q_frag[kk][2], q_frag[kk][3], kb0, kb1);
                }
            }

            // Apply scale + causal/sliding-window mask and find row max across the 32 keys.
            float rm0 = m0;
            float rm1 = m1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kp0 = kb + nt * 8 + tc * 2;
                const int kp1 = kp0 + 1;
                const bool v0 = (kp0 <= q_pos) && (kp0 >= q_min);
                const bool v1 = (kp1 <= q_pos) && (kp1 >= q_min);
                S[nt][0]      = v0 ? (S[nt][0] * dims::kAttnScale) : -CUDART_INF_F;
                S[nt][1]      = v1 ? (S[nt][1] * dims::kAttnScale) : -CUDART_INF_F;
                S[nt][2]      = v0 ? (S[nt][2] * dims::kAttnScale) : -CUDART_INF_F;
                S[nt][3]      = v1 ? (S[nt][3] * dims::kAttnScale) : -CUDART_INF_F;
                rm0           = fmaxf(rm0, fmaxf(S[nt][0], S[nt][1]));
                rm1           = fmaxf(rm1, fmaxf(S[nt][2], S[nt][3]));
            }
            // Reduce across the 4 threads sharing row g (tc = 0..3 -> xor 2 and xor 1).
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

            float rl0 = 0.0f;
            float rl1 = 0.0f;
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
                    p_frag[kk][0] = pack_bf16x2_rn(p0, p1);
                    p_frag[kk][1] = pack_bf16x2_rn(p2, p3);
                } else {
                    p_frag[kk][2] = pack_bf16x2_rn(p0, p1);
                    p_frag[kk][3] = pack_bf16x2_rn(p2, p3);
                }
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            l0 += rl0;
            l1 += rl1;

            // PV: [16, 32] x [32, 128] -> O[16][4]
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int vr = kk * 16 + (lane & 15);
#pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    unsigned vb0, vb1;
                    ldmatrix_x2_t(vb0, vb1, smem_addr(sV + swz256b(vr, dn)));
                    mma_bf16(O[dn][0], O[dn][1], O[dn][2], O[dn][3], p_frag[kk][0], p_frag[kk][1],
                             p_frag[kk][2], p_frag[kk][3], vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    // 3. Normalize + fused sigmoid(gate) + BF16 write.
    if (!t_valid) return;
    const float inv_l0      = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1      = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const int qh0           = kv_head * kGqa + g;
    const int qh1           = qh0 + 8;
    __nv_bfloat16* out_row0 = attn_out + static_cast<std::size_t>(my_t) * dims::kQDim + qh0 * kD;
    __nv_bfloat16* out_row1 = attn_out + static_cast<std::size_t>(my_t) * dims::kQDim + qh1 * kD;
    const __nv_bfloat16* g_row0 =
        gate ? (gate + static_cast<std::size_t>(my_t) * dims::kQDim + qh0 * kD) : nullptr;
    const __nv_bfloat16* g_row1 =
        gate ? (gate + static_cast<std::size_t>(my_t) * dims::kQDim + qh1 * kD) : nullptr;

#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        const int c0 = dn * 8 + tc * 2;
        float v0     = O[dn][0] * inv_l0;
        float v1     = O[dn][1] * inv_l0;
        float v2     = O[dn][2] * inv_l1;
        float v3     = O[dn][3] * inv_l1;
        if (g_row0 != nullptr) {
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + c0));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + c0));
            v0 *= 1.0f / (1.0f + __expf(-g0.x));
            v1 *= 1.0f / (1.0f + __expf(-g0.y));
            v2 *= 1.0f / (1.0f + __expf(-g1.x));
            v3 *= 1.0f / (1.0f + __expf(-g1.y));
        }
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + c0) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + c0) = __floats2bfloat162_rn(v2, v3);
    }
}

// ------------------------------------------------------------------ Verify Split-K GQA-16 MMA (T >= 2)
// Grid: (splits, 2 kv_heads, div_up(T, 4)), Block: 128 threads (4 warps = 4 tokens x 16 Q heads).
// Shares ONE sK[32][128] + sV[32][128] load across up to 4 query tokens and computes all 16 GQA
// heads per token in Tensor Core m16n8k16 MMA! Writes partial (O, m, l) into split_ws for
// attn_decode_merge_gate_kernel.
template <KvSourceMode Mode>
__global__ __launch_bounds__(128, 3) void attn_decode_gqa16_mma_split_kernel(
    const __nv_bfloat16* __restrict__ q, SwaKvLayer swa, GlobalKvLayer gkv, std::int32_t T,
    std::int32_t pos0_host, const std::int32_t* __restrict__ pos0_dev, std::int32_t splits,
    float* __restrict__ split_ws, const std::uint16_t* __restrict__ tree_mask_dev,
    const std::int8_t* __restrict__ tree_depth_dev) {
    constexpr int kBN        = 32;
    constexpr int kStages    = (Mode == KvSourceMode::GlobalNvfp4) ? 1 : 2;
    constexpr int kTileBytes = kBN * kD * sizeof(__nv_bfloat16); // 8 KB
    constexpr int kFp4RawBytes =
        (Mode == KvSourceMode::GlobalNvfp4) ? (2 * 2 * kBN * (kKvNvfp4CodeBytes + kKvNvfp4Groups)) : 0; // 9216 B
    __shared__ __align__(128) unsigned char smem[kStages * 2 * kTileBytes + kFp4RawBytes];
    unsigned char* sK_base = smem;
    unsigned char* sV_base = smem + kStages * kTileBytes;
    unsigned char* sRaw_k  = sV_base + kStages * kTileBytes;
    unsigned char* sRaw_v  = sRaw_k + 2 * kBN * kKvNvfp4CodeBytes;
    unsigned char* sRaw_ks = sRaw_v + 2 * kBN * kKvNvfp4CodeBytes;
    unsigned char* sRaw_vs = sRaw_ks + 2 * kBN * kKvNvfp4Groups;

    const int split     = static_cast<int>(blockIdx.x);
    const int kv_head   = static_cast<int>(blockIdx.y);
    const int tok_block = static_cast<int>(blockIdx.z) * 4;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2; // 0..7
    const int tc        = lane & 3;  // 0..3

    const int my_t     = tok_block + warp;
    const bool t_valid = (my_t < T);
    const int qh0      = kv_head * kGqa + g;
    const int qh1      = qh0 + 8;

    pdl_wait();
    const std::int32_t pos0     = pos0_dev ? *pdl_coherent(pos0_dev) : pos0_host;
    const bool use_tree         = (tree_mask_dev != nullptr && tree_depth_dev != nullptr);
    const std::uint16_t my_mask = (use_tree && t_valid) ? pdl_coherent(tree_mask_dev)[my_t] : 0u;
    const int q_pos             = (use_tree && t_valid)
                                      ? (pos0 + static_cast<int>(pdl_coherent(tree_depth_dev)[my_t]))
                                      : (pos0 + my_t);
    const int q_min =
        (Mode == KvSourceMode::SwaBf16) ? max(0, q_pos - (dims::kSlidingWindow - 1)) : 0;

    const int cta_q_min =
        (Mode == KvSourceMode::SwaBf16) ? max(0, (pos0 + tok_block) - (dims::kSlidingWindow - 1))
                                        : 0;
    const int cta_q_max = use_tree ? (pos0 + T) : (pos0 + min(T, tok_block + 4));
    const int total     = cta_q_max - cta_q_min;
    // Cap active splits so each split covers >= 32 keys (one full kBN tile), eliminating redundant
    // partial-tile KV loads & merge overhead at short contexts while keeping full waves at long ctx!
    const int active_splits = max(1, min(splits, (total + kBN - 1) / kBN));
    const int chunk         = (total + active_splits - 1) / active_splits;
    const int s_beg         = cta_q_min + split * chunk;
    const int s_end         = (split < active_splits) ? min(cta_q_max, s_beg + chunk) : s_beg;

    if (s_beg >= s_end) {
        if (t_valid && tc == 0) {
            float* d0 = split_ws +
                        static_cast<std::size_t>((my_t * kQHeads + qh0) * splits + split) *
                            kSplitStride;
            float* d1 = split_ws +
                        static_cast<std::size_t>((my_t * kQHeads + qh1) * splits + split) *
                            kSplitStride;
            d0[kD]     = -CUDART_INF_F;
            d0[kD + 1] = 0.0f;
            d1[kD]     = -CUDART_INF_F;
            d1[kD + 1] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    // 1. Stage Q[4 warps][16 heads][128] into SMEM and load into warp fragments.
    const __nv_bfloat16* qc = pdl_coherent(q);
    unsigned char* my_sq    = smem + warp * (kGqa * kD * sizeof(__nv_bfloat16));
    if (t_valid) {
        const __nv_bfloat16* q_src =
            qc + static_cast<std::size_t>(my_t) * dims::kQDim + kv_head * kGqa * kD;
        for (int idx = lane; idx < kGqa * 16; idx += 32) {
            const int h   = idx >> 4;
            const int seg = idx & 15;
            *reinterpret_cast<uint4*>(my_sq + swz256b(h, seg)) =
                reinterpret_cast<const uint4*>(q_src + h * kD)[seg];
        }
    }
    __syncwarp();

    unsigned q_frag[8][4];
    if (t_valid) {
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int r   = lane & 15;
            const int seg = kk * 2 + (lane >> 4);
            ldmatrix_x4(q_frag[kk][0], q_frag[kk][1], q_frag[kk][2], q_frag[kk][3],
                        smem_addr(my_sq + swz256b(r, seg)));
        }
    }
    __syncthreads();

    const __nv_bfloat16* swa_k_c  = (Mode == KvSourceMode::SwaBf16) ? pdl_coherent(swa.k_ring) : nullptr;
    const __nv_bfloat16* swa_v_c  = (Mode == KvSourceMode::SwaBf16) ? pdl_coherent(swa.v_ring) : nullptr;
    const __nv_bfloat16* gkv_kb_c = (Mode == KvSourceMode::GlobalBf16) ? pdl_coherent(gkv.k_bf16) : nullptr;
    const __nv_bfloat16* gkv_vb_c = (Mode == KvSourceMode::GlobalBf16) ? pdl_coherent(gkv.v_bf16) : nullptr;
    const std::uint8_t* gkv_kc_c  = (Mode == KvSourceMode::GlobalNvfp4) ? pdl_coherent(gkv.k_codes) : nullptr;
    const std::uint8_t* gkv_vc_c  = (Mode == KvSourceMode::GlobalNvfp4) ? pdl_coherent(gkv.v_codes) : nullptr;
    const std::uint8_t* gkv_ks_c  = (Mode == KvSourceMode::GlobalNvfp4) ? pdl_coherent(gkv.k_scales) : nullptr;
    const std::uint8_t* gkv_vs_c  = (Mode == KvSourceMode::GlobalNvfp4) ? pdl_coherent(gkv.v_scales) : nullptr;

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    float O[16][4] = {};

    const int load_row_off        = tid >> 4;
    const int load_seg16          = tid & 15;
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();

    auto stage_bf16_kv = [&](int st, int kb) {
        unsigned char* sK = sK_base + st * kTileBytes;
        unsigned char* sV = sV_base + st * kTileBytes;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j  = pass * 8 + load_row_off;
            const int kp = kb + j;
            void* dst_k  = sK + swz256b(j, load_seg16);
            void* dst_v  = sV + swz256b(j, load_seg16);
            if (kp < s_end) {
                if constexpr (Mode == KvSourceMode::SwaBf16) {
                    const int slot        = kp & kSwaMask;
                    const std::size_t off = static_cast<std::size_t>(slot) * dims::kKvDim +
                                            kv_head * kD + load_seg16 * 8;
                    l2::cp_async16<l2::Evict::first>(dst_k, swa_k_c + off, pol_first);
                    l2::cp_async16<l2::Evict::first>(dst_v, swa_v_c + off, pol_first);
                } else {
                    const std::int64_t off =
                        global_kv_offset<kGlobalKvHeadDim>(kp, kv_head, load_seg16 * 8);
                    l2::cp_async16<l2::Evict::first>(dst_k, gkv_kb_c + off, pol_first);
                    l2::cp_async16<l2::Evict::first>(dst_v, gkv_vb_c + off, pol_first);
                }
            } else {
                *reinterpret_cast<uint4*>(dst_k) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    };

    auto stage_fp4_kv = [&](int st, int kb) {
        const int r_row = tid >> 2;
        const int r_col = tid & 3;
        const int kp    = kb + r_row;
        unsigned char* dk = sRaw_k + (st * kBN + r_row) * kKvNvfp4CodeBytes + r_col * 16;
        unsigned char* dv = sRaw_v + (st * kBN + r_row) * kKvNvfp4CodeBytes + r_col * 16;
        if (kp < s_end) {
            const std::int64_t coff = global_kv_offset<kKvNvfp4CodeBytes>(kp, kv_head, r_col * 16);
            l2::cp_async16<l2::Evict::first>(dk, gkv_kc_c + coff, pol_first);
            l2::cp_async16<l2::Evict::first>(dv, gkv_vc_c + coff, pol_first);
        } else {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kBN) {
            const int skp = kb + tid;
            unsigned char* dks = sRaw_ks + (st * kBN + tid) * kKvNvfp4Groups;
            unsigned char* dvs = sRaw_vs + (st * kBN + tid) * kKvNvfp4Groups;
            if (skp < s_end) {
                const std::int64_t soff = global_kv_offset<kKvNvfp4Groups>(skp, kv_head, 0);
                cp_async8(dks, gkv_ks_c + soff, 8);
                cp_async8(dvs, gkv_vs_c + soff, 8);
            } else {
                *reinterpret_cast<uint2*>(dks) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(dvs) = make_uint2(0u, 0u);
            }
        }
        cp_commit();
    };

    if constexpr (kStages == 2) { stage_bf16_kv(0, s_beg); }
    else if constexpr (Mode == KvSourceMode::GlobalNvfp4) { stage_fp4_kv(0, s_beg); }

    for (int kb = s_beg, it = 0; kb < s_end; kb += kBN, ++it) {
        int cur_st = 0;
        if constexpr (kStages == 2) {
            cur_st = it & 1;
            if (kb + kBN < s_end) {
                stage_bf16_kv(cur_st ^ 1, kb + kBN);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        } else {
            const int raw_st = it & 1;
            if (kb + kBN < s_end) {
                stage_fp4_kv(raw_st ^ 1, kb + kBN);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            unsigned char* sK = sK_base;
            unsigned char* sV = sV_base;
            const unsigned char* rk = sRaw_k + raw_st * kBN * kKvNvfp4CodeBytes;
            const unsigned char* rv = sRaw_v + raw_st * kBN * kKvNvfp4CodeBytes;
            const unsigned char* rks = sRaw_ks + raw_st * kBN * kKvNvfp4Groups;
            const unsigned char* rvs = sRaw_vs + raw_st * kBN * kKvNvfp4Groups;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int j            = pass * 8 + load_row_off;
                const std::uint32_t kc = *reinterpret_cast<const std::uint32_t*>(rk + j * kKvNvfp4CodeBytes + load_seg16 * 4);
                const std::uint32_t vc = *reinterpret_cast<const std::uint32_t*>(rv + j * kKvNvfp4CodeBytes + load_seg16 * 4);
                const std::uint8_t ks  = rks[j * kKvNvfp4Groups + (load_seg16 >> 1)];
                const std::uint8_t vs  = rvs[j * kKvNvfp4Groups + (load_seg16 >> 1)];
                const uint2 k0 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(kc & 0xffffu), ks);
                const uint2 k1 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(kc >> 16), ks);
                const uint2 v0 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(vc & 0xffffu), vs);
                const uint2 v1 = kv_nvfp4_dequant_4_bf16(static_cast<std::uint16_t>(vc >> 16), vs);
                *reinterpret_cast<uint4*>(sK + swz256b(j, load_seg16)) = make_uint4(k0.x, k0.y, k1.x, k1.y);
                *reinterpret_cast<uint4*>(sV + swz256b(j, load_seg16)) = make_uint4(v0.x, v0.y, v1.x, v1.y);
            }
        }
        __syncthreads();

        const unsigned char* sK = sK_base + cur_st * kTileBytes;
        const unsigned char* sV = sV_base + cur_st * kTileBytes;

        if (t_valid && (use_tree ? (kb < pos0 + T) : (kb <= q_pos)) && kb + kBN > q_min) {
            float S[4][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr   = nt * 8 + (lane & 7);
                    const int kseg = kk * 2 + ((lane >> 3) & 1);
                    unsigned kb0, kb1;
                    ldmatrix_x2(kb0, kb1, smem_addr(sK + swz256b(kr, kseg)));
                    mma_bf16(S[nt][0], S[nt][1], S[nt][2], S[nt][3], q_frag[kk][0], q_frag[kk][1],
                             q_frag[kk][2], q_frag[kk][3], kb0, kb1);
                }
            }

            float rm0 = m0, rm1 = m1;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kp0 = kb + nt * 8 + tc * 2;
                const int kp1 = kp0 + 1;
                const bool v0 = (kp0 < s_end) && (kp0 >= q_min) &&
                                (use_tree ? ((kp0 < pos0) || (((my_mask >> (kp0 - pos0)) & 1u) != 0u))
                                          : (kp0 <= q_pos));
                const bool v1 = (kp1 < s_end) && (kp1 >= q_min) &&
                                (use_tree ? ((kp1 < pos0) || (((my_mask >> (kp1 - pos0)) & 1u) != 0u))
                                          : (kp1 <= q_pos));
                S[nt][0]      = v0 ? (S[nt][0] * dims::kAttnScale) : -CUDART_INF_F;
                S[nt][1]      = v1 ? (S[nt][1] * dims::kAttnScale) : -CUDART_INF_F;
                S[nt][2]      = v0 ? (S[nt][2] * dims::kAttnScale) : -CUDART_INF_F;
                S[nt][3]      = v1 ? (S[nt][3] * dims::kAttnScale) : -CUDART_INF_F;
                rm0           = fmaxf(rm0, fmaxf(S[nt][0], S[nt][1]));
                rm1           = fmaxf(rm1, fmaxf(S[nt][2], S[nt][3]));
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
                    p_frag[kk][0] = pack_bf16x2_rn(p0, p1);
                    p_frag[kk][1] = pack_bf16x2_rn(p2, p3);
                } else {
                    p_frag[kk][2] = pack_bf16x2_rn(p0, p1);
                    p_frag[kk][3] = pack_bf16x2_rn(p2, p3);
                }
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            l0 += rl0;
            l1 += rl1;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    const int vr = kk * 16 + (lane & 15);
                    unsigned vb0, vb1;
                    ldmatrix_x2_t(vb0, vb1, smem_addr(sV + swz256b(vr, dn)));
                    mma_bf16(O[dn][0], O[dn][1], O[dn][2], O[dn][3], p_frag[kk][0], p_frag[kk][1],
                             p_frag[kk][2], p_frag[kk][3], vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    pdl_trigger();
    if (!t_valid) return;
    float* d0 = split_ws +
                static_cast<std::size_t>((my_t * kQHeads + qh0) * splits + split) * kSplitStride;
    float* d1 = split_ws +
                static_cast<std::size_t>((my_t * kQHeads + qh1) * splits + split) * kSplitStride;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        const int c0 = dn * 8 + tc * 2;
        d0[c0]       = O[dn][0];
        d0[c0 + 1]   = O[dn][1];
        d1[c0]       = O[dn][2];
        d1[c0 + 1]   = O[dn][3];
    }
    if (tc == 0) {
        d0[kD]     = m0;
        d0[kD + 1] = l0;
        d1[kD]     = m1;
        d1[kD + 1] = l1;
    }
}

std::int32_t choose_decode_splits(std::int32_t T, bool is_global) {
    if (T == 1) return is_global ? 32 : 16;
    const std::int32_t t_blocks  = div_up(T, 4);
    const std::int32_t base_ctas = kKvHeads * t_blocks; // 2, 4, 6, or 8
    const int sms                = current_device_sm_count();
    const std::int32_t target    = (sms > 0) ? static_cast<std::int32_t>(sms) : 128;
    std::int32_t splits          = target / base_ctas;
    if (!is_global && splits > 42) splits = 42;
    if (splits > kAttnMaxDecodeSplits) splits = kAttnMaxDecodeSplits;
    if (splits < 8) splits = 8;
    return splits;
}

template <KvSourceMode Mode>
void launch_decode_gqa16(const __nv_bfloat16* q, const SwaKvLayer& swa, const GlobalKvLayer& gkv,
                         std::int32_t T, std::int32_t pos0_host, const std::int32_t* pos0_dev,
                         std::int32_t splits, float* decode_ws, cudaStream_t stream,
                         const std::uint16_t* tree_mask_dev, const std::int8_t* tree_depth_dev) {
    const dim3 split_grid{unsigned(splits), unsigned(kKvHeads), unsigned(div_up(T, 4))};
    CUDA_CHECK(pdl_launch(attn_decode_gqa16_mma_split_kernel<Mode>, split_grid, dim3(128), 0,
                          stream, q, swa, gkv, T, pos0_host, pos0_dev, splits, decode_ws,
                          tree_mask_dev, tree_depth_dev));
}

// 1 CTA per layer (52 CTAs total): loads all accepted rows [1..accepted] into SMEM first,
// __syncthreads(), then writes compacted slots pos0 + d -> ZERO RAW hazard across every layer!
__global__ __launch_bounds__(128) void compact_tree_kv_kernel(
    KvLayerTable layers, const std::int32_t* __restrict__ pos0_dev,
    const std::int32_t* __restrict__ accepted_dev, const std::int32_t* __restrict__ path_dev) {
    __shared__ __align__(16) unsigned char s_buf[16384]; // >= 15 * 2 * 256 * 2 = 15360 B
    __shared__ std::int32_t s_path[16];
    __shared__ int s_need;

    const int layer = static_cast<int>(blockIdx.x); // 0..38 = local SWA, 39..51 = global NoPE
    const int tid   = static_cast<int>(threadIdx.x);

    pdl_wait();
    const std::int32_t acc  = *pdl_coherent(accepted_dev);
    const std::int32_t pos0 = *pdl_coherent(pos0_dev);
    if (tid == 0) {
        int need = 0;
        for (int d = 1; d <= acc && d < 16; ++d) {
            const int src = pdl_coherent(path_dev)[d];
            s_path[d]     = src;
            if (src != d) need = 1;
        }
        s_need = need;
    }
    __syncthreads();
    if (!s_need || acc <= 0) {
        pdl_trigger();
        return;
    }

    if (layer < 39) {
        const SwaKvLayer& swa = layers.swa[layer];
        // Each row = 2 kv_heads * 128 BF16 = 512 B (32 uint4s). K then V = 64 uint4s/row.
        uint4* sk = reinterpret_cast<uint4*>(s_buf);
        uint4* sv = sk + 15 * 32;
        for (int d = 1; d <= acc && d < 16; ++d) {
            const std::int32_t sslot = (pos0 + s_path[d]) & kSwaMask;
            const uint4* rk = reinterpret_cast<const uint4*>(
                swa.k_ring + static_cast<std::size_t>(sslot) * dims::kKvDim);
            const uint4* rv = reinterpret_cast<const uint4*>(
                swa.v_ring + static_cast<std::size_t>(sslot) * dims::kKvDim);
            if (tid < 32) {
                sk[(d - 1) * 32 + tid] = rk[tid];
                sv[(d - 1) * 32 + tid] = rv[tid];
            }
        }
        __syncthreads();
        for (int d = 1; d <= acc && d < 16; ++d) {
            const std::int32_t dslot = (pos0 + d) & kSwaMask;
            uint4* wk = reinterpret_cast<uint4*>(
                swa.k_ring + static_cast<std::size_t>(dslot) * dims::kKvDim);
            uint4* wv = reinterpret_cast<uint4*>(
                swa.v_ring + static_cast<std::size_t>(dslot) * dims::kKvDim);
            if (tid < 32) {
                wk[tid] = sk[(d - 1) * 32 + tid];
                wv[tid] = sv[(d - 1) * 32 + tid];
            }
        }
    } else {
        const GlobalKvLayer& gkv = layers.global[layer - 39];
        if (gkv.format == KvCacheStorage::NVFP4) {
            // Each head row: 64B codes (4 uint4s) + 8B scales (1 uint64). 2 heads per token.
            auto* sk_c = reinterpret_cast<uint4*>(s_buf);
            auto* sv_c = sk_c + 15 * 8;
            auto* sk_s = reinterpret_cast<std::uint64_t*>(sv_c + 15 * 8);
            auto* sv_s = sk_s + 15 * 2;
            for (int d = 1; d <= acc && d < 16; ++d) {
                const int src_pos = pos0 + s_path[d];
                for (int h = 0; h < 2; ++h) {
                    const std::int64_t coff = global_kv_offset<kKvNvfp4CodeBytes>(src_pos, h, 0);
                    const std::int64_t soff = global_kv_offset<kKvNvfp4Groups>(src_pos, h, 0);
                    if (tid < 4) {
                        sk_c[(d - 1) * 8 + h * 4 + tid] =
                            reinterpret_cast<const uint4*>(gkv.k_codes + coff)[tid];
                        sv_c[(d - 1) * 8 + h * 4 + tid] =
                            reinterpret_cast<const uint4*>(gkv.v_codes + coff)[tid];
                    }
                    if (tid == 0) {
                        sk_s[(d - 1) * 2 + h] =
                            *reinterpret_cast<const std::uint64_t*>(gkv.k_scales + soff);
                        sv_s[(d - 1) * 2 + h] =
                            *reinterpret_cast<const std::uint64_t*>(gkv.v_scales + soff);
                    }
                }
            }
            __syncthreads();
            for (int d = 1; d <= acc && d < 16; ++d) {
                const int dst_pos = pos0 + d;
                for (int h = 0; h < 2; ++h) {
                    const std::int64_t coff = global_kv_offset<kKvNvfp4CodeBytes>(dst_pos, h, 0);
                    const std::int64_t soff = global_kv_offset<kKvNvfp4Groups>(dst_pos, h, 0);
                    if (tid < 4) {
                        reinterpret_cast<uint4*>(gkv.k_codes + coff)[tid] =
                            sk_c[(d - 1) * 8 + h * 4 + tid];
                        reinterpret_cast<uint4*>(gkv.v_codes + coff)[tid] =
                            sv_c[(d - 1) * 8 + h * 4 + tid];
                    }
                    if (tid == 0) {
                        *reinterpret_cast<std::uint64_t*>(gkv.k_scales + soff) =
                            sk_s[(d - 1) * 2 + h];
                        *reinterpret_cast<std::uint64_t*>(gkv.v_scales + soff) =
                            sv_s[(d - 1) * 2 + h];
                    }
                }
            }
        } else {
            uint4* sk = reinterpret_cast<uint4*>(s_buf);
            uint4* sv = sk + 15 * 32;
            for (int d = 1; d <= acc && d < 16; ++d) {
                const int src_pos = pos0 + s_path[d];
                for (int h = 0; h < 2; ++h) {
                    const std::int64_t off = global_kv_offset<kGlobalKvHeadDim>(src_pos, h, 0);
                    if (tid < 16) {
                        sk[(d - 1) * 32 + h * 16 + tid] =
                            reinterpret_cast<const uint4*>(gkv.k_bf16 + off)[tid];
                        sv[(d - 1) * 32 + h * 16 + tid] =
                            reinterpret_cast<const uint4*>(gkv.v_bf16 + off)[tid];
                    }
                }
            }
            __syncthreads();
            for (int d = 1; d <= acc && d < 16; ++d) {
                const int dst_pos = pos0 + d;
                for (int h = 0; h < 2; ++h) {
                    const std::int64_t off = global_kv_offset<kGlobalKvHeadDim>(dst_pos, h, 0);
                    if (tid < 16) {
                        reinterpret_cast<uint4*>(gkv.k_bf16 + off)[tid] =
                            sk[(d - 1) * 32 + h * 16 + tid];
                        reinterpret_cast<uint4*>(gkv.v_bf16 + off)[tid] =
                            sv[(d - 1) * 32 + h * 16 + tid];
                    }
                }
            }
        }
    }
    pdl_trigger();
}

} // namespace

std::size_t attention_decode_workspace_bytes(std::int32_t max_T) noexcept {
    return static_cast<std::size_t>(max_T) * kQHeads * kAttnMaxDecodeSplits * kSplitStride *
           sizeof(float);
}

void compact_tree_kv_cache(const KvLayerTable& layers, const std::int32_t* pos0_dev,
                           const std::int32_t* accepted_dev, const std::int32_t* path_dev,
                           cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(compact_tree_kv_kernel, dim3(52), dim3(128), 0, stream, layers, pos0_dev,
                          accepted_dev, path_dev));
}

void attention_local_swa(const __nv_bfloat16* q, const __nv_bfloat16* k_chunk,
                         const __nv_bfloat16* v_chunk, const __nv_bfloat16* gate,
                         const SwaKvLayer& swa, std::int32_t T, std::int32_t pos0_host,
                         const std::int32_t* pos0_dev, __nv_bfloat16* attn_out, float* decode_ws,
                         cudaStream_t stream, const std::uint16_t* tree_mask_dev,
                         const std::int8_t* tree_depth_dev) {
    if (T <= 0) return;
    if (k_chunk == nullptr || pos0_dev != nullptr) {
        if (decode_ws == nullptr) {
            throw std::invalid_argument("attention_local_swa: decode_ws required for decode/verify");
        }
        const std::int32_t splits = choose_decode_splits(T, false);
        launch_decode_gqa16<KvSourceMode::SwaBf16>(q, swa, GlobalKvLayer{}, T, pos0_host, pos0_dev,
                                                   splits, decode_ws, stream, tree_mask_dev,
                                                   tree_depth_dev);
        const dim3 merge_grid{unsigned(kQHeads), unsigned(T)};
        CUDA_CHECK(pdl_launch(attn_decode_merge_gate_kernel, merge_grid, dim3(128), 0, stream,
                              decode_ws, gate, splits, attn_out));
        return;
    }

    const dim3 grid(unsigned(div_up(T, 4)), unsigned(kKvHeads));
    attn_prefill_gqa16_kernel<KvSourceMode::SwaBf16><<<grid, 128, 0, stream>>>(
        q, k_chunk, v_chunk, gate, swa, GlobalKvLayer{}, T, pos0_host, attn_out);
    CUDA_CHECK(cudaGetLastError());
}

void attention_global_nope(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                           const GlobalKvLayer& global_kv, std::int32_t T, std::int32_t pos0_host,
                           const std::int32_t* pos0_dev, __nv_bfloat16* attn_out, float* decode_ws,
                           cudaStream_t stream, const std::uint16_t* tree_mask_dev,
                           const std::int8_t* tree_depth_dev) {
    if (T <= 0) return;
    const bool is_nvfp4 = (global_kv.format == KvCacheStorage::NVFP4);
    if (T <= 16 || pos0_dev != nullptr) {
        if (decode_ws == nullptr) {
            throw std::invalid_argument("attention_global_nope: decode_ws required for decode/verify");
        }
        const std::int32_t splits = choose_decode_splits(T, true);
        if (is_nvfp4) {
            launch_decode_gqa16<KvSourceMode::GlobalNvfp4>(q, SwaKvLayer{}, global_kv, T, pos0_host,
                                                           pos0_dev, splits, decode_ws, stream,
                                                           tree_mask_dev, tree_depth_dev);
        } else {
            launch_decode_gqa16<KvSourceMode::GlobalBf16>(q, SwaKvLayer{}, global_kv, T, pos0_host,
                                                          pos0_dev, splits, decode_ws, stream,
                                                          tree_mask_dev, tree_depth_dev);
        }
        const dim3 merge_grid{unsigned(kQHeads), unsigned(T)};
        CUDA_CHECK(pdl_launch(attn_decode_merge_gate_kernel, merge_grid, dim3(128), 0, stream,
                              decode_ws, gate, splits, attn_out));
        return;
    }

    const dim3 grid(unsigned(div_up(T, 4)), unsigned(kKvHeads));
    if (is_nvfp4) {
        attn_prefill_gqa16_kernel<KvSourceMode::GlobalNvfp4><<<grid, 128, 0, stream>>>(
            q, nullptr, nullptr, gate, SwaKvLayer{}, global_kv, T, pos0_host, attn_out);
    } else {
        attn_prefill_gqa16_kernel<KvSourceMode::GlobalBf16><<<grid, 128, 0, stream>>>(
            q, nullptr, nullptr, gate, SwaKvLayer{}, global_kv, T, pos0_host, attn_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mengine::kernels
