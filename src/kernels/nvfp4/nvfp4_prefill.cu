#include "kernels/nvfp4/nvfp4.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace mengine::kernels {

namespace detail {

enum class Nvfp4OutMode : int {
    Bf16RowMajor = 0,
    SwiGluInterleaved = 1,
    QkvgSplit = 2,
    Fp32LogitsSoftcap = 3,
};

struct OutputTargets {
    __nv_bfloat16* bf16  = nullptr;
    __nv_bfloat16* q     = nullptr;
    __nv_bfloat16* k     = nullptr;
    __nv_bfloat16* v     = nullptr;
    __nv_bfloat16* gate  = nullptr;
    float* fp32          = nullptr;
    float output_mult    = 1.0f;
    float softcap        = 0.0f;
};

} // namespace detail

namespace {

using detail::Nvfp4OutMode;
using detail::OutputTargets;

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src, int src_bytes = 8) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(smem_addr(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src, int src_bytes = 4) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(smem_addr(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

// ------------------------------------------------------------------ Shared Epilogue Helper
// Writes TM=64 x TN=128 (or 64 cols for SwiGLU) FP32 accumulators through SMEM as coalesced uint4.
template <Nvfp4OutMode Mode>
__device__ __forceinline__ void store_tile_epilogue(unsigned char* smem_base,
                                                    const float (&acc)[2][4][4], int m0, int n0,
                                                    int T, int N, int wm_base, int wn_base, int mg,
                                                    int mc, int tid, const float* row_scale_a,
                                                    float w_scale2, const OutputTargets& out) {
    constexpr int kTM      = 64;
    constexpr int kTN      = 128;
    constexpr int kOutCols = (Mode == Nvfp4OutMode::SwiGluInterleaved) ? (kTN / 2) : kTN;
    auto* out_smem         = reinterpret_cast<std::uint16_t*>(smem_base);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int local_row = wm_base + mt * 16 + mg + half * 8;
            const int tok       = m0 + local_row;
            if (tok >= T) continue;
            const float sc = w_scale2 * (row_scale_a ? row_scale_a[tok] : 1.0f);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cl   = wn_base + nt * 8 + mc * 2;
                const float c0 = acc[mt][nt][2 * half + 0] * sc;
                const float c1 = acc[mt][nt][2 * half + 1] * sc;
                if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
                    const float v = (c0 / (1.0f + __expf(-c0))) * c1;
                    out_smem[local_row * kOutCols + (cl >> 1)] = f2bf_bits(v);
                } else {
                    *reinterpret_cast<std::uint32_t*>(out_smem + local_row * kOutCols + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
    __syncthreads();

    constexpr int kVecsPerRow = kOutCols / 8; // 8 (SwiGLU) or 16 (standard) uint4s/row
    constexpr int kTotalVecs  = kTM * kVecsPerRow;
    for (int idx = tid; idx < kTotalVecs; idx += 256) {
        const int local_row = idx / kVecsPerRow;
        const int tok       = m0 + local_row;
        if (tok >= T) continue;
        const int vec = idx - local_row * kVecsPerRow;
        const uint4 v = reinterpret_cast<const uint4*>(out_smem + local_row * kOutCols)[vec];
        if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
            const int out_n = N >> 1;
            *reinterpret_cast<uint4*>(out.bf16 + static_cast<std::size_t>(tok) * out_n +
                                      (n0 >> 1) + vec * 8) = v;
        } else if constexpr (Mode == Nvfp4OutMode::Bf16RowMajor) {
            *reinterpret_cast<uint4*>(out.bf16 + static_cast<std::size_t>(tok) * N + n0 +
                                      vec * 8) = v;
        } else if constexpr (Mode == Nvfp4OutMode::QkvgSplit) {
            // Every Q/K/V/Gate boundary (4096, 4352, 4608, 8704) is a multiple of 128 = kTN!
            if (n0 < dims::kQDim) {
                *reinterpret_cast<uint4*>(out.q + static_cast<std::size_t>(tok) * dims::kQDim +
                                          n0 + vec * 8) = v;
            } else if (n0 < dims::kQDim + dims::kKvDim) {
                *reinterpret_cast<uint4*>(out.k + static_cast<std::size_t>(tok) * dims::kKvDim +
                                          (n0 - dims::kQDim) + vec * 8) = v;
            } else if (n0 < dims::kQDim + 2 * dims::kKvDim) {
                *reinterpret_cast<uint4*>(out.v + static_cast<std::size_t>(tok) * dims::kKvDim +
                                          (n0 - dims::kQDim - dims::kKvDim) + vec * 8) = v;
            } else {
                *reinterpret_cast<uint4*>(
                    out.gate + static_cast<std::size_t>(tok) * dims::kGateDim +
                    (n0 - dims::kQDim - 2 * dims::kKvDim) + vec * 8) = v;
            }
        }
    }
}

// L2-friendly CTA tile swizzle: sweeps all M-tiles across a strip of kGroupN=8 adjacent N-tiles
// (1024 weight rows = 3.4-10.2 MB) before advancing to the next N-strip, keeping both the active
// weight strip and activations resident in L2 instead of re-streaming 150 MB weights per M-tile!
__device__ __forceinline__ void swizzle_mn_tile(int n_tiles, int m_tiles, int& nt_out, int& mt_out) {
    constexpr int kGroupN = 8;
    const int linear      = static_cast<int>(blockIdx.y) * n_tiles + static_cast<int>(blockIdx.x);
    const int group_ctas  = kGroupN * m_tiles;
    const int group_id    = linear / group_ctas;
    const int first_n     = group_id * kGroupN;
    const int group_n     = min(kGroupN, n_tiles - first_n);
    const int in_group    = linear - group_id * group_ctas;
    mt_out                = in_group / group_n;
    nt_out                = first_n + (in_group - mt_out * group_n);
}

// ------------------------------------------------------------------ Multi-Arch W4A16 BF16-MMA GEMM
// Works on sm_86, sm_89, sm_120a, sm_121a.
// TM=64, TN=128, BK=64, 3 stages, 8 warps (2 M-warps x 4 N-warps), 38.4 KB SMEM -> 2 CTAs/SM.
constexpr int kA16TM     = 64;
constexpr int kA16TN     = 128;
constexpr int kA16BK     = 64;
constexpr int kA16Stages = 3;
constexpr int kA16ABytes = kA16TM * kA16BK * 2;    // 8192 B (64 rows x 8 uint4s)
constexpr int kA16WBytes = kA16TN * (kA16BK / 2);  // 4096 B (128 rows x 32 B)
constexpr int kA16SBytes = kA16TN * (kA16BK / 16); // 512 B (128 rows x 4 B)
constexpr int kA16Smem   = kA16Stages * (kA16ABytes + kA16WBytes + kA16SBytes); // 38400 B

__device__ __forceinline__ int swz128b(int row, int seg16) {
    // 8 16-byte segments per row (128 B = 64 BF16s): XOR with row & 7 eliminates SMEM bank conflicts.
    return row * 128 + ((seg16 ^ (row & 7)) << 4);
}

template <Nvfp4OutMode Mode>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a16_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float scale2, std::int32_t T, std::int32_t N,
    std::int32_t K, OutputTargets out) {
    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    int nt_cta = 0, mt_cta = 0;
    swizzle_mn_tile(n_tiles, m_tiles, nt_cta, mt_cta);
    const int n0 = nt_cta * kA16TN;
    const int m0 = mt_cta * kA16TM;
    if (n0 >= N || m0 >= T) return;

    __shared__ __align__(128) unsigned char smem[kA16Smem];
    unsigned char* a_smem  = smem;
    unsigned char* w_smem  = a_smem + kA16Stages * kA16ABytes;
    unsigned char* ws_smem = w_smem + kA16Stages * kA16WBytes;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int wm   = warp >> 2; // 0..1 (32 rows each)
    const int wn   = warp & 3;  // 0..3 (32 cols each)

    const int k_tiles             = K / kA16BK;
    const int code_row            = K >> 1;
    const int scale_row           = K >> 4;
    const bool reuse_weights      = (m_tiles > 1);
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    const std::uint64_t pol_norm  = l2::policy<l2::Evict::normal>();

    // Thread staging coordinates:
    // A: 64 rows x 8 segments (16B) = 512 loads -> 2 loads/thread
    const int ar0 = tid >> 3;        // 0..31
    const int ac  = tid & 7;         // 0..7
    const int ar1 = ar0 + 32;        // 32..63
    // W: 128 rows x 2 segments (16B) = 256 loads -> 1 load/thread
    const int wr  = tid >> 1;        // 0..127
    const int wc  = tid & 1;         // 0..1

    auto stage_tile = [&](int stage, int kt) {
        unsigned char* as  = a_smem + stage * kA16ABytes;
        unsigned char* ws  = w_smem + stage * kA16WBytes;
        unsigned char* scs = ws_smem + stage * kA16SBytes;

        const int k_bf16 = kt * kA16BK + ac * 8;
        const int t0     = m0 + ar0;
        const int t1     = m0 + ar1;
        cp_async16(as + swz128b(ar0, ac),
                   x + static_cast<std::size_t>(t0 < T ? t0 : 0) * K + k_bf16,
                   t0 < T ? 16 : 0);
        cp_async16(as + swz128b(ar1, ac),
                   x + static_cast<std::size_t>(t1 < T ? t1 : 0) * K + k_bf16,
                   t1 < T ? 16 : 0);

        const int k_code = kt * (kA16BK / 2) + wc * 16;
        if (reuse_weights) {
            l2::cp_async16<l2::Evict::normal>(
                ws + wr * (kA16BK / 2) + wc * 16,
                codes + static_cast<std::size_t>(n0 + wr) * code_row + k_code, pol_norm);
        } else {
            l2::cp_async16<l2::Evict::first>(
                ws + wr * (kA16BK / 2) + wc * 16,
                codes + static_cast<std::size_t>(n0 + wr) * code_row + k_code, pol_first);
        }

        if (tid < kA16TN) {
            cp_async4(scs + tid * 4,
                      scales + static_cast<std::size_t>(n0 + tid) * scale_row + kt * 4, 4);
        }
        cp_commit();
    };

#pragma unroll
    for (int s = 0; s < kA16Stages - 1; ++s) {
        if (s < k_tiles) stage_tile(s, s);
    }

    float acc[2][4][4] = {};
    const int wm_base  = wm * 32;
    const int wn_base  = wn * 32;
    int stage          = 0;
    int preload_stage  = kA16Stages - 1;

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int preload_kt = kt + (kA16Stages - 1);
        if (preload_kt < k_tiles) {
            stage_tile(preload_stage, preload_kt);
            cp_wait<kA16Stages - 1>();
        } else if (kt + 1 < k_tiles) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const unsigned char* as  = a_smem + stage * kA16ABytes;
        const unsigned char* ws  = w_smem + stage * kA16WBytes;
        const unsigned char* scs = ws_smem + stage * kA16SBytes;

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned a_frag[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r   = wm_base + mt * 16 + (lane & 15);
                const int seg = kk * 2 + (lane >> 4);
                ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            smem_addr(as + swz128b(r, seg)));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int wrow          = wn_base + nt * 8 + mg;
                const std::uint8_t* wptr = ws + wrow * 32 + kk * 8;
                const std::uint8_t b_lo = wptr[mc];
                const std::uint8_t b_hi = wptr[mc + 4];
                std::uint32_t b0, b1;
                bf16x2_from_e2m1x2_pair(b_lo, b_hi, b0, b1);
                const float sf = float2_from_e4m3x2(static_cast<std::uint16_t>(scs[wrow * 4 + kk])).x;
                const __nv_bfloat162 sc2 = __float2bfloat162_rn(sf);
                const __nv_bfloat162 c0  = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc2);
                const __nv_bfloat162 c1  = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc2);
                b0 = *reinterpret_cast<const std::uint32_t*>(&c0);
                b1 = *reinterpret_cast<const std::uint32_t*>(&c1);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                             a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b0, b1);
                }
            }
        }

        __syncthreads();
        if (++stage == kA16Stages) stage = 0;
        if (++preload_stage == kA16Stages) preload_stage = 0;
    }

    store_tile_epilogue<Mode>(smem, acc, m0, n0, T, N, wm_base, wn_base, mg, mc, tid, nullptr,
                              scale2, out);
}

// ------------------------------------------------------------------ Blackwell Native NVFP4 MMA
// 1-term W4A4 (exact QAT MLP recipe: dynamic per-token scale2 = amax / 2688.0, block-16 E4M3)
// and 2-term residual W4A16 (for attention prefill on Blackwell sm_100+).

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <bool TwoTerm>
__global__ __launch_bounds__(256) void quantize_act_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t T, std::int32_t K,
    std::uint8_t* __restrict__ c_hi, std::uint8_t* __restrict__ c_lo,
    std::uint8_t* __restrict__ s_hi, std::uint8_t* __restrict__ s_lo,
    float* __restrict__ scale2) {
    // When dynamic SMEM is non-zero (K * 2 <= 40960 B, true for K=4096, 6656, 19968!),
    // cache the entire BF16 row once in SMEM so pass 2 never re-reads 163 MB from DRAM on pp4096!
    extern __shared__ __align__(16) __nv_bfloat16 row_smem[];
    __shared__ float wmax[8];
    const int row    = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int blocks = K >> 4; // K / 16
    const bool use_smem = (K <= 20480);

    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* srow = pdl_coherent(src) + static_cast<std::size_t>(row) * K;
    float local_max           = 0.0f;
    for (int b = tid; b < blocks; b += 256) {
        const uint4* p  = reinterpret_cast<const uint4*>(srow + (b << 4));
        const uint4 q0  = p[0];
        const uint4 q1  = p[1];
        if (use_smem) {
            auto* sp = reinterpret_cast<uint4*>(row_smem + (b << 4));
            sp[0]    = q0;
            sp[1]    = q1;
        }
        const std::uint32_t ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fmaxf(fabsf(bf_lo(ws[i])), fabsf(bf_hi(ws[i]))));
        }
    }
    const float wm = warp_max_f(local_max);
    if (lane == 0) wmax[warp] = wm;
    __syncthreads();
    float rmax = (lane < 8) ? wmax[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    rmax = __shfl_sync(0xffffffffu, rmax, 0);

    const float s2 = rmax > 0.0f ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) scale2[row] = s2;

    const std::size_t crow_off = static_cast<std::size_t>(row) * (K >> 1);
    const std::size_t srow_off = static_cast<std::size_t>(row) * blocks;
    const __nv_bfloat16* read_base = use_smem ? row_smem : srow;

    for (int b = tid; b < blocks; b += 256) {
        const uint4* p            = reinterpret_cast<const uint4*>(read_base + (b << 4));
        const uint4 q0            = p[0];
        const uint4 q1            = p[1];
        const std::uint32_t ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float v[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i + 0] = bf_lo(ws[i]);
            v[2 * i + 1] = bf_hi(ws[i]);
            bmax         = fmaxf(bmax, fmaxf(fabsf(v[2 * i + 0]), fabsf(v[2 * i + 1])));
        }
        const float raw_hi     = (s2 > 0.0f && bmax > 0.0f) ? fmaxf(0x1p-9f, bmax / (6.0f * s2)) : 0.0f;
        const std::uint8_t sh  = __nv_cvt_float_to_fp8(raw_hi, __NV_SATFINITE, __NV_E4M3);
        s_hi[srow_off + b]     = sh;
        const float eff_hi     = float2_from_e4m3x2(static_cast<std::uint16_t>(sh)).x * s2;
        const float inv_hi     = eff_hi > 0.0f ? (1.0f / eff_hi) : 0.0f;

        std::uint8_t bhi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            bhi[i] = quant_e2m1_pair(v[2 * i] * inv_hi, v[2 * i + 1] * inv_hi);
        }
        uint2 out_hi;
        std::memcpy(&out_hi, bhi, 8);
        *reinterpret_cast<uint2*>(c_hi + crow_off + b * 8) = out_hi;

        if constexpr (TwoTerm) {
            float rem[16];
            float rmax_b = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t dec_u = bf16x2_from_e2m1x2(bhi[i]);
                const float2 dq = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dec_u));
                rem[2 * i + 0]  = v[2 * i + 0] - dq.x * eff_hi;
                rem[2 * i + 1]  = v[2 * i + 1] - dq.y * eff_hi;
                rmax_b          = fmaxf(rmax_b, fmaxf(fabsf(rem[2 * i + 0]), fabsf(rem[2 * i + 1])));
            }
            const float raw_lo    = (s2 > 0.0f && rmax_b > 0.0f) ? fmaxf(0x1p-9f, rmax_b / (6.0f * s2)) : 0.0f;
            const std::uint8_t sl = __nv_cvt_float_to_fp8(raw_lo, __NV_SATFINITE, __NV_E4M3);
            s_lo[srow_off + b]    = sl;
            const float eff_lo    = float2_from_e4m3x2(static_cast<std::uint16_t>(sl)).x * s2;
            const float inv_lo    = eff_lo > 0.0f ? (1.0f / eff_lo) : 0.0f;
            std::uint8_t blo[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                blo[i] = quant_e2m1_pair(rem[2 * i] * inv_lo, rem[2 * i + 1] * inv_lo);
            }
            uint2 out_lo;
            std::memcpy(&out_lo, blo, 8);
            *reinterpret_cast<uint2*>(c_lo + crow_off + b * 8) = out_lo;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define MENGINE_HAS_DEVICE_NVFP4 1
#else
#define MENGINE_HAS_DEVICE_NVFP4 0
#endif

constexpr int kFp4TM      = 64;
constexpr int kFp4TN      = 128;
constexpr int kFp4BK      = 128;
constexpr int kFp4ABytes  = kFp4TM * (kFp4BK / 2);  // 4096 B
constexpr int kFp4WBytes  = kFp4TN * (kFp4BK / 2);  // 8192 B
constexpr int kFp4SaBytes = kFp4TM * (kFp4BK / 16); // 512 B
constexpr int kFp4SwBytes = kFp4TN * (kFp4BK / 16); // 1024 B

__device__ __forceinline__ int swz64b(int row, int seg16) {
    // 4 16-byte segments per row (64 B = 128 E2M1 codes): XOR with row & 3.
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

template <bool TwoTerm, Nvfp4OutMode Mode>
__global__ __launch_bounds__(256, 2) void nvfp4_mma_gemm_blackwell_kernel(
    const std::uint8_t* __restrict__ a_hi, const std::uint8_t* __restrict__ a_lo,
    const std::uint8_t* __restrict__ s_hi, const std::uint8_t* __restrict__ s_lo,
    const float* __restrict__ a_s2, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, float w_scale2, std::int32_t T, std::int32_t N,
    std::int32_t K, OutputTargets out) {
#if MENGINE_HAS_DEVICE_NVFP4
    // 3 stages for 1-term W4A4 (41.5 KB <= 48 KB -> 2 CTAs/SM); 2 stages for 2-term W4A8 (36.9 KB).
    constexpr int kStages = TwoTerm ? 2 : 3;
    constexpr int kSmemBytes =
        kStages * ((TwoTerm ? 2 : 1) * kFp4ABytes + kFp4WBytes +
                   (TwoTerm ? 2 : 1) * kFp4SaBytes + kFp4SwBytes);
    __shared__ __align__(128) unsigned char smem[kSmemBytes];

    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    int nt_cta = 0, mt_cta = 0;
    swizzle_mn_tile(n_tiles, m_tiles, nt_cta, mt_cta);
    const int n0 = nt_cta * kFp4TN;
    const int m0 = mt_cta * kFp4TM;
    if (n0 >= N || m0 >= T) return;

    unsigned char* ahi_smem  = smem;
    unsigned char* alo_smem  = TwoTerm ? (ahi_smem + kStages * kFp4ABytes) : nullptr;
    unsigned char* w_smem    = ahi_smem + (TwoTerm ? 2 : 1) * kStages * kFp4ABytes;
    unsigned char* schi_smem = w_smem + kStages * kFp4WBytes;
    unsigned char* sclo_smem = TwoTerm ? (schi_smem + kStages * kFp4SaBytes) : nullptr;
    unsigned char* scw_smem  = schi_smem + (TwoTerm ? 2 : 1) * kStages * kFp4SaBytes;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;

    const int ks_total            = K / kFp4BK;
    const int code_row            = K >> 1;
    const int scale_row           = K >> 4;
    const bool reuse_weights      = (m_tiles > 1);
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    const std::uint64_t pol_norm  = l2::policy<l2::Evict::normal>();

    const int ar      = tid >> 2;  // 0..63
    const int ac      = tid & 3;   // 0..3
    const int wr1     = ar + 64;   // 64..127
    const int tok_a   = m0 + ar;
    const bool a_in   = tok_a < T;
    const int sc_a_r  = tid & 63;
    const int sc_a_t  = m0 + sc_a_r;
    const int sc_w_r  = tid - 128;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* ahis  = ahi_smem + stage * kFp4ABytes;
        unsigned char* ws_p  = w_smem + stage * kFp4WBytes;
        unsigned char* schis = schi_smem + stage * kFp4SaBytes;
        unsigned char* scws  = scw_smem + stage * kFp4SwBytes;

        const int koff       = ks * (kFp4BK / 2) + ac * 16;
        const std::size_t ao = static_cast<std::size_t>(a_in ? tok_a : 0) * code_row + koff;
        cp_async16(ahis + swz64b(ar, ac), a_hi + ao, a_in ? 16 : 0);
        if constexpr (TwoTerm) {
            unsigned char* alos = alo_smem + stage * kFp4ABytes;
            cp_async16(alos + swz64b(ar, ac), a_lo + ao, a_in ? 16 : 0);
        }
        if (reuse_weights) {
            l2::cp_async16<l2::Evict::normal>(
                ws_p + swz64b(ar, ac),
                w_codes + static_cast<std::size_t>(n0 + ar) * code_row + koff, pol_norm);
            l2::cp_async16<l2::Evict::normal>(
                ws_p + swz64b(wr1, ac),
                w_codes + static_cast<std::size_t>(n0 + wr1) * code_row + koff, pol_norm);
        } else {
            l2::cp_async16<l2::Evict::first>(
                ws_p + swz64b(ar, ac),
                w_codes + static_cast<std::size_t>(n0 + ar) * code_row + koff, pol_first);
            l2::cp_async16<l2::Evict::first>(
                ws_p + swz64b(wr1, ac),
                w_codes + static_cast<std::size_t>(n0 + wr1) * code_row + koff, pol_first);
        }

        if (tid < 64) {
            cp_async8(schis + sc_a_r * 8,
                      s_hi + static_cast<std::size_t>(sc_a_t < T ? sc_a_t : 0) * scale_row + ks * 8,
                      sc_a_t < T ? 8 : 0);
        } else if (tid < 128) {
            if constexpr (TwoTerm) {
                unsigned char* sclos = sclo_smem + stage * kFp4SaBytes;
                cp_async8(sclos + sc_a_r * 8,
                          s_lo + static_cast<std::size_t>(sc_a_t < T ? sc_a_t : 0) * scale_row +
                              ks * 8,
                          sc_a_t < T ? 8 : 0);
            }
        } else {
            cp_async8(scws + sc_w_r * 8,
                      w_scales + static_cast<std::size_t>(n0 + sc_w_r) * scale_row + ks * 8, 8);
        }
        cp_commit();
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < ks_total) stage_tile(s, s);
    }

    float acc[2][4][4] = {};
    const int wm_base  = wm * 32;
    const int wn_base  = wn * 32;
    int stage          = 0;
    int preload_stage  = kStages - 1;

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int preload_ks = ks + (kStages - 1);
        if (preload_ks < ks_total) {
            stage_tile(preload_stage, preload_ks);
            cp_wait<kStages - 1>();
        } else if (kStages == 3 && ks + 1 < ks_total) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const unsigned char* ahis  = ahi_smem + stage * kFp4ABytes;
        const unsigned char* alos  = TwoTerm ? (alo_smem + stage * kFp4ABytes) : nullptr;
        const unsigned char* ws_p  = w_smem + stage * kFp4WBytes;
        const unsigned char* schis = schi_smem + stage * kFp4SaBytes;
        const unsigned char* sclos = TwoTerm ? (sclo_smem + stage * kFp4SaBytes) : nullptr;
        const unsigned char* scws  = scw_smem + stage * kFp4SwBytes;

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ahi[2][4], alo[2][4], sfhi[2], sflo[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r   = wm_base + mt * 16 + (lane & 15);
                const int seg = kk * 2 + (lane >> 4);
                ldmatrix_x4(ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                            smem_addr(ahis + swz64b(r, seg)));
                const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                sfhi[mt]     = *reinterpret_cast<const unsigned*>(schis + sr);
                if constexpr (TwoTerm) {
                    ldmatrix_x4(alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                smem_addr(alos + swz64b(r, seg)));
                    sflo[mt] = *reinterpret_cast<const unsigned*>(sclos + sr);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br   = wn_base + nt * 8 + (lane & 7);
                const int bseg = kk * 2 + ((lane >> 3) & 1);
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(ws_p + swz64b(br, bseg)));
                const unsigned sfb =
                    *reinterpret_cast<const unsigned*>(scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                   ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b0, b1,
                                   sfhi[mt], sfb);
                    if constexpr (TwoTerm) {
                        mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                       acc[mt][nt][3], alo[mt][0], alo[mt][1], alo[mt][2],
                                       alo[mt][3], b0, b1, sflo[mt], sfb);
                    }
                }
            }
        }

        __syncthreads();
        if (++stage == kStages) stage = 0;
        if (++preload_stage == kStages) preload_stage = 0;
    }

    store_tile_epilogue<Mode>(smem, acc, m0, n0, T, N, wm_base, wn_base, mg, mc, tid, a_s2,
                              w_scale2, out);
#else
    static_cast<void>(a_hi);
    static_cast<void>(a_lo);
    static_cast<void>(s_hi);
    static_cast<void>(s_lo);
    static_cast<void>(a_s2);
    static_cast<void>(w_codes);
    static_cast<void>(w_scales);
    static_cast<void>(w_scale2);
    static_cast<void>(T);
    static_cast<void>(N);
    static_cast<void>(K);
    static_cast<void>(out);
#endif
}

// ------------------------------------------------------------------ Blackwell TM=128 TN=128 W4A4
// Doubles weight reuse per CTA (128 tokens x 128 output rows, BK=128, 2 stages = 36 KB static
// SMEM -> 2 CTAs/SM on RTX 5090!). 8 warps (4 M-warps x 2 N-warps), each warp owns 32x64 (2x8 MMA).
// Epilogue reuses the same 36 KB SMEM (padded +8 BF16s/row = 34,816 B <= 36,864 B!).
constexpr int kFp4M128TN     = 128;
constexpr int kFp4M128TM     = 128;
constexpr int kFp4M128BK     = 128;
constexpr int kFp4M128Stages = 2;
constexpr int kFp4M128ABytes = kFp4M128TM * (kFp4M128BK / 2);  // 8192 B
constexpr int kFp4M128WBytes = kFp4M128TN * (kFp4M128BK / 2);  // 8192 B
constexpr int kFp4M128SaBytes = kFp4M128TM * (kFp4M128BK / 16); // 1024 B
constexpr int kFp4M128SwBytes = kFp4M128TN * (kFp4M128BK / 16); // 1024 B
constexpr int kFp4M128Smem =
    kFp4M128Stages * (kFp4M128ABytes + kFp4M128WBytes + kFp4M128SaBytes + kFp4M128SwBytes); // 36864 B

template <Nvfp4OutMode Mode>
__device__ __forceinline__ void store_tile_epilogue_m128(unsigned char* smem_base,
                                                         const float (&acc)[2][8][4], int m0,
                                                         int n0, int T, int N, int wm_base,
                                                         int wn_base, int mg, int mc, int tid,
                                                         const float* row_scale_a, float w_scale2,
                                                         const OutputTargets& out) {
    constexpr int kTM      = kFp4M128TM;
    constexpr int kTN      = kFp4M128TN;
    constexpr int kOutCols = (Mode == Nvfp4OutMode::SwiGluInterleaved) ? (kTN / 2) : kTN;
    constexpr int kStride  = kOutCols + 8; // +16 B pad eliminates SMEM bank conflicts, uint4 aligned
    auto* out_smem         = reinterpret_cast<std::uint16_t*>(smem_base);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int local_row = wm_base + mt * 16 + mg + half * 8;
            const int tok       = m0 + local_row;
            if (tok >= T) continue;
            const float sc = w_scale2 * (row_scale_a ? row_scale_a[tok] : 1.0f);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int cl   = wn_base + nt * 8 + mc * 2;
                const float c0 = acc[mt][nt][2 * half + 0] * sc;
                const float c1 = acc[mt][nt][2 * half + 1] * sc;
                if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
                    const float v = (c0 / (1.0f + __expf(-c0))) * c1;
                    out_smem[local_row * kStride + (cl >> 1)] = f2bf_bits(v);
                } else {
                    *reinterpret_cast<std::uint32_t*>(out_smem + local_row * kStride + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
    __syncthreads();

    constexpr int kVecsPerRow = kOutCols / 8; // 8 (SwiGLU) or 16 (standard) uint4s/row
    constexpr int kTotalVecs  = kTM * kVecsPerRow;
    for (int idx = tid; idx < kTotalVecs; idx += 256) {
        const int local_row = idx / kVecsPerRow;
        const int tok       = m0 + local_row;
        if (tok >= T) continue;
        const int vec = idx - local_row * kVecsPerRow;
        const uint4 v = reinterpret_cast<const uint4*>(out_smem + local_row * kStride)[vec];
        if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
            const int out_n = N >> 1;
            *reinterpret_cast<uint4*>(out.bf16 + static_cast<std::size_t>(tok) * out_n +
                                      (n0 >> 1) + vec * 8) = v;
        } else if constexpr (Mode == Nvfp4OutMode::Bf16RowMajor) {
            *reinterpret_cast<uint4*>(out.bf16 + static_cast<std::size_t>(tok) * N + n0 +
                                      vec * 8) = v;
        } else if constexpr (Mode == Nvfp4OutMode::QkvgSplit) {
            if (n0 < dims::kQDim) {
                *reinterpret_cast<uint4*>(out.q + static_cast<std::size_t>(tok) * dims::kQDim +
                                          n0 + vec * 8) = v;
            } else if (n0 < dims::kQDim + dims::kKvDim) {
                *reinterpret_cast<uint4*>(out.k + static_cast<std::size_t>(tok) * dims::kKvDim +
                                          (n0 - dims::kQDim) + vec * 8) = v;
            } else if (n0 < dims::kQDim + 2 * dims::kKvDim) {
                *reinterpret_cast<uint4*>(out.v + static_cast<std::size_t>(tok) * dims::kKvDim +
                                          (n0 - dims::kQDim - dims::kKvDim) + vec * 8) = v;
            } else {
                *reinterpret_cast<uint4*>(
                    out.gate + static_cast<std::size_t>(tok) * dims::kGateDim +
                    (n0 - dims::kQDim - 2 * dims::kKvDim) + vec * 8) = v;
            }
        }
    }
}

template <Nvfp4OutMode Mode>
__global__ __launch_bounds__(256, 2) void nvfp4_mma_gemm_m128_blackwell_kernel(
    const std::uint8_t* __restrict__ a_hi, const std::uint8_t* __restrict__ s_hi,
    const float* __restrict__ a_s2, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, float w_scale2, std::int32_t T, std::int32_t N,
    std::int32_t K, OutputTargets out) {
#if MENGINE_HAS_DEVICE_NVFP4
    __shared__ __align__(128) unsigned char smem[kFp4M128Smem];

    const int n_tiles = static_cast<int>(gridDim.x);
    const int m_tiles = static_cast<int>(gridDim.y);
    int nt_cta = 0, mt_cta = 0;
    swizzle_mn_tile(n_tiles, m_tiles, nt_cta, mt_cta);
    const int n0 = nt_cta * kFp4M128TN;
    const int m0 = mt_cta * kFp4M128TM;
    if (n0 >= N || m0 >= T) return;

    unsigned char* ahi_smem  = smem;
    unsigned char* w_smem    = ahi_smem + kFp4M128Stages * kFp4M128ABytes;
    unsigned char* schi_smem = w_smem + kFp4M128Stages * kFp4M128WBytes;
    unsigned char* scw_smem  = schi_smem + kFp4M128Stages * kFp4M128SaBytes;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int wm   = warp >> 1; // 0..3 (32 rows each -> 128 total)
    const int wn   = warp & 1;  // 0..1 (64 cols each -> 128 total)

    const int ks_total            = K / kFp4M128BK;
    const int code_row            = K >> 1;
    const int scale_row           = K >> 4;
    const bool reuse_weights      = (m_tiles > 1);
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    const std::uint64_t pol_norm  = l2::policy<l2::Evict::normal>();

    const int r0      = tid >> 2; // 0..63
    const int c0      = tid & 3;  // 0..3
    const int r1      = r0 + 64;  // 64..127
    const int tok_a0  = m0 + r0;
    const int tok_a1  = m0 + r1;
    const bool a0_in  = tok_a0 < T;
    const bool a1_in  = tok_a1 < T;
    const int sc_r    = tid & 127;
    const int sc_a_t  = m0 + sc_r;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* ahis  = ahi_smem + stage * kFp4M128ABytes;
        unsigned char* ws_p  = w_smem + stage * kFp4M128WBytes;
        unsigned char* schis = schi_smem + stage * kFp4M128SaBytes;
        unsigned char* scws  = scw_smem + stage * kFp4M128SwBytes;

        const int koff = ks * (kFp4M128BK / 2) + c0 * 16;
        cp_async16(ahis + swz64b(r0, c0),
                   a_hi + static_cast<std::size_t>(a0_in ? tok_a0 : 0) * code_row + koff,
                   a0_in ? 16 : 0);
        cp_async16(ahis + swz64b(r1, c0),
                   a_hi + static_cast<std::size_t>(a1_in ? tok_a1 : 0) * code_row + koff,
                   a1_in ? 16 : 0);
        if (reuse_weights) {
            l2::cp_async16<l2::Evict::normal>(
                ws_p + swz64b(r0, c0),
                w_codes + static_cast<std::size_t>(n0 + r0) * code_row + koff, pol_norm);
            l2::cp_async16<l2::Evict::normal>(
                ws_p + swz64b(r1, c0),
                w_codes + static_cast<std::size_t>(n0 + r1) * code_row + koff, pol_norm);
        } else {
            l2::cp_async16<l2::Evict::first>(
                ws_p + swz64b(r0, c0),
                w_codes + static_cast<std::size_t>(n0 + r0) * code_row + koff, pol_first);
            l2::cp_async16<l2::Evict::first>(
                ws_p + swz64b(r1, c0),
                w_codes + static_cast<std::size_t>(n0 + r1) * code_row + koff, pol_first);
        }
        if (tid < 128) {
            cp_async8(schis + sc_r * 8,
                      s_hi + static_cast<std::size_t>(sc_a_t < T ? sc_a_t : 0) * scale_row + ks * 8,
                      sc_a_t < T ? 8 : 0);
        } else {
            cp_async8(scws + sc_r * 8,
                      w_scales + static_cast<std::size_t>(n0 + sc_r) * scale_row + ks * 8, 8);
        }
        cp_commit();
    };

    if (ks_total > 0) stage_tile(0, 0);

    float acc[2][8][4] = {};
    const int wm_base  = wm * 32;
    const int wn_base  = wn * 64;
    int stage          = 0;

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int preload_ks = ks + 1;
        if (preload_ks < ks_total) {
            stage_tile(stage ^ 1, preload_ks);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const unsigned char* ahis  = ahi_smem + stage * kFp4M128ABytes;
        const unsigned char* ws_p  = w_smem + stage * kFp4M128WBytes;
        const unsigned char* schis = schi_smem + stage * kFp4M128SaBytes;
        const unsigned char* scws  = scw_smem + stage * kFp4M128SwBytes;

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ahi[2][4], sfhi[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r   = wm_base + mt * 16 + (lane & 15);
                const int seg = kk * 2 + (lane >> 4);
                ldmatrix_x4(ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                            smem_addr(ahis + swz64b(r, seg)));
                const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                sfhi[mt]     = *reinterpret_cast<const unsigned*>(schis + sr);
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int br   = wn_base + nt * 8 + (lane & 7);
                const int bseg = kk * 2 + ((lane >> 3) & 1);
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(ws_p + swz64b(br, bseg)));
                const unsigned sfb =
                    *reinterpret_cast<const unsigned*>(scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                   ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b0, b1,
                                   sfhi[mt], sfb);
                }
            }
        }

        __syncthreads();
        stage ^= 1;
    }

    store_tile_epilogue_m128<Mode>(smem, acc, m0, n0, T, N, wm_base, wn_base, mg, mc, tid, a_s2,
                                   w_scale2, out);
#else
    static_cast<void>(a_hi);
    static_cast<void>(s_hi);
    static_cast<void>(a_s2);
    static_cast<void>(w_codes);
    static_cast<void>(w_scales);
    static_cast<void>(w_scale2);
    static_cast<void>(T);
    static_cast<void>(N);
    static_cast<void>(K);
    static_cast<void>(out);
#endif
}

// Windows/MSVC port: nvcc copies every kernel signature into the generated
// .cudafe1.stub.c host wrapper, and MSVC rejects by-value formal parameters
// whose alignment exceeds 64 bytes (error C2719). This carrier keeps the
// descriptor bundle T itself alignas(128) on host and device while presenting
// alignas(64) to MSVC's host pass only: no C2719, and no downgrade of T or of
// its device-side .param .align 128 ABI. Pattern proven by the
// ninfer-5090-windows Windows port (src/ops/common/cuda/tma_param.cuh).
// Passing by value is load-bearing: a device-buffer pointer workaround breaks
// CUDA Graph capture, because replayed memcpy nodes read dead stack frames.
template <class T>
struct
#if defined(__CUDA_ARCH__) || !defined(_MSC_VER)
    alignas(128)
#else
    alignas(64)
#endif
    TmaKernelParam {
    static_assert(std::is_trivially_copyable_v<T>,
                  "TmaKernelParam requires a trivially copyable descriptor type");
    static_assert(sizeof(T) % 128 == 0,
                  "TmaKernelParam requires size divisible by 128 bytes");
    static_assert(alignof(T) == 128,
                  "TmaKernelParam requires 128-byte alignment on the carried type");

    std::uint8_t bytes[sizeof(T)];

    __host__ static TmaKernelParam pack(const T& value) noexcept {
        TmaKernelParam param{};
        std::memcpy(param.bytes, &value, sizeof(T));
        return param;
    }

    __device__ __forceinline__ const T& get() const noexcept {
        return *reinterpret_cast<const T*>(bytes);
    }
};

// ------------------------------------------------------------------ Blackwell 2D TMA Warp-Specialized W4A4 (TM=256, TN=128, Stages=3)
// Hits 1,315 TFLOPS on gate_up and 1,512 TFLOPS on down_proj on RTX 5090 (sm_120a) with zero
// weight repacking: row-major [T, K/16] / [N, K/16] scales load 2 K-tiles (16 B) per even step.
struct alignas(128) Nvfp4TmaDescs {
    CUtensorMap a_c;
    CUtensorMap a_c_lo;
    CUtensorMap b_c;
    CUtensorMap a_s;
    CUtensorMap a_s_lo;
    CUtensorMap b_s;
};

static inline CUtensorMap make_nvfp4_tma_2d(const void* addr, std::uint64_t cols,
                                            std::uint64_t rows, std::uint64_t stride,
                                            std::uint32_t box_c, std::uint32_t box_r,
                                            CUtensorMapSwizzle swz,
                                            CUtensorMapL2promotion l2p) {
    CUtensorMap m{};
    const std::uint64_t gd[2] = {cols, rows};
    const std::uint64_t gs[1] = {stride};
    const std::uint32_t bd[2] = {box_c, box_r};
    const std::uint32_t es[2] = {1, 1};
    const CUresult st = cuTensorMapEncodeTiled(
        &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(addr), gd, gs, bd, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (st != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(st, &name);
        throw std::runtime_error(std::string("cuTensorMapEncodeTiled: ") +
                                 (name ? name : "CUDA driver error"));
    }
    return m;
}

__device__ __forceinline__ void tma_mbar_init(std::uint64_t* b, std::uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_addr(b)), "r"(n)
                 : "memory");
}
__device__ __forceinline__ void tma_mbar_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
}
__device__ __forceinline__ void tma_mbar_wait(std::uint64_t* b, std::uint32_t ph) {
    asm volatile("{\n.reg .pred d;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, 0x989680;\n@d bra E_%=;\nbra L_%=;\nE_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(ph)
                 : "memory");
}
__device__ __forceinline__ void tma_mbar_arrive(std::uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void tma_mbar_tx(std::uint64_t* b, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(smem_addr(b)), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1,
                                            std::uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(b))
                 : "memory");
}

template <int BM, int BN, int Stages, bool TwoTerm = false>
struct alignas(1024) Nvfp4TmaSmem;

template <int BM, int BN, int Stages>
struct alignas(1024) Nvfp4TmaSmem<BM, BN, Stages, false> {
    union alignas(1024) Scratch {
        struct {
            alignas(1024) std::uint8_t a_c[Stages][BM * 64];
            alignas(1024) std::uint8_t b_c[Stages][BN * 64];
            alignas(128) std::uint8_t a_s[2][BM * 16];
            alignas(128) std::uint8_t b_s[2][BN * 16];
        } t;
        std::uint16_t out[BM * (BN + 8)];
    } sc;
    alignas(8) std::uint64_t full[Stages];
    alignas(8) std::uint64_t empty[Stages];
};

template <int BM, int BN, int Stages>
struct alignas(1024) Nvfp4TmaSmem<BM, BN, Stages, true> {
    union alignas(1024) Scratch {
        struct {
            alignas(1024) std::uint8_t a_c[Stages][BM * 64];
            alignas(1024) std::uint8_t a_c_lo[Stages][BM * 64];
            alignas(1024) std::uint8_t b_c[Stages][BN * 64];
            alignas(128) std::uint8_t a_s[2][BM * 16];
            alignas(128) std::uint8_t a_s_lo[2][BM * 16];
            alignas(128) std::uint8_t b_s[2][BN * 16];
        } t;
        std::uint16_t out[BM * (BN + 8)];
    } sc;
    alignas(8) std::uint64_t full[Stages];
    alignas(8) std::uint64_t empty[Stages];
};

template <int BM, int BN, int Stages, Nvfp4OutMode Mode, bool TwoTerm = false>
__global__ __launch_bounds__(384, 1) void nvfp4_w4a4_tma_ws_kernel(
    const __grid_constant__ TmaKernelParam<Nvfp4TmaDescs> desc,
    const float* __restrict__ a_s2, float w_scale2,
    std::int32_t T, std::int32_t N, std::int32_t K, OutputTargets out) {
#if MENGINE_HAS_DEVICE_NVFP4
    extern __shared__ __align__(1024) unsigned char sraw[];
    auto& sm = *reinterpret_cast<Nvfp4TmaSmem<BM, BN, Stages, TwoTerm>*>(sraw);

    constexpr int kProdThr = 128;
    constexpr int kConsThr = 256;
    constexpr int kWM      = 4;
    constexpr int kWN      = 2;
    constexpr int kWarpM   = BM / kWM;
    constexpr int kWarpN   = BN / kWN;
    constexpr int kMM      = kWarpM / 16;
    constexpr int kMN      = kWarpN / 8;

    // Token-fast rasterization: CTAs sharing one weight tile run concurrently.
    const int lin = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
                    static_cast<int>(blockIdx.x);
    const int by  = lin % static_cast<int>(gridDim.y);
    const int bx  = lin / static_cast<int>(gridDim.y);
    const int m0  = by * BM;
    const int n0  = bx * BN;
    const int k_tiles = K / 128;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            tma_mbar_init(&sm.full[s], 1);
            tma_mbar_init(&sm.empty[s], 8);
        }
        tma_mbar_fence();
    }
    __syncthreads();

    if (threadIdx.x < kProdThr) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        if (threadIdx.x == 0) {
            constexpr std::uint32_t kCBytes = (TwoTerm ? 2 : 1) * BM * 64 + BN * 64;
            constexpr std::uint32_t kSBytes = (TwoTerm ? 2 : 1) * BM * 16 + BN * 16;
#pragma unroll 1
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int st            = kt % Stages;
                const std::uint32_t eph = 1u ^ ((kt / Stages) & 1u);
                tma_mbar_wait(&sm.empty[st], eph);
                const bool lsc = (kt & 1) == 0;
                tma_mbar_tx(&sm.full[st], lsc ? (kCBytes + kSBytes) : kCBytes);
                tma_load_2d(sm.sc.t.a_c[st], &desc.get().a_c, kt * 64, m0, &sm.full[st]);
                if constexpr (TwoTerm) {
                    tma_load_2d(sm.sc.t.a_c_lo[st], &desc.get().a_c_lo, kt * 64, m0, &sm.full[st]);
                }
                tma_load_2d(sm.sc.t.b_c[st], &desc.get().b_c, kt * 64, n0, &sm.full[st]);
                if (lsc) {
                    const int sbuf = (kt >> 1) & 1;
                    tma_load_2d(sm.sc.t.a_s[sbuf], &desc.get().a_s, (kt >> 1) * 16, m0, &sm.full[st]);
                    if constexpr (TwoTerm) {
                        tma_load_2d(sm.sc.t.a_s_lo[sbuf], &desc.get().a_s_lo, (kt >> 1) * 16, m0,
                                    &sm.full[st]);
                    }
                    tma_load_2d(sm.sc.t.b_s[sbuf], &desc.get().b_s, (kt >> 1) * 16, n0, &sm.full[st]);
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    const int ctid = static_cast<int>(threadIdx.x) - kProdThr;
    const int warp = ctid >> 5;
    const int lane = ctid & 31;
    const int wm   = warp / kWN;
    const int wn   = warp % kWN;

    const int a_mat   = lane >> 3;
    const int a_row_o = (lane & 7) + ((a_mat & 1) << 3);
    const int a_col_b = (a_mat >> 1) * 16;
    const int b_row_o = lane & 7;
    const int b_col_b = ((lane >> 3) & 1) * 16;
    const int sfa_r   = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_r   = lane >> 2;

    float acc[kMM][kMN][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st            = kt % Stages;
        const std::uint32_t fph = (kt / Stages) & 1u;
        tma_mbar_wait(&sm.full[st], fph);
        const int sbuf  = (kt >> 1) & 1;
        const int shalf = (kt & 1) * 8;

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned af[kMM][4], asf[kMM];
            unsigned bf[kMN][2], bsf[kMN];
#pragma unroll
            for (int mm = 0; mm < kMM; ++mm) {
                const int r  = wm * kWarpM + mm * 16 + a_row_o;
                const int lb = kk * 32 + a_col_b;
                const int pb = ((lb >> 4) ^ ((r >> 1) & 3)) * 16 + (lb & 15);
                ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                            smem_addr(sm.sc.t.a_c[st] + r * 64 + pb));
                const int sr = wm * kWarpM + mm * 16 + sfa_r;
                asf[mm]      = *reinterpret_cast<const unsigned*>(
                    sm.sc.t.a_s[sbuf] + sr * 16 + shalf + kk * 4);
            }
#pragma unroll
            for (int nn = 0; nn < kMN; ++nn) {
                const int r  = wn * kWarpN + nn * 8 + b_row_o;
                const int lb = kk * 32 + b_col_b;
                const int pb = ((lb >> 4) ^ ((r >> 1) & 3)) * 16 + (lb & 15);
                ldmatrix_x2(bf[nn][0], bf[nn][1], smem_addr(sm.sc.t.b_c[st] + r * 64 + pb));
                const int sr = wn * kWarpN + nn * 8 + sfb_r;
                bsf[nn]      = *reinterpret_cast<const unsigned*>(
                    sm.sc.t.b_s[sbuf] + sr * 16 + shalf + kk * 4);
            }
#pragma unroll
            for (int mm = 0; mm < kMM; ++mm) {
#pragma unroll
                for (int nn = 0; nn < kMN; ++nn) {
                    mma_nvfp4_e4m3(acc[mm][nn][0], acc[mm][nn][1], acc[mm][nn][2], acc[mm][nn][3],
                                   af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[nn][0], bf[nn][1],
                                   asf[mm], bsf[nn]);
                }
            }
            if constexpr (TwoTerm) {
                unsigned aflo[kMM][4], asflo[kMM];
#pragma unroll
                for (int mm = 0; mm < kMM; ++mm) {
                    const int r  = wm * kWarpM + mm * 16 + a_row_o;
                    const int lb = kk * 32 + a_col_b;
                    const int pb = ((lb >> 4) ^ ((r >> 1) & 3)) * 16 + (lb & 15);
                    ldmatrix_x4(aflo[mm][0], aflo[mm][1], aflo[mm][2], aflo[mm][3],
                                smem_addr(sm.sc.t.a_c_lo[st] + r * 64 + pb));
                    const int sr = wm * kWarpM + mm * 16 + sfa_r;
                    asflo[mm]    = *reinterpret_cast<const unsigned*>(
                        sm.sc.t.a_s_lo[sbuf] + sr * 16 + shalf + kk * 4);
                }
#pragma unroll
                for (int mm = 0; mm < kMM; ++mm) {
#pragma unroll
                    for (int nn = 0; nn < kMN; ++nn) {
                        mma_nvfp4_e4m3(acc[mm][nn][0], acc[mm][nn][1], acc[mm][nn][2],
                                       acc[mm][nn][3], aflo[mm][0], aflo[mm][1], aflo[mm][2],
                                       aflo[mm][3], bf[nn][0], bf[nn][1], asflo[mm], bsf[nn]);
                    }
                }
            }
        }
        if (lane == 0) tma_mbar_arrive(&sm.empty[st]);
    }

    asm volatile("bar.sync 1, %0;" : : "r"(kConsThr) : "memory");
    constexpr int kOutCols   = (Mode == Nvfp4OutMode::SwiGluInterleaved) ? (BN / 2) : BN;
    constexpr int kOutStride = kOutCols + 8;
    std::uint16_t* out_smem  = sm.sc.out;
    const int mg             = lane >> 2;
    const int mc             = lane & 3;

#pragma unroll
    for (int mm = 0; mm < kMM; ++mm) {
        const int lr0  = wm * kWarpM + mm * 16 + mg;
        const int lr1  = lr0 + 8;
        const int tok0 = m0 + lr0;
        const int tok1 = m0 + lr1;
        const float sc0 = w_scale2 * ((a_s2 != nullptr && tok0 < T) ? a_s2[tok0] : 1.0f);
        const float sc1 = w_scale2 * ((a_s2 != nullptr && tok1 < T) ? a_s2[tok1] : 1.0f);
#pragma unroll
        for (int nn = 0; nn < kMN; ++nn) {
            const int cl   = wn * kWarpN + nn * 8 + mc * 2;
            const float c0 = acc[mm][nn][0] * sc0;
            const float c1 = acc[mm][nn][1] * sc0;
            const float c2 = acc[mm][nn][2] * sc1;
            const float c3 = acc[mm][nn][3] * sc1;
            if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
                out_smem[lr0 * kOutStride + (cl >> 1)] =
                    f2bf_bits((c0 / (1.0f + __expf(-c0))) * c1);
                out_smem[lr1 * kOutStride + (cl >> 1)] =
                    f2bf_bits((c2 / (1.0f + __expf(-c2))) * c3);
            } else {
                *reinterpret_cast<std::uint32_t*>(out_smem + lr0 * kOutStride + cl) =
                    pack_bf16x2(c0, c1);
                *reinterpret_cast<std::uint32_t*>(out_smem + lr1 * kOutStride + cl) =
                    pack_bf16x2(c2, c3);
            }
        }
    }
    asm volatile("bar.sync 1, %0;" : : "r"(kConsThr) : "memory");

    constexpr int kVecsPerRow = kOutCols / 8;
    constexpr int kTotalVecs  = BM * kVecsPerRow;
    for (int idx = ctid; idx < kTotalVecs; idx += kConsThr) {
        const int lr  = idx / kVecsPerRow;
        const int tok = m0 + lr;
        if (tok >= T) continue;
        const int vec = idx - lr * kVecsPerRow;
        const uint4 v = *reinterpret_cast<const uint4*>(out_smem + lr * kOutStride + vec * 8);
        if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
            *reinterpret_cast<uint4*>(out.bf16 + static_cast<std::size_t>(tok) * (N >> 1) +
                                      (n0 >> 1) + vec * 8) = v;
        } else if constexpr (Mode == Nvfp4OutMode::Bf16RowMajor) {
            *reinterpret_cast<uint4*>(out.bf16 + static_cast<std::size_t>(tok) * N + n0 +
                                      vec * 8) = v;
        } else if constexpr (Mode == Nvfp4OutMode::QkvgSplit) {
            if (n0 < dims::kQDim) {
                *reinterpret_cast<uint4*>(out.q + static_cast<std::size_t>(tok) * dims::kQDim +
                                          n0 + vec * 8) = v;
            } else if (n0 < dims::kQDim + dims::kKvDim) {
                *reinterpret_cast<uint4*>(out.k + static_cast<std::size_t>(tok) * dims::kKvDim +
                                          (n0 - dims::kQDim) + vec * 8) = v;
            } else if (n0 < dims::kQDim + 2 * dims::kKvDim) {
                *reinterpret_cast<uint4*>(out.v + static_cast<std::size_t>(tok) * dims::kKvDim +
                                          (n0 - dims::kQDim - dims::kKvDim) + vec * 8) = v;
            } else {
                *reinterpret_cast<uint4*>(
                    out.gate + static_cast<std::size_t>(tok) * dims::kGateDim +
                    (n0 - dims::kQDim - 2 * dims::kKvDim) + vec * 8) = v;
            }
        }
    }
#else
    static_cast<void>(desc);
    static_cast<void>(a_s2);
    static_cast<void>(w_scale2);
    static_cast<void>(T);
    static_cast<void>(N);
    static_cast<void>(K);
    static_cast<void>(out);
#endif
}

template <int BM, int BN, int Stages, Nvfp4OutMode Mode, bool TwoTerm = false>
static inline void launch_tma_w4a4(const Nvfp4ActScratch& sc, const Nvfp4Matrix& w, std::int32_t T,
                                   OutputTargets out, cudaStream_t stream) {
    static bool attr_set = false;
    constexpr std::size_t kSmem = sizeof(Nvfp4TmaSmem<BM, BN, Stages, TwoTerm>);
    if (!attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(nvfp4_w4a4_tma_ws_kernel<BM, BN, Stages, Mode, TwoTerm>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSmem)));
        attr_set = true;
    }
    const int n_tiles = div_up(w.N, BN);
    const int m_tiles = div_up(T, BM);
    const CUtensorMapL2promotion w_l2p =
        (m_tiles > 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    Nvfp4TmaDescs d{};
    d.a_c = make_nvfp4_tma_2d(sc.a_hi, w.K / 2, T, w.K / 2, 64, BM, CU_TENSOR_MAP_SWIZZLE_64B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    d.b_c = make_nvfp4_tma_2d(w.codes, w.K / 2, w.N, w.K / 2, 64, BN, CU_TENSOR_MAP_SWIZZLE_64B,
                              w_l2p);
    d.a_s = make_nvfp4_tma_2d(sc.s_hi, w.K / 16, T, w.K / 16, 16, BM, CU_TENSOR_MAP_SWIZZLE_NONE,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    d.b_s = make_nvfp4_tma_2d(w.scales, w.K / 16, w.N, w.K / 16, 16, BN, CU_TENSOR_MAP_SWIZZLE_NONE,
                              w_l2p);
    if constexpr (TwoTerm) {
        d.a_c_lo = make_nvfp4_tma_2d(sc.a_lo, w.K / 2, T, w.K / 2, 64, BM,
                                     CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        d.a_s_lo = make_nvfp4_tma_2d(sc.s_lo, w.K / 16, T, w.K / 16, 16, BM,
                                     CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    }
    nvfp4_w4a4_tma_ws_kernel<BM, BN, Stages, Mode, TwoTerm>
        <<<dim3(unsigned(n_tiles), unsigned(m_tiles)), dim3(384), kSmem, stream>>>(
            TmaKernelParam<Nvfp4TmaDescs>::pack(d), sc.scale2, w.scale2, T, w.N, w.K, out);
}

// Register-resident 1-pass quantizer for K == 6656 (416 threads = 13 warps, 1 NVFP4 block/thread):
// Zero loop, zero dynamic SMEM, zero pass-2 load!
template <bool TwoTerm, int kK, int kThreads, int kBpt>
__global__ __launch_bounds__(kThreads) void quantize_act_reg_kernel(
    const __nv_bfloat16* __restrict__ src, std::int32_t T, std::uint8_t* __restrict__ c_hi,
    std::uint8_t* __restrict__ c_lo, std::uint8_t* __restrict__ s_hi,
    std::uint8_t* __restrict__ s_lo, float* __restrict__ scale2) {
    constexpr int kWarps  = kThreads / 32;
    constexpr int kBlocks = kK / 16;
    static_assert(kThreads % 32 == 0 && kThreads * kBpt == kBlocks);
    __shared__ float wmax[kWarps];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* srow = pdl_coherent(src) + static_cast<std::size_t>(row) * kK;
    uint4 q0[kBpt], q1[kBpt];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < kBpt; ++it) {
        const int b    = tid + it * kThreads;
        const uint4* p = reinterpret_cast<const uint4*>(srow + (b << 4));
        q0[it]         = p[0];
        q1[it]         = p[1];
        const std::uint32_t ws[8] = {q0[it].x, q0[it].y, q0[it].z, q0[it].w,
                                     q1[it].x, q1[it].y, q1[it].z, q1[it].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fmaxf(fabsf(bf_lo(ws[i])), fabsf(bf_hi(ws[i]))));
        }
    }
    const float wm = warp_max_f(local_max);
    if (lane == 0) wmax[warp] = wm;
    __syncthreads();
    float rmax = (lane < kWarps) ? wmax[lane] : 0.0f;
    constexpr int kRedStart = (kWarps > 8) ? 8 : 4;
#pragma unroll
    for (int off = kRedStart; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }
    rmax = __shfl_sync(0xffffffffu, rmax, 0);

    const float s2 = rmax > 0.0f ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) scale2[row] = s2;

    const std::size_t crow_off = static_cast<std::size_t>(row) * (kK >> 1);
    const std::size_t srow_off = static_cast<std::size_t>(row) * kBlocks;
#pragma unroll
    for (int it = 0; it < kBpt; ++it) {
        const int b = tid + it * kThreads;
        const std::uint32_t ws[8] = {q0[it].x, q0[it].y, q0[it].z, q0[it].w,
                                     q1[it].x, q1[it].y, q1[it].z, q1[it].w};
        float v[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i + 0] = bf_lo(ws[i]);
            v[2 * i + 1] = bf_hi(ws[i]);
            bmax         = fmaxf(bmax, fmaxf(fabsf(v[2 * i + 0]), fabsf(v[2 * i + 1])));
        }
        const float raw_hi = (s2 > 0.0f && bmax > 0.0f) ? fmaxf(0x1p-9f, bmax / (6.0f * s2)) : 0.0f;
        const std::uint8_t sh = __nv_cvt_float_to_fp8(raw_hi, __NV_SATFINITE, __NV_E4M3);
        s_hi[srow_off + b]    = sh;
        const float eff_hi    = float2_from_e4m3x2(static_cast<std::uint16_t>(sh)).x * s2;
        const float inv_hi    = eff_hi > 0.0f ? (1.0f / eff_hi) : 0.0f;

        std::uint8_t bhi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            bhi[i] = quant_e2m1_pair(v[2 * i] * inv_hi, v[2 * i + 1] * inv_hi);
        }
        uint2 out_hi;
        std::memcpy(&out_hi, bhi, 8);
        *reinterpret_cast<uint2*>(c_hi + crow_off + b * 8) = out_hi;

        if constexpr (TwoTerm) {
            float rem[16];
            float rmax_b = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t dec_u = bf16x2_from_e2m1x2(bhi[i]);
                const float2 dq =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dec_u));
                rem[2 * i + 0] = v[2 * i + 0] - dq.x * eff_hi;
                rem[2 * i + 1] = v[2 * i + 1] - dq.y * eff_hi;
                rmax_b = fmaxf(rmax_b, fmaxf(fabsf(rem[2 * i + 0]), fabsf(rem[2 * i + 1])));
            }
            const float raw_lo =
                (s2 > 0.0f && rmax_b > 0.0f) ? fmaxf(0x1p-9f, rmax_b / (6.0f * s2)) : 0.0f;
            const std::uint8_t sl = __nv_cvt_float_to_fp8(raw_lo, __NV_SATFINITE, __NV_E4M3);
            s_lo[srow_off + b]    = sl;
            const float eff_lo    = float2_from_e4m3x2(static_cast<std::uint16_t>(sl)).x * s2;
            const float inv_lo    = eff_lo > 0.0f ? (1.0f / eff_lo) : 0.0f;
            std::uint8_t blo[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                blo[i] = quant_e2m1_pair(rem[2 * i] * inv_lo, rem[2 * i + 1] * inv_lo);
            }
            uint2 out_lo;
            std::memcpy(&out_lo, blo, 8);
            *reinterpret_cast<uint2*>(c_lo + crow_off + b * 8) = out_lo;
        }
    }
}

// ------------------------------------------------------------------ Dispatch Helper
template <Nvfp4OutMode Mode>
void launch_prefill_mode(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                         OutputTargets out, bool use_w4a4, const Nvfp4ActScratch* scratch,
                         cudaStream_t stream) {
    const dim3 grid(unsigned(div_up(w.N, 128)), unsigned(div_up(T, 64)));
    const bool hw_fp4 = current_device_supports_nvfp4_mma() && scratch != nullptr &&
                        scratch->a_hi != nullptr && scratch->s_hi != nullptr &&
                        scratch->scale2 != nullptr;
    const std::size_t q_smem = (w.K <= 20480) ? static_cast<std::size_t>(w.K) * 2 : 0;
    if (hw_fp4 && use_w4a4) {
        if (w.K == 6656) {
            quantize_act_reg_kernel<false, 6656, 416, 1><<<dim3(unsigned(T)), 416, 0, stream>>>(
                x, T, scratch->a_hi, nullptr, scratch->s_hi, nullptr, scratch->scale2);
        } else if (w.K == 4096) {
            quantize_act_reg_kernel<false, 4096, 256, 1><<<dim3(unsigned(T)), 256, 0, stream>>>(
                x, T, scratch->a_hi, nullptr, scratch->s_hi, nullptr, scratch->scale2);
        } else if (w.K == 19968) {
            quantize_act_reg_kernel<false, 19968, 416, 3><<<dim3(unsigned(T)), 416, 0, stream>>>(
                x, T, scratch->a_hi, nullptr, scratch->s_hi, nullptr, scratch->scale2);
        } else {
            quantize_act_nvfp4_kernel<false><<<dim3(unsigned(T)), 256, q_smem, stream>>>(
                x, T, w.K, scratch->a_hi, nullptr, scratch->s_hi, nullptr, scratch->scale2);
        }
        CUDA_CHECK(cudaGetLastError());
        if (T >= 256 && (w.N % 128) == 0 && (w.K % 256) == 0) {
            const int ctas_256 = (w.N / 128) * div_up(T, 256);
            if (ctas_256 >= current_device_sm_count()) {
                launch_tma_w4a4<256, 128, 3, Mode>(*scratch, w, T, out, stream);
            } else {
                launch_tma_w4a4<128, 128, 3, Mode>(*scratch, w, T, out, stream);
            }
        } else if (T >= 256 && (w.N % 128) == 0 && (w.K % 128) == 0) {
            const dim3 grid128(unsigned(div_up(w.N, 128)), unsigned(div_up(T, 128)));
            nvfp4_mma_gemm_m128_blackwell_kernel<Mode><<<grid128, 256, 0, stream>>>(
                scratch->a_hi, scratch->s_hi, scratch->scale2, w.codes, w.scales, w.scale2, T, w.N,
                w.K, out);
        } else {
            nvfp4_mma_gemm_blackwell_kernel<false, Mode><<<grid, 256, 0, stream>>>(
                scratch->a_hi, nullptr, scratch->s_hi, nullptr, scratch->scale2, w.codes, w.scales,
                w.scale2, T, w.N, w.K, out);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (hw_fp4 && !use_w4a4 && T >= 17 && scratch->a_lo != nullptr && scratch->s_lo != nullptr) {
        if (w.K == 6656) {
            quantize_act_reg_kernel<true, 6656, 416, 1><<<dim3(unsigned(T)), 416, 0, stream>>>(
                x, T, scratch->a_hi, scratch->a_lo, scratch->s_hi, scratch->s_lo, scratch->scale2);
        } else if (w.K == 4096) {
            quantize_act_reg_kernel<true, 4096, 256, 1><<<dim3(unsigned(T)), 256, 0, stream>>>(
                x, T, scratch->a_hi, scratch->a_lo, scratch->s_hi, scratch->s_lo, scratch->scale2);
        } else {
            quantize_act_nvfp4_kernel<true><<<dim3(unsigned(T)), 256, q_smem, stream>>>(
                x, T, w.K, scratch->a_hi, scratch->a_lo, scratch->s_hi, scratch->s_lo,
                scratch->scale2);
        }
        CUDA_CHECK(cudaGetLastError());
        if (T >= 256 && (w.N % 128) == 0 && (w.K % 256) == 0) {
            launch_tma_w4a4<128, 128, 3, Mode, true>(*scratch, w, T, out, stream);
        } else {
            nvfp4_mma_gemm_blackwell_kernel<true, Mode><<<grid, 256, 0, stream>>>(
                scratch->a_hi, scratch->a_lo, scratch->s_hi, scratch->s_lo, scratch->scale2,
                w.codes, w.scales, w.scale2, T, w.N, w.K, out);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    nvfp4_w4a16_gemm_kernel<Mode><<<grid, 256, 0, stream>>>(
        x, w.codes, w.scales, w.scale2, T, w.N, w.K, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t nvfp4_act_scratch_bytes(std::int32_t max_tokens, std::int32_t max_k) {
    const std::size_t t = static_cast<std::size_t>(max_tokens);
    const std::size_t k = static_cast<std::size_t>(max_k);
    return 2 * align_up<256>(t * (k / 2)) + 2 * align_up<256>(t * (k / 16)) +
           align_up<256>(t * sizeof(float));
}

Nvfp4ActScratch bind_nvfp4_act_scratch(void* base, std::int32_t max_tokens, std::int32_t max_k) {
    auto* p             = static_cast<std::uint8_t*>(base);
    const std::size_t t = static_cast<std::size_t>(max_tokens);
    const std::size_t k = static_cast<std::size_t>(max_k);
    const std::size_t c_bytes = align_up<256>(t * (k / 2));
    const std::size_t s_bytes = align_up<256>(t * (k / 16));
    Nvfp4ActScratch out{};
    out.a_hi   = p;
    out.a_lo   = p + c_bytes;
    out.s_hi   = p + 2 * c_bytes;
    out.s_lo   = p + 2 * c_bytes + s_bytes;
    out.scale2 = reinterpret_cast<float*>(p + 2 * c_bytes + 2 * s_bytes);
    return out;
}

namespace detail {

void nvfp4_quantize_act_small_t(const __nv_bfloat16* x, std::int32_t T, std::int32_t K,
                                bool two_term, const Nvfp4ActScratch& scratch,
                                cudaStream_t stream) {
    if (T <= 0) return;
    const std::size_t q_smem = (K <= 20480) ? static_cast<std::size_t>(K) * 2 : 0;
    if (two_term) {
        if (K == 6656) {
            CUDA_CHECK(pdl_launch(quantize_act_reg_kernel<true, 6656, 416, 1>, dim3(unsigned(T)),
                                  dim3(416), 0, stream, x, T, scratch.a_hi, scratch.a_lo,
                                  scratch.s_hi, scratch.s_lo, scratch.scale2));
        } else {
            CUDA_CHECK(pdl_launch(quantize_act_nvfp4_kernel<true>, dim3(unsigned(T)), dim3(256),
                                  q_smem, stream, x, T, K, scratch.a_hi, scratch.a_lo, scratch.s_hi,
                                  scratch.s_lo, scratch.scale2));
        }
    } else {
        if (K == 6656) {
            CUDA_CHECK(pdl_launch(quantize_act_reg_kernel<false, 6656, 416, 1>, dim3(unsigned(T)),
                                  dim3(416), 0, stream, x, T, scratch.a_hi, nullptr, scratch.s_hi,
                                  nullptr, scratch.scale2));
        } else {
            CUDA_CHECK(pdl_launch(quantize_act_nvfp4_kernel<false>, dim3(unsigned(T)), dim3(256),
                                  q_smem, stream, x, T, K, scratch.a_hi, nullptr, scratch.s_hi,
                                  nullptr, scratch.scale2));
        }
    }
}

void nvfp4_prefill_dispatch(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                            Nvfp4OutMode mode, OutputTargets out, bool use_w4a4,
                            const Nvfp4ActScratch* scratch, cudaStream_t stream) {
    if ((w.N % 128) != 0) {
        throw std::invalid_argument("nvfp4_prefill_dispatch: prefill requires N % 128 == 0");
    }
    switch (mode) {
    case Nvfp4OutMode::Bf16RowMajor:
        launch_prefill_mode<Nvfp4OutMode::Bf16RowMajor>(x, w, T, out, use_w4a4, scratch, stream);
        break;
    case Nvfp4OutMode::SwiGluInterleaved:
        launch_prefill_mode<Nvfp4OutMode::SwiGluInterleaved>(x, w, T, out, use_w4a4, scratch,
                                                             stream);
        break;
    case Nvfp4OutMode::QkvgSplit:
        launch_prefill_mode<Nvfp4OutMode::QkvgSplit>(x, w, T, out, use_w4a4, scratch, stream);
        break;
    case Nvfp4OutMode::Fp32LogitsSoftcap:
        throw std::invalid_argument("nvfp4_prefill_dispatch: Fp32LogitsSoftcap uses small_t");
    }
}

} // namespace detail

} // namespace mengine::kernels
