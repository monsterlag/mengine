#include "kernels/nvfp4/nvfp4.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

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

void nvfp4_quantize_act_small_t(const __nv_bfloat16* x, std::int32_t T, std::int32_t K,
                                bool two_term, const Nvfp4ActScratch& scratch,
                                cudaStream_t stream);

void nvfp4_prefill_dispatch(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                            Nvfp4OutMode mode, OutputTargets out, bool use_w4a4,
                            const Nvfp4ActScratch* scratch, cudaStream_t stream);

} // namespace detail

namespace {

using detail::Nvfp4OutMode;
using detail::OutputTargets;

constexpr l2::Evict kWeightEvict = l2::Evict::first;

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swz64b(int row, int seg16) {
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

__device__ __forceinline__ uint4 ld_w_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<kWeightEvict>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint16_t ld_w_s2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    if constexpr (l2::hinted<kWeightEvict>) {
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ uint2 ld_w_u2(const void* p, std::uint64_t pol) {
    uint2 v;
    if constexpr (l2::hinted<kWeightEvict>) {
        asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ float apply_softcap(float x, float mult, float softcap) {
    float v = x * mult;
    if (softcap > 0.0f) { v = softcap * tanhf(v / softcap); }
    return v;
}

__device__ __forceinline__ void store_qkvg_scalar(const OutputTargets& out, int tok, int row,
                                                  float val) {
    const __nv_bfloat16 bv = __float2bfloat16_rn(val);
    if (row < dims::kQDim) {
        out.q[static_cast<std::size_t>(tok) * dims::kQDim + row] = bv;
    } else if (row < dims::kQDim + dims::kKvDim) {
        out.k[static_cast<std::size_t>(tok) * dims::kKvDim + (row - dims::kQDim)] = bv;
    } else if (row < dims::kQDim + 2 * dims::kKvDim) {
        out.v[static_cast<std::size_t>(tok) * dims::kKvDim + (row - dims::kQDim - dims::kKvDim)] =
            bv;
    } else {
        out.gate[static_cast<std::size_t>(tok) * dims::kGateDim +
                 (row - dims::kQDim - 2 * dims::kKvDim)] = bv;
    }
}

template <Nvfp4OutMode Mode>
__device__ __forceinline__ void emit_mma_batch(int tile, int ep_row0, int g, int t, int T, int N,
                                               int tok_base, const float (&s)[4],
                                               const float* a_scale2, float w_scale2,
                                               const OutputTargets& out) {
    const int tok0  = tok_base + 2 * t;
    const int tok1  = tok0 + 1;
    const float sc0 = w_scale2 * ((a_scale2 != nullptr && tok0 < T) ? a_scale2[tok0] : 1.0f);
    const float sc1 = w_scale2 * ((a_scale2 != nullptr && tok1 < T) ? a_scale2[tok1] : 1.0f);
    const float v0  = s[0] * sc0;
    const float v1  = s[1] * sc1;
    const float v2  = s[2] * sc0;
    const float v3  = s[3] * sc1;

    if constexpr (Mode == Nvfp4OutMode::SwiGluInterleaved) {
        const float u0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, v3, 4);
        if ((g & 1) == 0) {
            const int out_n = N >> 1;
            const int col0  = tile * 8 + (g >> 1);
            const int col1  = col0 + 4;
            auto swiglu     = [](float gv, float uv) {
                return __float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv);
            };
            if (tok0 < T) {
                out.bf16[static_cast<std::size_t>(tok0) * out_n + col0] = swiglu(v0, u0);
                out.bf16[static_cast<std::size_t>(tok0) * out_n + col1] = swiglu(v2, u2);
            }
            if (tok1 < T) {
                out.bf16[static_cast<std::size_t>(tok1) * out_n + col0] = swiglu(v1, u1);
                out.bf16[static_cast<std::size_t>(tok1) * out_n + col1] = swiglu(v3, u3);
            }
        }
    } else if constexpr (Mode == Nvfp4OutMode::Bf16RowMajor) {
        if (tok0 < T) {
            out.bf16[static_cast<std::size_t>(tok0) * N + ep_row0]     = __float2bfloat16_rn(v0);
            out.bf16[static_cast<std::size_t>(tok0) * N + ep_row0 + 8] = __float2bfloat16_rn(v2);
        }
        if (tok1 < T) {
            out.bf16[static_cast<std::size_t>(tok1) * N + ep_row0]     = __float2bfloat16_rn(v1);
            out.bf16[static_cast<std::size_t>(tok1) * N + ep_row0 + 8] = __float2bfloat16_rn(v3);
        }
    } else if constexpr (Mode == Nvfp4OutMode::QkvgSplit) {
        if (tok0 < T) {
            store_qkvg_scalar(out, tok0, ep_row0, v0);
            store_qkvg_scalar(out, tok0, ep_row0 + 8, v2);
        }
        if (tok1 < T) {
            store_qkvg_scalar(out, tok1, ep_row0, v1);
            store_qkvg_scalar(out, tok1, ep_row0 + 8, v3);
        }
    } else if constexpr (Mode == Nvfp4OutMode::Fp32LogitsSoftcap) {
        if (tok0 < T) {
            out.fp32[static_cast<std::size_t>(tok0) * N + ep_row0] =
                apply_softcap(v0, out.output_mult, out.softcap);
            out.fp32[static_cast<std::size_t>(tok0) * N + ep_row0 + 8] =
                apply_softcap(v2, out.output_mult, out.softcap);
        }
        if (tok1 < T) {
            out.fp32[static_cast<std::size_t>(tok1) * N + ep_row0] =
                apply_softcap(v1, out.output_mult, out.softcap);
            out.fp32[static_cast<std::size_t>(tok1) * N + ep_row0 + 8] =
                apply_softcap(v3, out.output_mult, out.softcap);
        }
    }
}

// ------------------------------------------------------------------ Multi-Arch T == 1..16 BF16-MMA
struct WChunk {
    uint4 q0, q1;
    std::uint16_t s0, s1;
};

__device__ __forceinline__ void load_w_chunk(WChunk& ch, const std::uint8_t* w0,
                                             const std::uint8_t* ws0, int cb, int sb, int c,
                                             std::uint64_t pol) {
    ch.q0 = ld_w_u4(w0 + (c << 4), pol);
    ch.s0 = ld_w_s2(ws0 + (c << 1), pol);
    ch.q1 = ld_w_u4(w0 + 8 * cb + (c << 4), pol);
    ch.s1 = ld_w_s2(ws0 + 8 * sb + (c << 1), pol);
}

template <bool TwoBatches>
__device__ __forceinline__ void decode_and_mma_chunk(const WChunk& ch, const __nv_bfloat16* xc,
                                                     int g, int T, int K, int c, float (&d0)[4],
                                                     float (&d1)[4]) {
    const float2 s0f          = float2_from_e4m3x2(ch.s0);
    const float2 s1f          = float2_from_e4m3x2(ch.s1);
    const std::uint32_t w0[4] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w};
    const std::uint32_t w1[4] = {ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    const std::size_t xoff    = static_cast<std::size_t>(c) << 5;
    const uint4* xp0 =
        (g < T) ? reinterpret_cast<const uint4*>(xc + static_cast<std::size_t>(g) * K + xoff)
                : nullptr;
    const uint4* xp1 = (TwoBatches && (g + 8 < T))
                           ? reinterpret_cast<const uint4*>(
                                 xc + static_cast<std::size_t>(g + 8) * K + xoff)
                           : nullptr;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const __nv_bfloat162 sc0 = __float2bfloat162_rn(half == 0 ? s0f.x : s0f.y);
        const __nv_bfloat162 sc1 = __float2bfloat162_rn(half == 0 ? s1f.x : s1f.y);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int w = half * 2 + sub;
            std::uint32_t a[4], b[4];
            bf16x2_from_e2m1x4(w0[w], a);
            bf16x2_from_e2m1x4(w1[w], b);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), sc0);
                const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), sc1);
                a[i]                    = *reinterpret_cast<const std::uint32_t*>(&ca);
                b[i]                    = *reinterpret_cast<const std::uint32_t*>(&cb);
            }
            const uint4 xq0 = xp0 ? xp0[w] : make_uint4(0u, 0u, 0u, 0u);
            mma_bf16(d0[0], d0[1], d0[2], d0[3], a[0], b[0], a[1], b[1], xq0.x, xq0.y);
            mma_bf16(d0[0], d0[1], d0[2], d0[3], a[2], b[2], a[3], b[3], xq0.z, xq0.w);

            if constexpr (TwoBatches) {
                const uint4 xq1 = xp1 ? xp1[w] : make_uint4(0u, 0u, 0u, 0u);
                mma_bf16(d1[0], d1[1], d1[2], d1[3], a[0], b[0], a[1], b[1], xq1.x, xq1.y);
                mma_bf16(d1[0], d1[1], d1[2], d1[3], a[2], b[2], a[3], b[3], xq1.z, xq1.w);
            }
        }
    }
}

template <bool TwoBatches, int kWarps, Nvfp4OutMode Mode, int kMinBlk = (TwoBatches ? (kWarps == 4 ? 5 : 2) : (kWarps == 4 ? 6 : 3)), bool Pref2 = false>
__global__ __launch_bounds__(kWarps * 32, kMinBlk)
void nvfp4_mma_small_t_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float scale2, std::int32_t T, std::int32_t N,
    std::int32_t K, OutputTargets out) {
    constexpr int kSlots = TwoBatches ? 8 : 4;
    __shared__ float red[kWarps][kSlots][32];

    const int tile = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int ep_row0 = tile * 16 + g;
    if (tile * 16 >= N) return;

    const int cb            = K >> 1;
    const int sb            = K >> 4;
    const int num_chunks    = K >> 5;
    const std::uint64_t pol = l2::policy<kWeightEvict>();
    const std::uint8_t* w0  = codes + static_cast<std::size_t>(ep_row0) * cb;
    const std::uint8_t* ws0 = scales + static_cast<std::size_t>(ep_row0) * sb;

    pdl_trigger();
    const int c0 = 4 * warp + t;
    constexpr int step = 4 * kWarps;
    WChunk nxt{}, nxt2{};
    if (c0 < num_chunks) { load_w_chunk(nxt, w0, ws0, cb, sb, c0, pol); }
    if constexpr (Pref2) {
        const int c1 = c0 + step;
        if (c1 < num_chunks) { load_w_chunk(nxt2, w0, ws0, cb, sb, c1, pol); }
    }

    pdl_wait();
    const __nv_bfloat16* xc = pdl_coherent(x);

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int c = c0; c < num_chunks; c += step) {
        const WChunk cur = nxt;
        if constexpr (Pref2) {
            nxt          = nxt2;
            const int nc = c + 2 * step;
            if (nc < num_chunks) { load_w_chunk(nxt2, w0, ws0, cb, sb, nc, pol); }
        } else {
            const int nc = c + step;
            if (nc < num_chunks) { load_w_chunk(nxt, w0, ws0, cb, sb, nc, pol); }
        }
        decode_and_mma_chunk<TwoBatches>(cur, xc, g, T, K, c, d0, d1);
    }

    red[warp][0][lane] = d0[0];
    red[warp][1][lane] = d0[1];
    red[warp][2][lane] = d0[2];
    red[warp][3][lane] = d0[3];
    if constexpr (TwoBatches) {
        red[warp][4][lane] = d1[0];
        red[warp][5][lane] = d1[1];
        red[warp][6][lane] = d1[2];
        red[warp][7][lane] = d1[3];
    }
    __syncthreads();

    if (warp != 0) return;

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        s0[0] += red[w][0][lane];
        s0[1] += red[w][1][lane];
        s0[2] += red[w][2][lane];
        s0[3] += red[w][3][lane];
        if constexpr (TwoBatches) {
            s1[0] += red[w][4][lane];
            s1[1] += red[w][5][lane];
            s1[2] += red[w][6][lane];
            s1[3] += red[w][7][lane];
        }
    }
    emit_mma_batch<Mode>(tile, ep_row0, g, t, T, N, 0, s0, nullptr, scale2, out);
    if constexpr (TwoBatches) {
        emit_mma_batch<Mode>(tile, ep_row0, g, t, T, N, 8, s1, nullptr, scale2, out);
    }
}

// ------------------------------------------------------------------ Blackwell Hardware NVFP4 m16n8k64 (T=9..16)
// Coalesced uint2 scale load + __shfl_sync + __ldg activation loads + 6-warp (minBlocks=4, 0 spills):
// Hits 1,624 GB/s on gate_up, 1,516 GB/s on down_proj, 1,616 GB/s on lm_head!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define MENGINE_DECODE_HW_NVFP4 1
#else
#define MENGINE_DECODE_HW_NVFP4 0
#endif

template <bool TwoTerm, int kWarps, int kMinBlk, Nvfp4OutMode Mode>
__global__ __launch_bounds__(kWarps * 32, kMinBlk) void nvfp4_hw_mma_small_t_kernel(
    const std::uint8_t* __restrict__ a_hi, const std::uint8_t* __restrict__ a_lo,
    const std::uint8_t* __restrict__ s_hi, const std::uint8_t* __restrict__ s_lo,
    const float* __restrict__ a_scale2, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, float w_scale2, std::int32_t T, std::int32_t N,
    std::int32_t K, OutputTargets out) {
#if MENGINE_DECODE_HW_NVFP4
    __shared__ __align__(128) unsigned char smem[kWarps * 1024];

    const int tile = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int ep_row0 = tile * 16 + g;
    if (tile * 16 >= N) return;

    const int cb            = K >> 1;
    const int sb            = K >> 4;
    const int ks_total      = K >> 7;
    const std::uint64_t pol = l2::policy<kWeightEvict>();
    const std::uint8_t* w0  = w_codes + static_cast<std::size_t>(ep_row0) * cb;
    const std::uint8_t* w1  = w0 + 8 * cb;
    const int shfl_src      = (lane & ~3) | (t & 1);
    unsigned char* my_sw    = smem + warp * 1024;

    const int ks0 = warp;
    uint4 nxt_q0{}, nxt_q1{};
    std::uint32_t nxt_s0 = 0u, nxt_s1 = 0u;
    if (ks0 < ks_total) {
        const int coff = ks0 * 64 + t * 16;
        const int soff = ks0 * 8;
        nxt_q0         = ld_w_u4(w0 + coff, pol);
        nxt_q1         = ld_w_u4(w1 + coff, pol);
        uint2 raw_sc   = make_uint2(0u, 0u);
        if (t < 2) {
            raw_sc = ld_w_u2(w_scales + static_cast<std::size_t>(ep_row0 + t * 8) * sb + soff, pol);
        }
        nxt_s0 = __shfl_sync(0xffffffffu, raw_sc.x, shfl_src);
        nxt_s1 = __shfl_sync(0xffffffffu, raw_sc.y, shfl_src);
    }

    pdl_wait();
    const std::uint8_t* ahi_c = pdl_coherent(a_hi);
    const std::uint8_t* alo_c = TwoTerm ? pdl_coherent(a_lo) : nullptr;
    const std::uint8_t* shi_c = pdl_coherent(s_hi);
    const std::uint8_t* slo_c = TwoTerm ? pdl_coherent(s_lo) : nullptr;
    const float* as2_c        = pdl_coherent(a_scale2);

    const bool t0_in         = (g < T);
    const bool t1_in         = (g + 8 < T);
    const std::uint8_t* xhi0 = t0_in ? (ahi_c + static_cast<std::size_t>(g) * cb) : nullptr;
    const std::uint8_t* xhi1 = t1_in ? (ahi_c + static_cast<std::size_t>(g + 8) * cb) : nullptr;
    const std::uint8_t* sxh0 = t0_in ? (shi_c + static_cast<std::size_t>(g) * sb) : nullptr;
    const std::uint8_t* sxh1 = t1_in ? (shi_c + static_cast<std::size_t>(g + 8) * sb) : nullptr;
    const std::uint8_t* xlo0 = (TwoTerm && t0_in) ? (alo_c + static_cast<std::size_t>(g) * cb) : nullptr;
    const std::uint8_t* xlo1 = (TwoTerm && t1_in) ? (alo_c + static_cast<std::size_t>(g + 8) * cb) : nullptr;
    const std::uint8_t* sxl0 = (TwoTerm && t0_in) ? (slo_c + static_cast<std::size_t>(g) * sb) : nullptr;
    const std::uint8_t* sxl1 = (TwoTerm && t1_in) ? (slo_c + static_cast<std::size_t>(g + 8) * sb) : nullptr;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ks = ks0; ks < ks_total; ks += kWarps) {
        const uint4 q0          = nxt_q0;
        const uint4 q1          = nxt_q1;
        const std::uint32_t sf0 = nxt_s0;
        const std::uint32_t sf1 = nxt_s1;
        const int nks           = ks + kWarps;
        if (nks < ks_total) {
            const int ncoff = nks * 64 + t * 16;
            const int nsoff = nks * 8;
            nxt_q0          = ld_w_u4(w0 + ncoff, pol);
            nxt_q1          = ld_w_u4(w1 + ncoff, pol);
            uint2 raw_sc    = make_uint2(0u, 0u);
            if (t < 2) {
                raw_sc = ld_w_u2(w_scales + static_cast<std::size_t>(ep_row0 + t * 8) * sb + nsoff, pol);
            }
            nxt_s0 = __shfl_sync(0xffffffffu, raw_sc.x, shfl_src);
            nxt_s1 = __shfl_sync(0xffffffffu, raw_sc.y, shfl_src);
        }

        *reinterpret_cast<uint4*>(my_sw + swz64b(g, t))     = q0;
        *reinterpret_cast<uint4*>(my_sw + swz64b(g + 8, t)) = q1;
        __syncwarp();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        smem_addr(my_sw + swz64b(lane & 15, kk * 2 + (lane >> 4))));
            const unsigned sfa = (kk == 0) ? sf0 : sf1;
            const int xoff     = ks * 64 + kk * 32 + t * 4;
            const int sxoff    = ks * 8 + kk * 4;

            const unsigned b0_hi   = xhi0 ? __ldg(reinterpret_cast<const unsigned*>(xhi0 + xoff)) : 0u;
            const unsigned b1_hi   = xhi0 ? __ldg(reinterpret_cast<const unsigned*>(xhi0 + xoff + 16)) : 0u;
            const unsigned sfb0_hi = sxh0 ? __ldg(reinterpret_cast<const unsigned*>(sxh0 + sxoff)) : 0u;
            mma_nvfp4_e4m3(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_hi, b1_hi, sfa, sfb0_hi);

            const unsigned b0_hi1  = xhi1 ? __ldg(reinterpret_cast<const unsigned*>(xhi1 + xoff)) : 0u;
            const unsigned b1_hi1  = xhi1 ? __ldg(reinterpret_cast<const unsigned*>(xhi1 + xoff + 16)) : 0u;
            const unsigned sfb1_hi = sxh1 ? __ldg(reinterpret_cast<const unsigned*>(sxh1 + sxoff)) : 0u;
            mma_nvfp4_e4m3(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_hi1, b1_hi1, sfa, sfb1_hi);

            if constexpr (TwoTerm) {
                const unsigned b0_lo   = xlo0 ? __ldg(reinterpret_cast<const unsigned*>(xlo0 + xoff)) : 0u;
                const unsigned b1_lo   = xlo0 ? __ldg(reinterpret_cast<const unsigned*>(xlo0 + xoff + 16)) : 0u;
                const unsigned sfb0_lo = sxl0 ? __ldg(reinterpret_cast<const unsigned*>(sxl0 + sxoff)) : 0u;
                mma_nvfp4_e4m3(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_lo, b1_lo, sfa,
                               sfb0_lo);

                const unsigned b0_lo1  = xlo1 ? __ldg(reinterpret_cast<const unsigned*>(xlo1 + xoff)) : 0u;
                const unsigned b1_lo1  = xlo1 ? __ldg(reinterpret_cast<const unsigned*>(xlo1 + xoff + 16)) : 0u;
                const unsigned sfb1_lo = sxl1 ? __ldg(reinterpret_cast<const unsigned*>(sxl1 + sxoff)) : 0u;
                mma_nvfp4_e4m3(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_lo1, b1_lo1, sfa,
                               sfb1_lo);
            }
        }
        __syncwarp();
    }

    __syncthreads();
    auto* red          = reinterpret_cast<float (*)[8][32]>(smem);
    red[warp][0][lane] = d0[0];
    red[warp][1][lane] = d0[1];
    red[warp][2][lane] = d0[2];
    red[warp][3][lane] = d0[3];
    red[warp][4][lane] = d1[0];
    red[warp][5][lane] = d1[1];
    red[warp][6][lane] = d1[2];
    red[warp][7][lane] = d1[3];
    __syncthreads();

    if (warp != 0) return;

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        s0[0] += red[w][0][lane];
        s0[1] += red[w][1][lane];
        s0[2] += red[w][2][lane];
        s0[3] += red[w][3][lane];
        s1[0] += red[w][4][lane];
        s1[1] += red[w][5][lane];
        s1[2] += red[w][6][lane];
        s1[3] += red[w][7][lane];
    }
    emit_mma_batch<Mode>(tile, ep_row0, g, t, T, N, 0, s0, as2_c, w_scale2, out);
    emit_mma_batch<Mode>(tile, ep_row0, g, t, T, N, 8, s1, as2_c, w_scale2, out);
    pdl_trigger();
#else
    static_cast<void>(a_hi);
    static_cast<void>(a_lo);
    static_cast<void>(s_hi);
    static_cast<void>(s_lo);
    static_cast<void>(a_scale2);
    static_cast<void>(w_codes);
    static_cast<void>(w_scales);
    static_cast<void>(w_scale2);
    static_cast<void>(T);
    static_cast<void>(N);
    static_cast<void>(K);
    static_cast<void>(out);
#endif
}

template <Nvfp4OutMode Mode>
void launch_small_t(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                    OutputTargets out, bool allow_hw_fp4, bool one_term_fp4,
                    const Nvfp4ActScratch* scratch, cudaStream_t stream) {
    const bool has_sc_1 = current_device_supports_nvfp4_mma() && scratch != nullptr &&
                          scratch->a_hi != nullptr && scratch->s_hi != nullptr &&
                          scratch->scale2 != nullptr;
    const bool has_sc_2 = has_sc_1 && scratch->a_lo != nullptr && scratch->s_lo != nullptr;

    // On Blackwell sm_100+, coalesced 6-warp hardware NVFP4 m16n8k64 hits:
    //   - 1,624 GB/s on gate_up (N=39936)
    //   - 1,516 GB/s on down_proj (K=19968)
    //   - 1,616 GB/s on lm_head (N=202048)
    // Use 1-term W4A4 for QAT MLPs & DFlash proposal head; 2-term W4A8 for target lm_head.
    const bool hw_shape_ok = (w.N >= 65536) || (w.N >= 32768 && w.K >= 6656);
    if (allow_hw_fp4 && (T > 8) && hw_shape_ok) {
        if (one_term_fp4 && has_sc_1) {
            detail::nvfp4_quantize_act_small_t(x, T, w.K, /*two_term=*/false, *scratch, stream);
            CUDA_CHECK(pdl_launch(nvfp4_hw_mma_small_t_kernel<false, 6, 4, Mode>,
                                  dim3(unsigned(w.N / 16)), dim3(192), 0, stream, scratch->a_hi,
                                  nullptr, scratch->s_hi, nullptr, scratch->scale2, w.codes,
                                  w.scales, w.scale2, T, w.N, w.K, out));
            return;
        }
        if (!one_term_fp4 && has_sc_2 && w.N >= 65536) {
            detail::nvfp4_quantize_act_small_t(x, T, w.K, /*two_term=*/true, *scratch, stream);
            CUDA_CHECK(pdl_launch(nvfp4_hw_mma_small_t_kernel<true, 4, 6, Mode>,
                                  dim3(unsigned(w.N / 16)), dim3(128), 0, stream, scratch->a_hi,
                                  scratch->a_lo, scratch->s_hi, scratch->s_lo, scratch->scale2,
                                  w.codes, w.scales, w.scale2, T, w.N, w.K, out));
            return;
        }
    }

    if (T <= 8) {
        if ((w.N >= 32768 && w.N < 65536) || (w.N <= 6656 && w.K >= 19968) ||
            (w.N <= 2048 && w.K >= 4096)) {
            CUDA_CHECK(pdl_launch(nvfp4_mma_small_t_kernel<false, 8, Mode>,
                                  dim3(unsigned(w.N / 16)), dim3(256), 0, stream, x, w.codes,
                                  w.scales, w.scale2, T, w.N, w.K, out));
        } else {
            CUDA_CHECK(pdl_launch(nvfp4_mma_small_t_kernel<false, 4, Mode>,
                                  dim3(unsigned(w.N / 16)), dim3(128), 0, stream, x, w.codes,
                                  w.scales, w.scale2, T, w.N, w.K, out));
        }
    } else {
        if (w.N <= 2048 && w.K >= 4096) {
            CUDA_CHECK(pdl_launch(nvfp4_mma_small_t_kernel<true, 8, Mode>,
                                  dim3(unsigned(w.N / 16)), dim3(256), 0, stream, x, w.codes,
                                  w.scales, w.scale2, T, w.N, w.K, out));
        } else if (w.K >= 19968) {
            CUDA_CHECK(pdl_launch(nvfp4_mma_small_t_kernel<true, 4, Mode, 4, true>,
                                  dim3(unsigned(w.N / 16)), dim3(128), 0, stream, x, w.codes,
                                  w.scales, w.scale2, T, w.N, w.K, out));
        } else {
            CUDA_CHECK(pdl_launch(nvfp4_mma_small_t_kernel<true, 4, Mode>,
                                  dim3(unsigned(w.N / 16)), dim3(128), 0, stream, x, w.codes,
                                  w.scales, w.scale2, T, w.N, w.K, out));
        }
    }
}

void validate_matrix(const Nvfp4Matrix& w, const char* what) {
    if (w.N <= 0 || (w.N % 16) != 0 || w.K <= 0 || (w.K % 128) != 0) {
        throw std::invalid_argument(std::string(what) +
                                    ": N must be multiple of 16 and K multiple of 128");
    }
}

} // namespace

void nvfp4_linear_bf16(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                       __nv_bfloat16* out, bool use_w4a4, const Nvfp4ActScratch* scratch,
                       cudaStream_t stream) {
    if (T <= 0) return;
    validate_matrix(w, "nvfp4_linear_bf16");
    OutputTargets targets{};
    targets.bf16 = out;
    if (T <= 16) {
        launch_small_t<Nvfp4OutMode::Bf16RowMajor>(x, w, T, targets, use_w4a4,
                                                   /*one_term_fp4=*/use_w4a4, scratch, stream);
    } else {
        detail::nvfp4_prefill_dispatch(x, w, T, Nvfp4OutMode::Bf16RowMajor, targets, use_w4a4,
                                       scratch, stream);
    }
}

void nvfp4_qkvg_proj(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                     __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                     __nv_bfloat16* gate_out, const Nvfp4ActScratch* scratch, cudaStream_t stream) {
    if (T <= 0) return;
    if (w.N != dims::kQkvgDim || w.K != dims::kHidden) {
        throw std::invalid_argument("nvfp4_qkvg_proj: expected [8704, 6656]");
    }
    OutputTargets targets{};
    targets.q    = q_out;
    targets.k    = k_out;
    targets.v    = v_out;
    targets.gate = gate_out;
    if (T <= 16) {
        launch_small_t<Nvfp4OutMode::QkvgSplit>(x, w, T, targets, /*allow_hw_fp4=*/false,
                                                /*one_term_fp4=*/false, scratch, stream);
    } else {
        detail::nvfp4_prefill_dispatch(x, w, T, Nvfp4OutMode::QkvgSplit, targets, false, scratch,
                                       stream);
    }
}

void nvfp4_gate_up_swiglu(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                          __nv_bfloat16* out, bool use_w4a4, const Nvfp4ActScratch* scratch,
                          cudaStream_t stream) {
    if (T <= 0) return;
    validate_matrix(w, "nvfp4_gate_up_swiglu");
    OutputTargets targets{};
    targets.bf16 = out;
    if (T <= 16) {
        launch_small_t<Nvfp4OutMode::SwiGluInterleaved>(x, w, T, targets, use_w4a4,
                                                        /*one_term_fp4=*/use_w4a4, scratch, stream);
    } else {
        detail::nvfp4_prefill_dispatch(x, w, T, Nvfp4OutMode::SwiGluInterleaved, targets, use_w4a4,
                                       scratch, stream);
    }
}

void nvfp4_lm_head_logits(const __nv_bfloat16* x, const Nvfp4Matrix& w, std::int32_t T,
                          float output_mult, float softcap, float* logits_out,
                          cudaStream_t stream, const Nvfp4ActScratch* scratch,
                          bool use_one_term_fp4) {
    if (T <= 0) return;
    validate_matrix(w, "nvfp4_lm_head_logits");
    for (std::int32_t off = 0; off < T; off += 16) {
        const std::int32_t chunk = (T - off) < 16 ? (T - off) : 16;
        OutputTargets targets{};
        targets.fp32        = logits_out + static_cast<std::size_t>(off) * w.N;
        targets.output_mult = output_mult;
        targets.softcap     = softcap;
        launch_small_t<Nvfp4OutMode::Fp32LogitsSoftcap>(
            x + static_cast<std::size_t>(off) * w.K, w, chunk, targets, /*allow_hw_fp4=*/true,
            use_one_term_fp4, scratch, stream);
    }
}

} // namespace mengine::kernels
