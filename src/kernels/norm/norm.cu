#include "kernels/norm/norm.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace mengine::kernels {
namespace {

constexpr int kH      = dims::kHidden; // 6656
constexpr int kBlocks = kH / 16;       // 416 = 13 warps
constexpr int kWarps  = kBlocks / 32;  // 13
static_assert(kH == 6656 && kBlocks == 416 && kWarps == 13);

__device__ __forceinline__ float block_sum_416(float v, float* smem) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < kWarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ void load_16_bf16_as_f32(const __nv_bfloat16* src, float (&v)[16]) {
    const auto* p   = reinterpret_cast<const uint4*>(src);
    const uint4 q0  = p[0];
    const uint4 q1  = p[1];
    const auto* b0  = reinterpret_cast<const __nv_bfloat162*>(&q0);
    const auto* b1  = reinterpret_cast<const __nv_bfloat162*>(&q1);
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

__device__ __forceinline__ void store_16_f32_as_bf16(const float (&v)[16], __nv_bfloat16* dst) {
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

__device__ __forceinline__ void load_16_f32(const float* src, float (&v)[16]) {
    const auto* p = reinterpret_cast<const float4*>(src);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f   = p[i];
        v[4 * i + 0]     = f.x;
        v[4 * i + 1]     = f.y;
        v[4 * i + 2]     = f.z;
        v[4 * i + 3]     = f.w;
    }
}

__global__ __launch_bounds__(kBlocks) void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                               const float* __restrict__ w_f32,
                                                               float eps,
                                                               __nv_bfloat16* __restrict__ out) {
    __shared__ float smem[kWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int off = tid * 16;

    float w[16];
    if (w_f32 != nullptr) { load_16_f32(w_f32 + off, w); }

    pdl_wait();
    float v[16];
    load_16_bf16_as_f32(pdl_coherent(x) + static_cast<std::size_t>(t) * kH + off, v);

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
    const float rstd = rsqrtf(block_sum_416(ss, smem) * (1.0f / float(kH)) + eps);

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = (w_f32 != nullptr) ? (v[i] * rstd * w[i]) : (v[i] * rstd);
    }

    pdl_trigger();
    store_16_f32_as_bf16(v, out + static_cast<std::size_t>(t) * kH + off);
}

template <bool HasNextNorm, bool HasTap, bool HasAblation>
__global__ __launch_bounds__(kBlocks) void post_norm_add_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const float* __restrict__ post_w, float post_eps,
    __nv_bfloat16* __restrict__ residual, const float* __restrict__ pre_w, float pre_eps,
    __nv_bfloat16* __restrict__ next_out, __nv_bfloat16* __restrict__ tap_out,
    std::int32_t tap_slot, std::int32_t tap_row_offset, const float* __restrict__ dir1,
    const float* __restrict__ w1_ptr, const float* __restrict__ dir2,
    const float* __restrict__ w2_ptr) {
    __shared__ float smem[kWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int off = tid * 16;

    float pw[16];
    load_16_f32(post_w + off, pw);
    float nw[16];
    if constexpr (HasNextNorm) { load_16_f32(pre_w + off, nw); }

    pdl_wait();
    float sub[16];
    load_16_bf16_as_f32(pdl_coherent(sub_out) + static_cast<std::size_t>(t) * kH + off, sub);

    if constexpr (HasAblation) {
        const float aw1 = (dir1 != nullptr && w1_ptr != nullptr) ? *w1_ptr : 0.0f;
        const float aw2 = (dir2 != nullptr && w2_ptr != nullptr) ? *w2_ptr : 0.0f;
        if (aw1 != 0.0f) {
            float d1[16];
            load_16_f32(dir1 + off, d1);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) dot = fmaf(sub[i], d1[i], dot);
            const float proj = block_sum_416(dot, smem) * aw1;
#pragma unroll
            for (int i = 0; i < 16; ++i) sub[i] -= proj * d1[i];
        }
        if (aw2 != 0.0f) {
            float d2[16];
            load_16_f32(dir2 + off, d2);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) dot = fmaf(sub[i], d2[i], dot);
            const float proj = block_sum_416(dot, smem) * aw2;
#pragma unroll
            for (int i = 0; i < 16; ++i) sub[i] -= proj * d2[i];
        }
    }

    float res[16];
    __nv_bfloat16* res_ptr = residual + static_cast<std::size_t>(t) * kH + off;
    load_16_bf16_as_f32(res_ptr, res);

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(sub[i], sub[i], ss);
    const float post_rstd = rsqrtf(block_sum_416(ss, smem) * (1.0f / float(kH)) + post_eps);

    // Match PyTorch BF16 sandwich semantics: post_norm outputs BF16, then adds to BF16 residual.
    uint4 res_o0, res_o1;
    auto* rp0    = reinterpret_cast<__nv_bfloat162*>(&res_o0);
    auto* rp1    = reinterpret_cast<__nv_bfloat162*>(&res_o1);
    float ss_pre = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0   = __bfloat162float(__float2bfloat16_rn(sub[2 * i + 0] * post_rstd * pw[2 * i + 0]));
        const float n1   = __bfloat162float(__float2bfloat16_rn(sub[2 * i + 1] * post_rstd * pw[2 * i + 1]));
        const __nv_bfloat162 sum2 = __floats2bfloat162_rn(res[2 * i + 0] + n0, res[2 * i + 1] + n1);
        if (i < 4) rp0[i] = sum2;
        else rp1[i - 4] = sum2;
        if constexpr (HasNextNorm) {
            const float2 rf      = __bfloat1622float2(sum2);
            res[2 * i + 0]       = rf.x;
            res[2 * i + 1]       = rf.y;
            ss_pre               = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, ss_pre));
        }
    }

    auto* res_out4 = reinterpret_cast<uint4*>(res_ptr);
    res_out4[0]    = res_o0;
    res_out4[1]    = res_o1;

    if constexpr (HasTap) {
        if (t >= tap_row_offset) {
            const int out_t = t - tap_row_offset;
            auto* dst = reinterpret_cast<uint4*>(
                tap_out + static_cast<std::size_t>(out_t) * (dims::kDflashNumTaps * kH) +
                static_cast<std::size_t>(tap_slot) * kH + off);
            dst[0] = res_o0;
            dst[1] = res_o1;
        }
    }

    if constexpr (HasNextNorm) {
        const float pre_rstd = rsqrtf(block_sum_416(ss_pre, smem) * (1.0f / float(kH)) + pre_eps);
#pragma unroll
        for (int i = 0; i < 16; ++i) res[i] = res[i] * pre_rstd * nw[i];
        pdl_trigger();
        store_16_f32_as_bf16(res, next_out + static_cast<std::size_t>(t) * kH + off);
    } else {
        pdl_trigger();
    }
}

__global__ __launch_bounds__(kBlocks) void capture_dflash_tap_kernel(
    const __nv_bfloat16* __restrict__ residual, std::int32_t row_offset, std::int32_t slot,
    __nv_bfloat16* __restrict__ tap_out) {
    const int out_t = static_cast<int>(blockIdx.x);
    const int in_t  = row_offset + out_t;
    const int tid   = static_cast<int>(threadIdx.x);
    pdl_wait();
    const auto* src = reinterpret_cast<const uint4*>(
        pdl_coherent(residual) + static_cast<std::size_t>(in_t) * kH + tid * 16);
    auto* dst = reinterpret_cast<uint4*>(
        tap_out + static_cast<std::size_t>(out_t) * (dims::kDflashNumTaps * kH) +
        static_cast<std::size_t>(slot) * kH + tid * 16);
    dst[0] = src[0];
    dst[1] = src[1];
    pdl_trigger();
}

__global__ __launch_bounds__(256) void attn_sigmoid_gate_kernel(
    __nv_bfloat16* __restrict__ attn_out, const __nv_bfloat16* __restrict__ gate,
    std::int64_t num_vec8) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= num_vec8) return;
    pdl_wait();
    auto* ap       = reinterpret_cast<uint4*>(pdl_coherent(attn_out)) + idx;
    const auto* gp = reinterpret_cast<const uint4*>(pdl_coherent(gate)) + idx;
    const uint4 av = *ap;
    const uint4 gv = *gp;
    uint4 ov;
    const auto* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    auto* ob       = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 af = __bfloat1622float2(ab[i]);
        const float2 gf = __bfloat1622float2(gb[i]);
        const float sx  = 1.0f / (1.0f + __expf(-gf.x));
        const float sy  = 1.0f / (1.0f + __expf(-gf.y));
        ob[i]           = __floats2bfloat162_rn(af.x * sx, af.y * sy);
    }
    *ap = ov;
    pdl_trigger();
}

__global__ void prepare_norm_weight_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                               std::int32_t N, float offset,
                                               float* __restrict__ dst) {
    const std::int32_t i =
        static_cast<std::int32_t>(blockIdx.x) * blockDim.x + static_cast<std::int32_t>(threadIdx.x);
    if (i < N) { dst[i] = __bfloat162float(src[i]) + offset; }
}

__global__ __launch_bounds__(256) void apply_oblique_sub_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t K, __nv_bfloat16* __restrict__ y,
    std::int32_t N, const float* __restrict__ U, const float* __restrict__ V, std::int32_t rank) {
    constexpr int kWarps = 8;
    __shared__ float s_red[kWarps];
    __shared__ float s_coeff[LayerObliqueHook::kMaxRank];

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xt = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(K);
    float acc[LayerObliqueHook::kMaxRank] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = tid; k < K; k += 256) {
        const float xv = __bfloat162float(xt[k]);
#pragma unroll
        for (int r = 0; r < LayerObliqueHook::kMaxRank; ++r) {
            if (r < rank) {
                acc[r] = fmaf(xv, V[static_cast<std::size_t>(r) * static_cast<std::size_t>(K) + k],
                              acc[r]);
            }
        }
    }

    for (int r = 0; r < rank; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_red[warp] = v;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < kWarps) ? s_red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) s_coeff[r] = s;
        }
        __syncthreads();
    }

    __nv_bfloat16* yt = y + static_cast<std::size_t>(t) * static_cast<std::size_t>(N);
    for (int n = tid; n < N; n += 256) {
        float yv = __bfloat162float(yt[n]);
#pragma unroll
        for (int r = 0; r < LayerObliqueHook::kMaxRank; ++r) {
            if (r < rank) {
                yv = fmaf(-s_coeff[r],
                          U[static_cast<std::size_t>(r) * static_cast<std::size_t>(N) + n], yv);
            }
        }
        yt[n] = __float2bfloat16_rn(yv);
    }
}

} // namespace

void rmsnorm_bf16(const __nv_bfloat16* x, const float* w_f32, std::int32_t T, float eps,
                  __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(rmsnorm_bf16_kernel, dim3(unsigned(T)), dim3(kBlocks), 0, stream, x,
                          w_f32, eps, out));
}

void post_norm_add_pre_norm_bf16(const __nv_bfloat16* sub_out, const float* post_w_f32,
                                 float post_eps, __nv_bfloat16* residual_inout,
                                 const float* pre_w_f32, float pre_eps, __nv_bfloat16* next_out,
                                 std::int32_t T, __nv_bfloat16* tap_out, std::int32_t tap_slot,
                                 std::int32_t tap_row_offset, const LayerAblationHook* ablation,
                                 cudaStream_t stream) {
    if (T <= 0) return;
    const bool has_next = (next_out != nullptr && pre_w_f32 != nullptr);
    const bool has_tap  = (tap_out != nullptr);
    const bool has_ab =
        (ablation != nullptr && (ablation->dir1 != nullptr || ablation->dir2 != nullptr));
    const float* d1 = has_ab ? ablation->dir1 : nullptr;
    const float* w1 = has_ab ? ablation->w1 : nullptr;
    const float* d2 = has_ab ? ablation->dir2 : nullptr;
    const float* w2 = has_ab ? ablation->w2 : nullptr;

    auto dispatch = [&](auto next_tag, auto tap_tag, auto ab_tag) {
        constexpr bool N = decltype(next_tag)::value;
        constexpr bool P = decltype(tap_tag)::value;
        constexpr bool A = decltype(ab_tag)::value;
        CUDA_CHECK(pdl_launch(post_norm_add_pre_norm_kernel<N, P, A>, dim3(unsigned(T)),
                              dim3(kBlocks), 0, stream, sub_out, post_w_f32, post_eps,
                              residual_inout, pre_w_f32, pre_eps, next_out, tap_out, tap_slot,
                              tap_row_offset, d1, w1, d2, w2));
    };

    if (has_next) {
        if (has_tap) {
            if (has_ab) dispatch(std::true_type{}, std::true_type{}, std::true_type{});
            else dispatch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (has_ab) dispatch(std::true_type{}, std::false_type{}, std::true_type{});
            else dispatch(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (has_tap) {
            if (has_ab) dispatch(std::false_type{}, std::true_type{}, std::true_type{});
            else dispatch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (has_ab) dispatch(std::false_type{}, std::false_type{}, std::true_type{});
            else dispatch(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
}

void capture_dflash_tap_bf16(const __nv_bfloat16* residual, std::int32_t T,
                             std::int32_t row_offset, std::int32_t slot, __nv_bfloat16* tap_out,
                             cudaStream_t stream) {
    const std::int32_t rows = T - row_offset;
    if (rows <= 0) return;
    CUDA_CHECK(pdl_launch(capture_dflash_tap_kernel, dim3(unsigned(rows)), dim3(kBlocks), 0, stream,
                          residual, row_offset, slot, tap_out));
}

void attn_sigmoid_gate_bf16(__nv_bfloat16* attn_out, const __nv_bfloat16* gate,
                            std::int64_t num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    if ((num_elements % 8) != 0) {
        throw std::invalid_argument("attn_sigmoid_gate_bf16: num_elements must be multiple of 8");
    }
    const std::int64_t num_vec8 = num_elements / 8;
    const unsigned grid         = static_cast<unsigned>((num_vec8 + 255) / 256);
    CUDA_CHECK(pdl_launch(attn_sigmoid_gate_kernel, dim3(grid), dim3(256), 0, stream, attn_out,
                          gate, num_vec8));
}

void prepare_norm_weight_f32(const __nv_bfloat16* src_bf16, std::int32_t N, float offset,
                             float* dst_f32, cudaStream_t stream) {
    if (N <= 0) return;
    prepare_norm_weight_f32_kernel<<<dim3(unsigned(div_up(N, 256))), 256, 0, stream>>>(
        src_bf16, N, offset, dst_f32);
    CUDA_CHECK(cudaGetLastError());
}

void apply_oblique_sub_bf16(const __nv_bfloat16* x, std::int32_t K, __nv_bfloat16* y,
                            std::int32_t N, std::int32_t T, const LayerObliqueHook& hook,
                            cudaStream_t stream) {
    if (T <= 0 || hook.rank <= 0 || hook.U == nullptr || hook.V == nullptr) return;
    if (hook.rank > LayerObliqueHook::kMaxRank) {
        throw std::invalid_argument("apply_oblique_sub_bf16: rank exceeds kMaxRank");
    }
    apply_oblique_sub_bf16_kernel<<<dim3(unsigned(T)), 256, 0, stream>>>(x, K, y, N, hook.U, hook.V,
                                                                         hook.rank);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mengine::kernels
