#pragma once

// Hybrid Attention + KV Cache kernels for Meta Muse Glimmer 1.5:
//   - 39 Local SWA-2048 RoPE (theta=500,000) layers with BF16 ring KV cache (2 MiB/layer)
//   - 13 Global NoPE layers with paged KV cache in QAT-native unit-scale NVFP4 (default) or BF16
//   - GQA 16:1 (32 Q heads, 2 KV heads, head_dim = 128)
//   - Weightless QK RMSNorm (eps=1e-5), attention scale = 3.87 / sqrt(128)
//   - Fused sigmoid(gate) output multiplication
//
// All decode/verify launchers are CUDA-graph capturable (device-side pos0_dev).

#include "mengine/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mengine::kernels {

inline constexpr std::int32_t kAttnMaxDecodeSplits = 64;
inline constexpr std::int32_t kGlobalKvPageSize    = 64;
inline constexpr std::int32_t kKvNvfp4Group        = 16;
inline constexpr std::int32_t kKvNvfp4Groups       = 128 / kKvNvfp4Group; // 8
inline constexpr std::int32_t kKvNvfp4CodeBytes    = 128 / 2;             // 64

// Paged global KV cache pointers for one global NoPE layer (page size = 64).
struct GlobalKvLayer {
    KvCacheStorage format   = KvCacheStorage::NVFP4;
    // NVFP4 planes: [pages][2][64][64] codes, [pages][2][64][8] scales
    std::uint8_t* k_codes   = nullptr;
    std::uint8_t* v_codes   = nullptr;
    std::uint8_t* k_scales  = nullptr;
    std::uint8_t* v_scales  = nullptr;
    // BF16 planes: [pages][2][64][128]
    __nv_bfloat16* k_bf16   = nullptr;
    __nv_bfloat16* v_bf16   = nullptr;
};

// Fixed 2048-slot BF16 ring buffer for one local SWA layer: [2048][2][128] each.
struct SwaKvLayer {
    __nv_bfloat16* k_ring = nullptr;
    __nv_bfloat16* v_ring = nullptr;
};

// Workspace bytes for Split-K decode/verify attention partials (up to max_T <= 16).
[[nodiscard]] std::size_t attention_decode_workspace_bytes(std::int32_t max_T = 16) noexcept;

// ------------------------------------------------------------------ QK-norm + RoPE + KV write
// Local SWA layer:
//   - Applies weightless RMSNorm (eps=1e-5) + NeoX split-half RoPE (theta=500000) to Q and K.
//   - If `write_ring` is true (decode/verify, T <= 2048): writes K and V directly into ring.
//   - If `write_ring` is false (prefill chunk): writes normalized+RoPE'd K back into `k_inout`
//     (and leaves `v_in` untouched) so prefill attention can read ring + chunk without overwriting
//     slots needed by early tokens in a >2048 chunk. Call `swa_kv_ring_commit` after attention.
void qk_norm_rope_local(
    __nv_bfloat16* q_inout, __nv_bfloat16* k_inout, const __nv_bfloat16* v_in,
    const SwaKvLayer& swa, std::int32_t T, std::int32_t pos0_host, const std::int32_t* pos0_dev,
    bool write_ring, cudaStream_t stream, const std::int32_t* rope_positions_dev = nullptr);

// Commits the last min(T, 2048) tokens of a prefill chunk [pos0_host, pos0_host + T) into `swa`.
void swa_kv_ring_commit(const __nv_bfloat16* k_chunk, const __nv_bfloat16* v_chunk,
                        const SwaKvLayer& swa, std::int32_t T, std::int32_t pos0_host,
                        cudaStream_t stream);

// Global NoPE layer:
//   - Applies weightless RMSNorm (eps=1e-5) to Q and K (NO RoPE).
//   - Writes K and V directly into paged `global_kv` (NVFP4 quantized or BF16).
void qk_norm_global_kv_write(
    __nv_bfloat16* q_inout, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const GlobalKvLayer& global_kv, std::int32_t T, std::int32_t pos0_host,
    const std::int32_t* pos0_dev, cudaStream_t stream);

// ------------------------------------------------------------------ Attention (with fused gate)
// Local SWA-2048 attention (attends [max(0, q_pos - 2047), q_pos]) with fused sigmoid(gate).
//   - Decode/Verify (`T <= 16` or `pos0_dev != nullptr`): reads directly from `swa` ring.
//   - Prefill (`T > 16` and `pos0_dev == nullptr`): reads past `< pos0_host` from `swa` ring and
//     current chunk `[pos0_host, pos0_host + T)` from `k_chunk`/`v_chunk`.
void attention_local_swa(
    const __nv_bfloat16* q, const __nv_bfloat16* k_chunk, const __nv_bfloat16* v_chunk,
    const __nv_bfloat16* gate, const SwaKvLayer& swa, std::int32_t T, std::int32_t pos0_host,
    const std::int32_t* pos0_dev, __nv_bfloat16* attn_out, float* decode_ws, cudaStream_t stream,
    const std::uint16_t* tree_mask_dev = nullptr, const std::int8_t* tree_depth_dev = nullptr);

// Global NoPE attention (attends [0, q_pos]) over paged NVFP4 or BF16 KV cache with fused
// sigmoid(gate).
void attention_global_nope(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, const GlobalKvLayer& global_kv,
    std::int32_t T, std::int32_t pos0_host, const std::int32_t* pos0_dev, __nv_bfloat16* attn_out,
    float* decode_ws, cudaStream_t stream,
    const std::uint16_t* tree_mask_dev = nullptr, const std::int8_t* tree_depth_dev = nullptr);

// Single-launch compaction of accepted verify-tree KV slots from `pos0 + path[d]` -> `pos0 + d`
// across all 39 local SWA rings and 13 global NoPE layers (NO-OP when path[d] == d for all d).
struct KvLayerTable {
    SwaKvLayer swa[39];
    GlobalKvLayer global[13];
};
void compact_tree_kv_cache(const KvLayerTable& layers, const std::int32_t* pos0_dev,
                           const std::int32_t* accepted_dev, const std::int32_t* path_dev,
                           cudaStream_t stream);

} // namespace mengine::kernels
