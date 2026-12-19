#pragma once

// Private workspace layout shared by token sampling and stochastic speculative acceptance
// over FP32 logits [T][dims::kVocab] (vocab = 202,048, top_k <= 64, T <= 16).

#include "kernels/common/math.h"

#include <cstddef>
#include <cstdint>

namespace mengine::kernels {

inline constexpr int kSamplerBlock            = 256;
inline constexpr int kSamplerGroupBlock       = 256;
inline constexpr int kSamplerCandidateCap     = 64;
inline constexpr int kSamplerMaxTiles         = 64;
inline constexpr int kSamplerMaxColumns       = 16;

inline bool sampler_route_ok(int token_domain, int cols) {
    return token_domain > 0 && cols > 0 && cols <= kSamplerMaxColumns;
}

inline std::int32_t sampler_num_tiles(std::int32_t token_domain, std::int32_t /*cols*/) {
    const std::int32_t blocks = div_up(token_domain, 4096);
    if (blocks < 1) return 1;
    return blocks < kSamplerMaxTiles ? blocks : kSamplerMaxTiles;
}

struct SamplingWorkspace {
    unsigned long long* partial_keys         = nullptr; // [cols][max_tiles][64]
    std::int32_t* dist_idx                   = nullptr; // [cols][64]
    float* dist_prob                         = nullptr; // [cols][64]
    std::int32_t* dist_support               = nullptr; // [cols]
    std::int32_t* group_done                 = nullptr; // [cols]
    std::int32_t* speculative_finalize_count = nullptr; // [1]
    std::int32_t partial_stride              = 0;
};

struct SamplingWorkspaceLayout {
    std::size_t partial_keys               = 0;
    std::size_t dist_idx                   = 0;
    std::size_t dist_prob                  = 0;
    std::size_t dist_support               = 0;
    std::size_t group_done                 = 0;
    std::size_t speculative_finalize_count = 0;
    std::size_t bytes                      = 0;
    std::int32_t partial_stride            = 0;

    [[nodiscard]] SamplingWorkspace bind(void* backing) const {
        auto* base = static_cast<unsigned char*>(backing);
        return {
            reinterpret_cast<unsigned long long*>(base + partial_keys),
            reinterpret_cast<std::int32_t*>(base + dist_idx),
            reinterpret_cast<float*>(base + dist_prob),
            reinterpret_cast<std::int32_t*>(base + dist_support),
            reinterpret_cast<std::int32_t*>(base + group_done),
            reinterpret_cast<std::int32_t*>(base + speculative_finalize_count),
            partial_stride,
        };
    }
};

inline SamplingWorkspaceLayout make_sampling_workspace_layout(std::int32_t token_domain,
                                                              std::int32_t columns) {
    SamplingWorkspaceLayout out;
    out.partial_stride = sampler_num_tiles(token_domain, columns);
    if (out.partial_stride < 1) out.partial_stride = 1;

    std::size_t offset = 0;
    const auto add     = [&](std::size_t bytes) {
        const std::size_t at = offset;
        offset               = align_up<256>(offset + bytes);
        return at;
    };
    out.partial_keys = add(sizeof(unsigned long long) * kSamplerCandidateCap *
                           static_cast<std::size_t>(out.partial_stride) * columns);
    out.dist_idx     = add(sizeof(std::int32_t) * kSamplerCandidateCap * columns);
    out.dist_prob    = add(sizeof(float) * kSamplerCandidateCap * columns);
    out.dist_support = add(sizeof(std::int32_t) * columns);
    out.group_done   = add(sizeof(std::int32_t) * columns);
    out.speculative_finalize_count = add(sizeof(std::int32_t));
    out.bytes                      = offset;
    return out;
}

} // namespace mengine::kernels
