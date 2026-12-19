#pragma once

// Persistent per-sequence device state for Meta Muse Glimmer 1.5:
//   - 39 Local SWA-2048 BF16 rings (capacity 4096 = 2x window so speculative verify & rewind
//     up to 2048 tokens never overwrite active window slots)
//   - 5 Optional DFlash-2 context BF16 rings (capacity 4096 = 2x window)
//   - 13 Global NoPE paged KV layers (page size = 64; NVFP4 QAT default = 3,744 B/tok total,
//     or BF16 reference = 13,312 B/tok total), lazily backed by CUDA VMM in 4096-token steps.

#include "core/arena.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "mengine/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mengine::model {

struct StateOptions {
    std::int32_t max_context = 131072; // rounded up to 64-token pages
    KvCacheStorage kv_cache  = KvCacheStorage::NVFP4;
    bool has_dflash          = false;
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
    std::size_t offset          = 0;
    std::size_t bytes           = 0;
    std::size_t bytes_per_token = 0;
};

class ModelState {
public:
    static std::size_t device_bytes(const StateOptions& options);
    static std::size_t initial_device_bytes(const StateOptions& options);
    static std::vector<PositionRegion> position_regions(const StateOptions& options);
    static std::size_t bytes_per_global_token(KvCacheStorage storage) noexcept;

    explicit ModelState(const StateOptions& options, void* memory = nullptr);
    ~ModelState();
    ModelState(const ModelState&)            = delete;
    ModelState& operator=(const ModelState&) = delete;

    // Ensures physical VMM backing covers [0, needed_tokens) in every PositionRegion.
    void ensure_capacity(std::int32_t needed_tokens) {
        if (needed_tokens <= mapped_tokens_) return;
        grow_capacity(needed_tokens);
    }

    // Zeroes the fixed SWA & DFlash rings for a fresh sequence (position-addressed global KV is
    // written before it is read).
    void reset(cudaStream_t stream);

    [[nodiscard]] std::int32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::int32_t mapped_tokens() const noexcept { return mapped_tokens_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    [[nodiscard]] bool is_vmm() const noexcept { return vmm_ != nullptr; }
    [[nodiscard]] const StateOptions& options() const noexcept { return options_; }
    [[nodiscard]] unsigned char* base() const noexcept { return base_; }
    [[nodiscard]] KvCacheStorage kv_cache() const noexcept { return options_.kv_cache; }

    [[nodiscard]] const kernels::SwaKvLayer& swa_layer(std::int32_t local_idx) const {
        return swa_.at(std::size_t(local_idx));
    }
    [[nodiscard]] const kernels::GlobalKvLayer& global_layer(std::int32_t global_idx) const {
        return global_.at(std::size_t(global_idx));
    }

    [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
    [[nodiscard]] __nv_bfloat16* dflash_k_ring(std::int32_t layer) const {
        return dflash_k_.at(std::size_t(layer));
    }
    [[nodiscard]] __nv_bfloat16* dflash_v_ring(std::int32_t layer) const {
        return dflash_v_.at(std::size_t(layer));
    }

    struct Region {
        void* data        = nullptr;
        std::size_t bytes = 0;
    };
    // Fixed-size non-position-addressed device regions (SWA rings + optional DFlash rings) saved
    // in session snapshots.
    [[nodiscard]] std::vector<Region> snapshot_regions() const;

private:
    struct VmmBacking;
    void grow_capacity(std::int32_t needed_tokens);

    StateOptions options_;
    std::int32_t capacity_      = 0;
    std::int32_t mapped_tokens_ = 0;
    DeviceBuffer buffer_;
    std::unique_ptr<VmmBacking> vmm_;
    std::vector<PositionRegion> pos_regions_;
    unsigned char* base_       = nullptr;
    std::size_t bytes_         = 0;
    std::size_t mapped_bytes_  = 0;
    std::size_t fixed_bytes_   = 0;

    std::array<kernels::SwaKvLayer, dims::kLocalLayers> swa_{};
    std::array<kernels::GlobalKvLayer, dims::kGlobalLayers> global_{};
    std::array<__nv_bfloat16*, dims::kDflashLayers> dflash_k_{};
    std::array<__nv_bfloat16*, dims::kDflashLayers> dflash_v_{};
};

} // namespace mengine::model
