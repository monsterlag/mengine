#pragma once

// Owns GPU device context, target + optional DFlash-2 weights, VMM-backed ModelState, and
// activation workspace; executes chunked prefill and tracks committed sequence position/history.

#include "core/device.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    std::filesystem::path dflash_dir; // optional
    int device                 = 0;
    std::int32_t max_context   = 131072; // 0 = auto-size from free VRAM
    std::int32_t prefill_chunk = 4096;
    KvCacheStorage kv_cache    = KvCacheStorage::NVFP4;
    bool use_w4a4_mlp          = true;
    bool enable_vision         = true;
    int read_threads           = 8;
};

struct PrefillImageEmbed {
    std::int32_t token_offset       = 0; // offset relative to the `tokens` span passed to prefill()
    std::int32_t num_tokens         = 0;
    const __nv_bfloat16* embeds_dev = nullptr; // [num_tokens, 6656] BF16 on device
};

struct PrefillStats {
    std::int32_t tokens = 0;
    double seconds      = 0.0;
};

using PrefillProgressFn = std::function<bool(std::int32_t processed_tokens)>; // false = cancel

class ModelRuntime {
public:
    explicit ModelRuntime(const RuntimeOptions& opts);
    ~ModelRuntime() = default;

    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    // Resets sequence state for a brand-new prompt.
    void reset();

    // Sets logical committed token position (used after restoring a snapshot or in-place rewind).
    void set_position(std::int32_t pos);

    // Prefills `tokens` starting at current `position()` in chunks of `prefill_chunk`.
    // Leaves final-token logits in `workspace().logits[0..vocab)` and advances `position()` by
    // `tokens.size()`. Also updates DFlash-2 context KV rings when DFlash-2 is loaded.
    // Returns false if cancelled by `on_progress`.
    bool prefill(std::span<const std::int32_t> tokens, PrefillStats* stats = nullptr,
                 const PrefillProgressFn& on_progress                 = {},
                 const ReadCaptureHook* read_capture                  = nullptr,
                 std::span<const PrefillImageEmbed> image_embeds      = {});

    // Advances position after StepRunner commits `count` licensed tokens.
    void commit_tokens(std::int32_t count) noexcept { position_ += count; }

    // Checks whether live state can rewind in-place to `prefix_len <= position()` without
    // losing any SWA-2048 or DFlash-2 ring slots (exact because ring cap = 4096 = 2x window!).
    [[nodiscard]] bool can_rewind_in_place(std::int32_t prefix_len) const noexcept {
        if (prefix_len < 0 || prefix_len > position_) return false;
        if (position_ <= dims::kSwaRingCap) return true;
        return (position_ - prefix_len) <= (dims::kSwaRingCap - dims::kSlidingWindow);
    }

    // Snapshot / restore helpers for SessionStore (linear pinned snapshots, RAM branches, disk cache).
    [[nodiscard]] std::size_t snapshot_fixed_bytes() const noexcept;
    void snapshot_fixed_to(void* host_dst) const;
    void restore_fixed_from(const void* host_src, std::int32_t pos);

    [[nodiscard]] std::size_t snapshot_full_bytes(std::int32_t pos) const noexcept;
    void snapshot_full_to(void* host_dst) const;
    // Capture a full snapshot at prefix `pos <= position_` using optional previously captured
    // fixed-ring bytes (`fixed_src`, size == snapshot_fixed_bytes()) + append-only global KV [0..pos).
    void snapshot_full_at(void* host_dst, std::int32_t pos, const void* fixed_src = nullptr) const;
    void restore_full_from(const void* host_src, std::size_t bytes, std::int32_t pos);

    // Runtime directional ablation hooks (for mengine-ablate).
    void set_ablation(const AblationHooks& hooks) { ablation_ = hooks; }
    void clear_ablation() { ablation_ = AblationHooks{}; }
    [[nodiscard]] const AblationHooks& ablation() const noexcept { return ablation_; }

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const DeviceContext& device() const noexcept { return device_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const DflashWeights* dflash_weights() const noexcept { return dflash_.get(); }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_ != nullptr; }
    [[nodiscard]] VisionEncoder* vision_encoder() noexcept { return vision_.get(); }
    [[nodiscard]] const VisionEncoder* vision_encoder() const noexcept { return vision_.get(); }
    [[nodiscard]] bool has_vision() const noexcept { return vision_ != nullptr; }
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] ModelWorkspace& workspace() noexcept { return *workspace_; }
    [[nodiscard]] const ModelWorkspace& workspace() const noexcept { return *workspace_; }
    [[nodiscard]] std::int32_t position() const noexcept { return position_; }
    [[nodiscard]] std::int32_t max_context() const noexcept { return state_->capacity(); }
    [[nodiscard]] std::size_t device_total_bytes() const noexcept { return device_.total_vram(); }
    [[nodiscard]] std::size_t device_free_at_start() const noexcept { return free_at_start_; }

private:
    RuntimeOptions options_;
    DeviceContext device_;
    std::size_t free_at_start_ = 0;
    ModelWeights weights_;
    std::unique_ptr<DflashWeights> dflash_;
    std::unique_ptr<VisionEncoder> vision_;
    std::unique_ptr<ModelState> state_;
    std::unique_ptr<ModelWorkspace> workspace_;
    AblationHooks ablation_;
    std::int32_t position_ = 0;
};

} // namespace mengine::model
