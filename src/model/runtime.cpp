#include "model/runtime.h"

#include "core/device.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <chrono>
#include <stdexcept>

namespace mengine::model {
namespace {

std::int32_t choose_auto_context(const DeviceContext& dev, KvCacheStorage kv_cache,
                                 bool has_dflash, std::int32_t max_chunk,
                                 std::size_t free_after_weights) {
    WorkspaceOptions wopts{};
    wopts.max_chunk          = max_chunk;
    wopts.has_dflash         = has_dflash;
    wopts.need_nvfp4_scratch = (dev.compute_capability() >= 100);
    const std::size_t ws_b   = ModelWorkspace::device_bytes(wopts);

    // Fixed ring buffers + safety headroom (768 MiB for CUDA graphs, driver, context).
    constexpr std::size_t kHeadroom = 768ULL << 20;
    const std::size_t fixed_rings =
        std::size_t(dims::kLocalLayers) * 2 * dims::kSwaRingCap * dims::kKvDim * 2 +
        (has_dflash
             ? std::size_t(dims::kDflashLayers) * 2 * dims::kDflashRingCap * dims::kDflashKvDim * 2
             : 0);
    const std::size_t overhead = ws_b + fixed_rings + kHeadroom;
    if (free_after_weights <= overhead) {
        return 8192;
    }
    const std::size_t avail = free_after_weights - overhead;
    const std::size_t bpt   = ModelState::bytes_per_global_token(kv_cache);
    const std::size_t raw   = avail / std::max<std::size_t>(1, bpt);
    // Cap at 1,048,576 (Muse Glimmer 1.5 max_position_embeddings) and round down to 4096.
    const std::size_t capped = std::min<std::size_t>(raw, 1048576);
    const std::int32_t rounded =
        static_cast<std::int32_t>(std::max<std::size_t>(4096, (capped / 4096) * 4096));
    return rounded;
}

} // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& opts)
    : options_(opts), device_(opts.device) {
    device_.bind_to_current_thread();

    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    free_at_start_ = free_b;

    if (options_.prefill_chunk <= 0) {
        options_.prefill_chunk = 4096;
    }

    // 1. Load target NVFP4 text backbone.
    weights_ = ModelWeights::load(options_.model_dir, device_, options_.read_threads);

    // 2. Load optional DFlash-2 drafter.
    if (!options_.dflash_dir.empty()) {
        dflash_ = std::make_unique<DflashWeights>(
            DflashWeights::load(options_.dflash_dir, device_, options_.read_threads));
    }

    // 2b. Auto-load optional Muse Glimmer 1.5 native vision encoder.
    if (options_.enable_vision) {
        vision_ = VisionEncoder::try_load(options_.model_dir, device_,
                                          weights_.config.vision_use_ij_pos_encoding,
                                          options_.read_threads);
    }

    // 3. Determine context capacity (auto-size from remaining free VRAM if 0).
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::int32_t ctx = options_.max_context;
    if (ctx <= 0) {
        ctx = choose_auto_context(device_, options_.kv_cache, has_dflash(), options_.prefill_chunk,
                                  free_b);
        spdlog::info("Auto-sized max_context={} tokens ({} KV, {:.2f} GiB free after weights)", ctx,
                     kv_cache_storage_name(options_.kv_cache), double(free_b) / double(1ULL << 30));
    }
    options_.max_context = ctx;

    // 4. Allocate VMM-backed ModelState and activation ModelWorkspace.
    StateOptions sopts{};
    sopts.max_context = ctx;
    sopts.kv_cache    = options_.kv_cache;
    sopts.has_dflash  = has_dflash();
    state_            = std::make_unique<ModelState>(sopts);

    WorkspaceOptions wopts{};
    wopts.max_chunk          = options_.prefill_chunk;
    wopts.has_dflash         = has_dflash();
    wopts.need_nvfp4_scratch = (device_.compute_capability() >= 100);
    workspace_               = std::make_unique<ModelWorkspace>(wopts);

    spdlog::info(
        "mengine runtime ready on {} (sm_{}): max_ctx={} kv={} dflash={} vision={} state={:.2f}GiB "
        "(mapped={:.2f}GiB) ws={:.2f}GiB",
        device_.props.name, device_.compute_capability(), state_->capacity(),
        kv_cache_storage_name(options_.kv_cache), has_dflash() ? "on" : "off",
        has_vision() ? "on" : "off", double(state_->bytes()) / double(1ULL << 30),
        double(state_->mapped_bytes()) / double(1ULL << 30),
        double(workspace_->bytes()) / double(1ULL << 30));
}

void ModelRuntime::reset() {
    device_.bind_to_current_thread();
    state_->reset(device_.stream);
    position_ = 0;
}

void ModelRuntime::set_position(std::int32_t pos) {
    if (pos < 0 || pos > state_->capacity()) {
        throw std::out_of_range("ModelRuntime::set_position out of bounds");
    }
    state_->ensure_capacity(pos);
    position_ = pos;
}

bool ModelRuntime::prefill(std::span<const std::int32_t> tokens, PrefillStats* stats,
                           const PrefillProgressFn& on_progress,
                           const ReadCaptureHook* read_capture,
                           std::span<const PrefillImageEmbed> image_embeds) {
    device_.bind_to_current_thread();
    const auto t0           = std::chrono::steady_clock::now();
    const std::int32_t total = static_cast<std::int32_t>(tokens.size());
    if (total <= 0) {
        if (stats) *stats = {};
        return true;
    }
    if (position_ + total > state_->capacity()) {
        throw std::out_of_range("ModelRuntime::prefill exceeds max_context");
    }

    state_->ensure_capacity(position_ + total);

    const std::int32_t chunk_cap = workspace_->max_chunk();
    const std::int32_t total_end = position_ + total;
    // DFlash-2 only attends to the last 2048 context tokens; skip tap capture on earlier chunks!
    const std::int32_t df_needed_from =
        has_dflash() ? std::max(0, total_end - dims::kDflashSlidingWindow) : total_end;

    std::int32_t offset = 0;
    while (offset < total) {
        const std::int32_t n    = std::min(chunk_cap, total - offset);
        const bool is_last      = (offset + n == total);
        const std::int32_t pos0 = position_;

        CUDA_CHECK(cudaMemcpyAsync(workspace_->token_ids, tokens.data() + offset,
                                   std::size_t(n) * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   device_.stream));

        const std::int32_t chunk_end = pos0 + n;
        const bool need_df_taps      = has_dflash() && (chunk_end > df_needed_from);
        std::int32_t tap_row_off     = 0;
        std::int32_t tap_count       = 0;
        if (need_df_taps) {
            const std::int32_t first_abs = std::max(pos0, df_needed_from);
            tap_row_off                  = first_abs - pos0;
            tap_count                    = chunk_end - first_abs;
            // Clamp to dflash_tap_cap (<= 2048) defensively
            if (tap_count > workspace_->dflash_tap_cap()) {
                tap_row_off = n - workspace_->dflash_tap_cap();
                tap_count   = workspace_->dflash_tap_cap();
            }
        }

        TargetForwardOptions fopts{};
        fopts.T                   = n;
        fopts.pos0_host           = pos0;
        fopts.pos0_dev            = nullptr;
        fopts.logit_rows          = is_last ? 1 : 0;
        fopts.capture_dflash_taps = need_df_taps && (tap_count > 0);
        fopts.tap_row_offset      = tap_row_off;
        fopts.use_w4a4_mlp        = options_.use_w4a4_mlp;
        fopts.ablation            = ablation_.active ? &ablation_ : nullptr;
        ReadCaptureHook chunk_cap{};
        const ReadCaptureHook* cap_ptr = nullptr;
        if (read_capture != nullptr && (is_last || read_capture->all_chunks)) {
            chunk_cap = *read_capture;
            if (!is_last) chunk_cap.layer_reads = nullptr;
            cap_ptr = &chunk_cap;
        }
        fopts.read_capture        = cap_ptr;

        std::vector<ImageEmbedSpan> chunk_images;
        if (!image_embeds.empty()) {
            for (const auto& img : image_embeds) {
                const std::int32_t ov_lo = std::max(offset, img.token_offset);
                const std::int32_t ov_hi = std::min(offset + n, img.token_offset + img.num_tokens);
                if (ov_lo < ov_hi) {
                    const std::int32_t src_off = ov_lo - img.token_offset;
                    chunk_images.push_back(ImageEmbedSpan{
                        ov_lo - offset,
                        ov_hi - ov_lo,
                        img.embeds_dev + static_cast<std::size_t>(src_off) * dims::kHidden,
                    });
                }
            }
        }
        fopts.image_embeds = chunk_images;

        forward_target(weights_, *state_, *workspace_, workspace_->token_ids, fopts,
                       device_.stream);

        if (fopts.capture_dflash_taps && dflash_ != nullptr) {
            forward_dflash_context(*dflash_, *state_, *workspace_, tap_count, pos0 + tap_row_off,
                                   nullptr, nullptr, device_.stream);
        }

        position_ += n;
        offset += n;

        if (on_progress) {
            device_.synchronize();
            if (!on_progress(offset)) {
                return false;
            }
        }
    }

    device_.synchronize();
    if (stats) {
        stats->tokens  = total;
        stats->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

std::size_t ModelRuntime::snapshot_fixed_bytes() const noexcept {
    std::size_t sum = 0;
    for (const auto& r : state_->snapshot_regions()) sum += r.bytes;
    return sum;
}

void ModelRuntime::snapshot_fixed_to(void* host_dst) const {
    device_.bind_to_current_thread();
    auto* dst = static_cast<unsigned char*>(host_dst);
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, device_.stream));
        dst += r.bytes;
    }
    device_.synchronize();
}

void ModelRuntime::restore_fixed_from(const void* host_src, std::int32_t pos) {
    device_.bind_to_current_thread();
    state_->ensure_capacity(pos);
    const auto* src = static_cast<const unsigned char*>(host_src);
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, device_.stream));
        src += r.bytes;
    }
    device_.synchronize();
    position_ = pos;
}

std::size_t ModelRuntime::snapshot_full_bytes(std::int32_t pos) const noexcept {
    std::size_t total            = snapshot_fixed_bytes();
    const std::size_t page       = kernels::kGlobalKvPageSize;
    const std::size_t active_tok = ((std::size_t(std::max(0, pos)) + page - 1) / page) * page;
    for (const auto& pr : ModelState::position_regions(state_->options())) {
        total += std::min(pr.bytes, active_tok * pr.bytes_per_token);
    }
    return total;
}

void ModelRuntime::snapshot_full_to(void* host_dst) const {
    snapshot_full_at(host_dst, position_, nullptr);
}

void ModelRuntime::snapshot_full_at(void* host_dst, std::int32_t pos, const void* fixed_src) const {
    if (pos < 0 || pos > position_) {
        throw std::out_of_range("ModelRuntime::snapshot_full_at out of bounds");
    }
    device_.bind_to_current_thread();
    auto* dst = static_cast<unsigned char*>(host_dst);
    if (fixed_src) {
        const std::size_t fixed_nb = snapshot_fixed_bytes();
        std::memcpy(dst, fixed_src, fixed_nb);
        dst += fixed_nb;
    } else {
        for (const auto& r : state_->snapshot_regions()) {
            CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, device_.stream));
            dst += r.bytes;
        }
    }
    const std::size_t page       = kernels::kGlobalKvPageSize;
    const std::size_t active_tok = ((std::size_t(std::max(0, pos)) + page - 1) / page) * page;
    for (const auto& pr : ModelState::position_regions(state_->options())) {
        const std::size_t nb = std::min(pr.bytes, active_tok * pr.bytes_per_token);
        if (nb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst, state_->base() + pr.offset, nb, cudaMemcpyDeviceToHost,
                                       device_.stream));
            dst += nb;
        }
    }
    device_.synchronize();
}

void ModelRuntime::restore_full_from(const void* host_src, std::size_t bytes, std::int32_t pos) {
    if (bytes != snapshot_full_bytes(pos)) {
        throw std::invalid_argument("ModelRuntime::restore_full_from: byte size mismatch");
    }
    device_.bind_to_current_thread();
    state_->ensure_capacity(pos);
    const auto* src = static_cast<const unsigned char*>(host_src);
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, device_.stream));
        src += r.bytes;
    }
    const std::size_t page       = kernels::kGlobalKvPageSize;
    const std::size_t active_tok = ((std::size_t(std::max(0, pos)) + page - 1) / page) * page;
    for (const auto& pr : ModelState::position_regions(state_->options())) {
        const std::size_t nb = std::min(pr.bytes, active_tok * pr.bytes_per_token);
        if (nb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(state_->base() + pr.offset, src, nb, cudaMemcpyHostToDevice,
                                       device_.stream));
            src += nb;
        }
    }
    device_.synchronize();
    position_ = pos;
}

} // namespace mengine::model
