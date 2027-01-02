#include "mengine/engine.h"

#include "core/model_dims.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mengine {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t hash_model_fingerprint(const std::filesystem::path& model_dir,
                                     const model::ModelConfig& cfg) {
    std::uint64_t h = 14695981039346656037ULL;
    auto mix = [&](std::string_view sv) {
        for (unsigned char c : sv) {
            h ^= c;
            h *= 1099511628211ULL;
        }
    };
    mix(std::filesystem::weakly_canonical(model_dir).string());
    mix(cfg.architecture);
    h ^= static_cast<std::uint64_t>(cfg.vocab_size);
    h *= 1099511628211ULL;
    h ^= static_cast<std::uint64_t>(cfg.num_hidden_layers);
    h *= 1099511628211ULL;
    return h;
}

ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                            const SamplingOverrides& ov,
                                            const std::optional<std::uint64_t>& engine_seed) {
    const SamplingPreset& p = defaults.thinking;
    ResolvedSamplingParameters r{};
    r.temperature       = ov.temperature.value_or(p.temperature);
    r.top_k             = ov.top_k.value_or(p.top_k);
    r.top_p             = ov.top_p.value_or(p.top_p);
    r.min_p             = ov.min_p.value_or(p.min_p);
    r.presence_penalty  = ov.presence_penalty.value_or(p.presence_penalty);
    r.frequency_penalty = ov.frequency_penalty.value_or(p.frequency_penalty);
    if (ov.seed.has_value()) {
        r.seed = *ov.seed;
    } else if (engine_seed.has_value()) {
        r.seed = *engine_seed;
    } else {
        static std::atomic<std::uint64_t> counter{1};
        const auto now = static_cast<std::uint64_t>(Clock::now().time_since_epoch().count());
        r.seed         = now ^ (counter.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
    }
    return r;
}

kernels::SamplingConfig to_kernel_sampling(const ResolvedSamplingParameters& r,
                                           const SpeculativeOptions& spec) {
    kernels::SamplingConfig c{};
    c.temperature          = r.temperature;
    c.top_k                = std::clamp(r.top_k, 1, 64);
    c.top_p                = r.top_p;
    c.min_p                = r.min_p;
    c.presence_penalty     = r.presence_penalty;
    c.frequency_penalty    = r.frequency_penalty;
    c.seed                 = r.seed;
    c.spec_relaxed_tau     = spec.relaxed_tau;
    c.spec_relaxed_entropy = spec.relaxed_entropy;
    return c;
}

struct StreamEvent {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta };
    Kind kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

} // namespace

// ------------------------------------------------------------------ PreparedPrompt
class PreparedPrompt::Impl {
public:
    text::PreparedText data;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary kEmpty{};
    return impl_ ? impl_->data.summary : kEmpty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats kEmpty{};
    return impl_ ? impl_->data.stats : kEmpty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ------------------------------------------------------------------ GenerationHandle
struct HandleState {
    ResolvedSamplingParameters sampling;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<StreamEvent> events;
    bool finished = false;
    GenerationResult result;
    std::exception_ptr error;
    std::atomic<bool> cancel_requested{false};

    void push_event(StreamEvent ev) {
        std::lock_guard<std::mutex> lk(mu);
        events.push_back(std::move(ev));
        cv.notify_one();
    }

    void complete(GenerationResult res) {
        std::lock_guard<std::mutex> lk(mu);
        result   = std::move(res);
        finished = true;
        cv.notify_all();
    }

    void fail(std::exception_ptr err) {
        std::lock_guard<std::mutex> lk(mu);
        error    = err;
        finished = true;
        cv.notify_all();
    }
};

class GenerationHandle::Impl {
public:
    std::shared_ptr<HandleState> state;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle() {
    if (impl_ && impl_->state) {
        impl_->state->cancel_requested.store(true, std::memory_order_release);
    }
}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && impl_->state != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters kEmpty{};
    return (impl_ && impl_->state) ? impl_->state->sampling : kEmpty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || !impl_->state) throw std::logic_error("GenerationHandle::wait on empty handle");
    auto& st = *impl_->state;

    while (true) {
        std::deque<StreamEvent> batch;
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(st.mu);
            st.cv.wait_for(lk, std::chrono::milliseconds(10), [&]() {
                return !st.events.empty() || st.finished || cancellation.requested();
            });
            if (cancellation.requested()) {
                st.cancel_requested.store(true, std::memory_order_release);
            }
            batch.swap(st.events);
            done = st.finished;
        }
        if (sink != nullptr) {
            for (auto& ev : batch) {
                switch (ev.kind) {
                case StreamEvent::Kind::Start:
                    sink->start(std::move(ev.start));
                    break;
                case StreamEvent::Kind::Progress:
                    sink->progress(std::move(ev.progress));
                    break;
                case StreamEvent::Kind::Timing:
                    sink->timing(std::move(ev.timing));
                    break;
                case StreamEvent::Kind::Delta:
                    sink->publish(std::move(ev.delta));
                    break;
                }
            }
        }
        if (done) {
            std::lock_guard<std::mutex> lk(st.mu);
            if (st.error) std::rethrow_exception(st.error);
            return std::move(st.result);
        }
    }
}

// ------------------------------------------------------------------ Engine::Impl
struct QueuedRequest {
    text::PreparedText prompt;
    RequestOptions options;
    std::shared_ptr<HandleState> handle;
    Clock::time_point submit_time;
    Clock::time_point deadline;
};

class Engine::Impl {
public:
    explicit Impl(EngineOptions opts) : options_(std::move(opts)) {
        if (options_.model_dir.empty()) {
            throw StartupError("EngineOptions::model_dir is required");
        }

        // Auto-discover sibling dflash2 directory if not explicitly passed and backend allows DFlash.
        if (options_.dflash_dir.empty() &&
            (options_.speculative.backend == SpeculativeBackend::Auto ||
             options_.speculative.backend == SpeculativeBackend::DFlash)) {
            const auto sibling = options_.model_dir.parent_path() / "dflash2";
            const auto child   = options_.model_dir / "dflash2";
            if (std::filesystem::exists(child / "config.json")) {
                options_.dflash_dir = child;
            } else if (std::filesystem::exists(sibling / "config.json")) {
                options_.dflash_dir = sibling;
            }
        }

        const auto load_t0 = Clock::now();
        frontend_ = std::make_unique<text::TextFrontend>(
            text::TextFrontend::load(options_.model_dir, options_.chat_template_path));

        model::RuntimeOptions ropts{};
        ropts.model_dir     = options_.model_dir;
        ropts.dflash_dir    = (options_.speculative.backend == SpeculativeBackend::None ||
                               options_.speculative.backend == SpeculativeBackend::Lookup)
                                  ? std::filesystem::path{}
                                  : options_.dflash_dir;
        ropts.device        = options_.device;
        ropts.max_context   = static_cast<std::int32_t>(options_.max_context);
        ropts.prefill_chunk = static_cast<std::int32_t>(options_.prefill_chunk);
        ropts.kv_cache      = options_.kv_cache;
        ropts.use_w4a4_mlp  = options_.use_w4a4_mlp;
        ropts.enable_vision = options_.enable_vision;
        ropts.read_threads  = options_.read_threads;

        runtime_ = std::make_unique<model::ModelRuntime>(ropts);
        options_.max_context = static_cast<std::uint32_t>(runtime_->max_context());

        const bool enable_dflash =
            runtime_->has_dflash() &&
            (options_.speculative.backend == SpeculativeBackend::Auto ||
             options_.speculative.backend == SpeculativeBackend::DFlash);
        runner_ = std::make_unique<model::StepRunner>(*runtime_, options_.use_cuda_graph,
                                                      enable_dflash);
        runner_->warmup_graphs();

        sessions_ = std::make_unique<engine::SessionStore>(
            options_.snapshots, options_.ram_cache_max_bytes, options_.max_branches);
        if (!options_.kv_cache_dir.empty()) {
            engine::SessionStore::DiskCacheConfig dcfg{};
            dcfg.dir         = options_.kv_cache_dir;
            dcfg.max_bytes   = options_.kv_cache_max_bytes;
            dcfg.fingerprint = hash_model_fingerprint(options_.model_dir, runtime_->weights().config);
            dcfg.kv_format   = static_cast<std::uint8_t>(options_.kv_cache);
            dcfg.dflash      = enable_dflash ? 1 : 0;
            dcfg.max_context = runtime_->max_context();
            sessions_->enable_disk_cache(dcfg);
        }

        const int max_df = options_.speculative.max_dflash_drafts > 0
                               ? int(options_.speculative.max_dflash_drafts)
                               : engine::SpeculationController::kMaxDflashDrafts;
        const int max_lk = options_.speculative.max_lookup_drafts > 0
                               ? int(options_.speculative.max_lookup_drafts)
                               : engine::SpeculationController::kMaxLookupDrafts;
        SpeculativeBackend effective_backend = options_.speculative.backend;
        if (effective_backend == SpeculativeBackend::DFlash && !enable_dflash) {
            effective_backend = SpeculativeBackend::None;
        }
        spec_ctrl_ = std::make_unique<engine::SpeculationController>(effective_backend, max_df, max_lk);

        // Pre-encode thinking-budget forced exit sequence: `<|eom|><|start|>assistant to=user<|message|>`
        force_user_tokens_ = frontend_->tokenizer().encode(
            "<|eom|><|start|>assistant to=user<|message|>", /*recognize_special=*/true);

        load_summary_.architecture = runtime_->weights().config.architecture;
        load_summary_.model_name   = options_.model_dir.filename().string();
        if (load_summary_.model_name.empty() || load_summary_.model_name == "model") {
            load_summary_.model_name = options_.model_dir.parent_path().filename().string();
        }
        load_summary_.model_dir            = options_.model_dir;
        load_summary_.load_seconds         = std::chrono::duration<double>(Clock::now() - load_t0).count();
        load_summary_.bytes_read           = runtime_->weights().metrics.bytes_read +
                                             (runtime_->dflash_weights()
                                                  ? runtime_->dflash_weights()->metrics.bytes_read
                                                  : 0) +
                                             (runtime_->vision_encoder()
                                                  ? runtime_->vision_encoder()->metrics().bytes_read
                                                  : 0);
        load_summary_.host_to_device_bytes = runtime_->weights().metrics.h2d_bytes +
                                             (runtime_->dflash_weights()
                                                  ? runtime_->dflash_weights()->metrics.h2d_bytes
                                                  : 0) +
                                             (runtime_->vision_encoder()
                                                  ? runtime_->vision_encoder()->metrics().h2d_bytes
                                                  : 0);

        available_.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            stopping_ = true;
            for (auto& q : queue_) {
                q.handle->fail(std::make_exception_ptr(
                    RequestError(RequestErrorKind::Unavailable, "engine shutting down")));
            }
            queue_.clear();
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    EngineOptions options_;
    std::unique_ptr<text::TextFrontend> frontend_;
    std::unique_ptr<model::ModelRuntime> runtime_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SessionStore> sessions_;
    std::unique_ptr<engine::SpeculationController> spec_ctrl_;
    text::PromptLookup prompt_lookup_;
    std::vector<TokenId> force_user_tokens_;
    std::vector<TokenId> live_seq_;
    std::vector<TokenId> live_key_seq_;

    LoadSummary load_summary_;
    std::atomic<bool> available_{false};

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<QueuedRequest> queue_;
    bool stopping_                = false;
    bool active_request_          = false;
    bool last_allow_reuse_        = false;
    bool last_allow_disk_kv_      = false;
    std::int32_t last_prompt_len_ = 0;
    std::thread worker_;

    mutable std::mutex stats_mu_;
    RuntimeStats stats_{};

    void worker_loop() {
        runtime_->device().bind_to_current_thread();
        while (true) {
            QueuedRequest req;
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) {
                    lk.unlock();
                    const std::int32_t snap_pos =
                        last_prompt_len_ >= 1024 ? last_prompt_len_ : runtime_->position();
                    if (last_allow_disk_kv_ && sessions_->disk_cache_enabled() && snap_pos >= 1024) {
                        sessions_->save_disk_branch(*runtime_, live_key_seq_, /*min_delta_tokens=*/0,
                                                    snap_pos);
                    }
                    return;
                }
                req = std::move(queue_.front());
                queue_.pop_front();
                active_request_ = true;
            }

            bool completed = false;
            try {
                if (req.handle->cancel_requested.load(std::memory_order_acquire)) {
                    throw RequestError(RequestErrorKind::Cancelled, "request cancelled in queue");
                }
                if (req.deadline != Clock::time_point{} && Clock::now() > req.deadline) {
                    throw RequestError(RequestErrorKind::QueueTimeout, "request timed out in queue");
                }
                auto res = execute_request(req);
                req.handle->complete(std::move(res));
                completed = true;
            } catch (...) {
                req.handle->fail(std::current_exception());
            }

            bool has_queued = false;
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                active_request_ = false;
                has_queued      = !queue_.empty();
            }

            // Persist prompt-boundary disk KV checkpoint off the client-facing hot path when idle.
            // Snapshotting at `last_prompt_len_` uses the fixed rings captured at end of prefill
            // plus append-only global KV [0..last_prompt_len_), guaranteeing a 100% prefix match
            // on the next turn even when the model emitted thinking tokens that the client strips.
            if (completed && !has_queued && last_allow_disk_kv_ && sessions_->disk_cache_enabled() &&
                last_prompt_len_ >= 1024) {
                sessions_->save_disk_branch(*runtime_, live_key_seq_, engine::kDiskCheckpointInterval,
                                            last_prompt_len_);
            }
        }
    }

    // Adapter sink forwarding OutputSession deltas into HandleState's event queue.
    struct HandleSink final : OutputSink {
        HandleState& h;
        explicit HandleSink(HandleState& handle) : h(handle) {}
        void start(GenerationStart s) override {
            StreamEvent ev;
            ev.kind  = StreamEvent::Kind::Start;
            ev.start = std::move(s);
            h.push_event(std::move(ev));
        }
        void progress(PromptProgress p) override {
            StreamEvent ev;
            ev.kind     = StreamEvent::Kind::Progress;
            ev.progress = std::move(p);
            h.push_event(std::move(ev));
        }
        void timing(GenerationTimingObservation t) override {
            StreamEvent ev;
            ev.kind   = StreamEvent::Kind::Timing;
            ev.timing = std::move(t);
            h.push_event(std::move(ev));
        }
        void publish(OutputDelta d) override {
            StreamEvent ev;
            ev.kind  = StreamEvent::Kind::Delta;
            ev.delta = std::move(d);
            h.push_event(std::move(ev));
        }
    };

    GenerationResult execute_request(QueuedRequest& req) {
        const auto req_t0 = Clock::now();
        const auto& ptoks = req.prompt.token_ids;
        const auto& pkeys =
            (req.prompt.cache_key_ids.size() == ptoks.size()) ? req.prompt.cache_key_ids : ptoks;
        const std::int32_t prompt_len = static_cast<std::int32_t>(ptoks.size());
        const std::int32_t max_ctx    = runtime_->max_context();

        if (prompt_len <= 0) {
            throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
        }
        if (!req.prompt.image_spans.empty() && !runtime_->has_vision()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "vision encoder is disabled or unavailable in this checkpoint "
                               "(restart without --no-vision)");
        }
        if (prompt_len >= max_ctx) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt length (" + std::to_string(prompt_len) +
                                   ") meets or exceeds max_context (" + std::to_string(max_ctx) + ")");
        }

        const bool allow_reuse =
            req.prompt.allow_prefix_reuse && req.options.execution.allow_prefix_reuse;

        // 1. Prefix reuse: live zero-copy rewind -> linear pinned snapshots -> parked branches -> disk cache.
        // Uses vision-safe `pkeys` / `live_key_seq_` so distinct images of identical size never collide.
        std::int32_t reused = 0;
        bool restored_any   = false;
        if (allow_reuse && prompt_len > 1) {
            const std::size_t live_lcp = engine::common_prefix(live_key_seq_, pkeys);
            std::int32_t live_target =
                static_cast<std::int32_t>(std::min<std::size_t>(live_lcp, std::size_t(prompt_len - 1)));
            for (const auto& sp : req.prompt.image_spans) {
                if (live_target > sp.token_offset && live_target < sp.token_offset + sp.num_tokens) {
                    live_target = sp.token_offset;
                    break;
                }
            }

            // Check parked branches & disk cache to see if any beats live reuse.
            auto ram_match  = sessions_->find_best_branch(pkeys);
            auto disk_match = sessions_->find_best_disk(pkeys);
            const std::int32_t ram_pos  = ram_match ? ram_match->position : 0;
            const std::int32_t disk_pos = disk_match ? disk_match->position : 0;

            const bool live_can_rewind =
                live_target > 0 && runtime_->can_rewind_in_place(live_target);
            const std::int32_t best_live = live_can_rewind ? live_target : 0;

            if (best_live > 0 && best_live >= ram_pos && best_live >= disk_pos) {
                runtime_->set_position(best_live);
                sessions_->drop_above(best_live);
                reused = best_live;
            } else {
                // Park live conversation before diverging if it was non-trivial.
                // Park at `last_prompt_len_` (clean pre-thinking prompt boundary) so returning
                // turns always match even after reasoning or tool-call re-serialization.
                const std::int32_t park_pos =
                    (last_prompt_len_ >= 256 && last_prompt_len_ <= runtime_->position())
                        ? last_prompt_len_
                        : runtime_->position();
                if (park_pos >= 256 && live_lcp < std::size_t(park_pos) / 2) {
                    sessions_->park_branch(*runtime_, live_key_seq_,
                                           ram_match ? ram_match->id : 0, park_pos);
                    if (last_allow_disk_kv_ && sessions_->disk_cache_enabled() && park_pos >= 1024) {
                        sessions_->save_disk_branch(*runtime_, live_key_seq_, /*min_delta_tokens=*/0,
                                                    park_pos);
                    }
                }
                if (ram_pos > 0 && ram_pos >= disk_pos) {
                    reused       = sessions_->restore_branch(*runtime_, ram_match->id);
                    restored_any = (reused > 0);
                } else if (disk_pos > 0) {
                    reused       = sessions_->restore_disk(*runtime_, disk_match->id);
                    restored_any = (reused > 0);
                } else if (live_lcp > 0) {
                    reused       = sessions_->restore_best(*runtime_, live_lcp, std::size_t(prompt_len));
                    restored_any = (reused > 0);
                }
            }
        }

        last_prompt_len_    = 0;
        last_allow_disk_kv_ = false;
        if (reused == 0) {
            runtime_->reset();
            sessions_->clear();
        }
        live_seq_.assign(ptoks.begin(), ptoks.begin() + reused);
        live_key_seq_.assign(pkeys.begin(), pkeys.begin() + reused);

        HandleSink sink(*req.handle);
        const bool streaming = (req.handle->consumer_mode == OutputConsumerMode::Streaming);
        if (streaming) {
            sink.start(GenerationStart{req.prompt.summary, static_cast<std::uint32_t>(reused)});
        }

        // 2a. Encode any uncached images overlapping [reused, prompt_len) through the vision tower.
        DeviceBuffer img_embed_buf;
        std::vector<model::PrefillImageEmbed> prefill_images;
        if (!req.prompt.image_spans.empty()) {
            std::size_t encode_tokens = 0;
            for (const auto& sp : req.prompt.image_spans) {
                if (sp.token_offset + sp.num_tokens > reused) {
                    encode_tokens += static_cast<std::size_t>(sp.num_tokens);
                }
            }
            if (encode_tokens > 0) {
                img_embed_buf =
                    DeviceBuffer(encode_tokens * dims::kHidden * sizeof(__nv_bfloat16));
                auto* dst_base     = static_cast<__nv_bfloat16*>(img_embed_buf.p);
                std::size_t cursor = 0;
                for (const auto& sp : req.prompt.image_spans) {
                    if (sp.token_offset + sp.num_tokens <= reused) continue;
                    __nv_bfloat16* slot = dst_base + cursor * dims::kHidden;
                    runtime_->vision_encoder()->encode_image(
                        sp.image.patches_bf16.data(), sp.image.grid_h, sp.image.grid_w, slot,
                        runtime_->device().stream, sp.image.content_hash);
                    const std::int32_t rel_off = sp.token_offset - reused;
                    if (rel_off >= 0) {
                        prefill_images.push_back(
                            model::PrefillImageEmbed{rel_off, sp.num_tokens, slot});
                    } else {
                        const std::int32_t skip = -rel_off;
                        prefill_images.push_back(model::PrefillImageEmbed{
                            0, sp.num_tokens - skip,
                            slot + static_cast<std::size_t>(skip) * dims::kHidden});
                    }
                    cursor += static_cast<std::size_t>(sp.num_tokens);
                }
            }
        }

        // 2b. Prefill the uncached prompt suffix.
        const auto prefill_span =
            std::span<const TokenId>(ptoks.data() + reused, std::size_t(prompt_len - reused));
        model::PrefillStats pstats{};
        const auto prefill_t0 = Clock::now();
        auto on_progress = [&](std::int32_t done_new) -> bool {
            if (req.handle->cancel_requested.load(std::memory_order_acquire)) return false;
            if (streaming && req.handle->observation.prompt_progress) {
                PromptProgress pp{};
                pp.total_prompt_tokens     = static_cast<std::uint32_t>(prompt_len);
                pp.reused_prompt_tokens    = static_cast<std::uint32_t>(reused);
                pp.processed_prompt_tokens = static_cast<std::uint32_t>(reused + done_new);
                pp.elapsed_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - prefill_t0)
                        .count());
                sink.progress(pp);
            }
            return true;
        };

        const bool prefill_ok =
            runtime_->prefill(prefill_span, &pstats, on_progress, nullptr, prefill_images);
        if (!prefill_ok) {
            throw RequestError(RequestErrorKind::Cancelled, "request cancelled during prefill");
        }
        live_seq_.assign(ptoks.begin(), ptoks.end());
        live_key_seq_.assign(pkeys.begin(), pkeys.end());

        last_allow_reuse_   = allow_reuse;
        last_allow_disk_kv_ = allow_reuse && req.options.execution.allow_disk_kv_cache;
        last_prompt_len_    = prompt_len;
        // Snapshot fixed ring state at end of prompt for fast linear rollback & prompt-boundary
        // RAM/disk persistence (disk I/O runs asynchronously off the TTFT hot path).
        if (prompt_len >= 256) {
            sessions_->take(*runtime_);
        }

        // 3. Configure sampling & run first_token() + decode/speculation loop.
        const auto kscfg = to_kernel_sampling(req.handle->sampling, options_.speculative);
        runner_->set_sampling(kscfg);

        text::OutputSession out_sess(frontend_->tokenizer(),
                                     runtime_->weights().config.eos_token_ids, req.options.stop,
                                     req.options.output, req.prompt.tool_schemas,
                                     streaming ? &sink : nullptr);

        const std::uint32_t ctx_room = static_cast<std::uint32_t>(max_ctx - prompt_len);
        const std::uint32_t max_out  = req.options.execution.requested_output_tokens > 0
                                           ? std::min(req.options.execution.requested_output_tokens, ctx_room)
                                           : ctx_room;

        const auto gen_t0 = Clock::now();
        auto first        = runner_->first_token(prompt_len);
        const double ttft = std::chrono::duration<double>(Clock::now() - req_t0).count();

        std::vector<TokenId> generated;
        generated.reserve(std::min<std::uint32_t>(max_out, 4096));

        TokenId anchor = first.licensed[0];
        generated.push_back(anchor);
        live_seq_.push_back(anchor);
        live_key_seq_.push_back(anchor);

        bool stopped       = out_sess.push_token(anchor);
        FinishReason finish_fallback = FinishReason::OutputLimit;

        std::vector<TokenId> dflash_drafts(first.dflash_drafts,
                                           first.dflash_drafts + first.dflash_count);
        std::array<TokenId, 5> dflash_tree_alts{};
        bool has_tree_alts = first.has_tree_alts;
        if (has_tree_alts) {
            std::memcpy(dflash_tree_alts.data(), first.dflash_tree_alts,
                        sizeof(dflash_tree_alts));
        }
        std::vector<float> draft_conf(first.draft_conf, first.draft_conf + first.dflash_count);
        std::vector<float> draft_conf_exp(first.draft_conf_expected,
                                          first.draft_conf_expected + first.dflash_count);
        std::array<TokenId, engine::SpeculationController::kMaxLookupDrafts> lookup_buf{};

        SpeculativeStats req_spec{};
        req_spec.backend = spec_ctrl_->backend();
        req_spec.accepted_per_position.assign(dims::kMaxDrafts, 0);

        ThinkingBudgetStats think_stats{};
        think_stats.configured_budget = req.options.execution.thinking.budget;

        double decode_seconds       = first.seconds;
        std::uint64_t decode_steps  = 1;

        while (!stopped && generated.size() < max_out && runtime_->position() + 1 < max_ctx) {
            if (req.handle->cancel_requested.load(std::memory_order_acquire)) {
                finish_fallback = FinishReason::Cancelled;
                break;
            }

            // Thinking budget enforcement: cleanly exit `to=self` -> `to=user` if exceeded.
            if (think_stats.configured_budget.has_value() && !think_stats.applied &&
                out_sess.in_reasoning() &&
                out_sess.reasoning_tokens() >= *think_stats.configured_budget &&
                !force_user_tokens_.empty() &&
                runtime_->position() + std::int32_t(force_user_tokens_.size()) + 2 < max_ctx) {
                think_stats.applied = true;
                think_stats.model_thinking_tokens = out_sess.reasoning_tokens();
                // Commit pending anchor + injected exit sequence via prefill.
                std::vector<TokenId> inject;
                inject.reserve(1 + force_user_tokens_.size());
                inject.push_back(anchor);
                inject.insert(inject.end(), force_user_tokens_.begin(), force_user_tokens_.end());
                runtime_->prefill(inject);
                live_seq_.insert(live_seq_.end(), force_user_tokens_.begin(), force_user_tokens_.end());
                live_key_seq_.insert(live_key_seq_.end(), force_user_tokens_.begin(),
                                     force_user_tokens_.end());
                out_sess.force_enter_user_content();
                think_stats.injected_tokens = static_cast<std::uint32_t>(force_user_tokens_.size());

                auto next_first = runner_->first_token(runtime_->position());
                decode_seconds += next_first.seconds;
                ++decode_steps;
                anchor = next_first.licensed[0];
                generated.push_back(anchor);
                live_seq_.push_back(anchor);
                live_key_seq_.push_back(anchor);
                stopped = out_sess.push_token(anchor);
                dflash_drafts.assign(next_first.dflash_drafts,
                                     next_first.dflash_drafts + next_first.dflash_count);
                has_tree_alts = next_first.has_tree_alts;
                if (has_tree_alts) {
                    std::memcpy(dflash_tree_alts.data(), next_first.dflash_tree_alts,
                                sizeof(dflash_tree_alts));
                }
                draft_conf.assign(next_first.draft_conf,
                                  next_first.draft_conf + next_first.dflash_count);
                draft_conf_exp.assign(next_first.draft_conf_expected,
                                      next_first.draft_conf_expected + next_first.dflash_count);
                continue;
            }

            // Compute available budget & drafts from DFlash-2 and PromptLookup.
            const std::int32_t room_out = static_cast<std::int32_t>(max_out - generated.size());
            const std::int32_t room_ctx = max_ctx - runtime_->position() - 1;
            const std::int32_t max_k    = std::clamp(std::min(room_out - 1, room_ctx), 0, dims::kMaxDrafts);

            std::uint32_t lk_avail = 0;
            float lk_prob          = 0.0f;
            int lk_win             = 0;
            if (max_k > 0 && (spec_ctrl_->backend() == SpeculativeBackend::Auto ||
                              spec_ctrl_->backend() == SpeculativeBackend::Lookup)) {
                lk_avail = prompt_lookup_.propose(
                    live_seq_, std::span<TokenId>(lookup_buf.data(), std::size_t(max_k)));
                if (lk_avail > 0) {
                    lk_prob = std::exp(prompt_lookup_.log_probability());
                    lk_win  = prompt_lookup_.last_window();
                }
            }

            const int df_avail = std::min<int>(int(dflash_drafts.size()), max_k);
            const auto dec     = spec_ctrl_->decide(df_avail, int(lk_avail), lk_prob, lk_win,
                                                    draft_conf, draft_conf_exp);

            std::span<const TokenId> offered;
            bool from_dflash = false;
            if (dec.source == engine::SpecSource::DFlash && dec.k > 0) {
                offered     = std::span<const TokenId>(dflash_drafts.data(), std::size_t(dec.k));
                from_dflash = true;
            } else if (dec.source == engine::SpecSource::Lookup && dec.k > 0) {
                offered     = std::span<const TokenId>(lookup_buf.data(), std::size_t(dec.k));
                from_dflash = false;
            }

            static const bool kTreeEnabled = [] {
                const char* e = std::getenv("MENGINE_SPEC_TREE");
                return (e != nullptr && e[0] == '1' && e[1] == '\0');
            }();
            const bool use_tree_step =
                kTreeEnabled && has_tree_alts && (dec.source == engine::SpecSource::DFlash) &&
                (dflash_drafts.size() >= 10) && (dec.k >= 5 && dec.k <= 12) &&
                (room_out >= 11) && (room_ctx >= 16) &&
                (kscfg.temperature <= 0.0f) &&
                (kscfg.presence_penalty == 0.0f) &&
                (kscfg.frequency_penalty == 0.0f);

            const bool skip_dflash_for_lookup =
                (dec.source == engine::SpecSource::Lookup) &&
                (int(offered.size()) == max_k) &&
                (lk_prob >= 0.92f || prompt_lookup_.confident());
            const bool want_next_dflash =
                runner_->dflash() && !skip_dflash_for_lookup &&
                (int(generated.size()) + int(offered.size()) + 2 < int(max_out));
            auto step_res =
                use_tree_step
                    ? runner_->step_tree(anchor, dflash_drafts, dflash_tree_alts.data(),
                                         want_next_dflash)
                    : runner_->step(anchor, offered, from_dflash, want_next_dflash);
            decode_seconds += step_res.seconds;
            ++decode_steps;

            spec_ctrl_->record_step(use_tree_step ? 16 : (1 + int(offered.size())), step_res.seconds);
            if (dec.source == engine::SpecSource::DFlash && !offered.empty()) {
                spec_ctrl_->record_dflash_outcome(use_tree_step ? 10 : int(offered.size()),
                                                  step_res.accepted);
                ++req_spec.rounds;
                ++req_spec.dflash_rounds;
                req_spec.drafted_tokens += offered.size();
                req_spec.dflash_drafted += offered.size();
                req_spec.accepted_tokens += std::uint64_t(step_res.accepted);
                req_spec.dflash_accepted += std::uint64_t(step_res.accepted);
            } else if (dec.source == engine::SpecSource::Lookup && !offered.empty()) {
                spec_ctrl_->record_lookup_outcome(lk_win, int(offered.size()), step_res.accepted);
                prompt_lookup_.observe(step_res.tokens());
                ++req_spec.rounds;
                ++req_spec.lookup_rounds;
                req_spec.drafted_tokens += offered.size();
                req_spec.lookup_drafted += offered.size();
                req_spec.accepted_tokens += std::uint64_t(step_res.accepted);
                req_spec.lookup_accepted += std::uint64_t(step_res.accepted);
            } else {
                spec_ctrl_->record_plain_round();
                ++req_spec.plain_steps;
            }

            for (int p = 0; p < step_res.accepted && p < dims::kMaxDrafts; ++p) {
                ++req_spec.accepted_per_position[std::size_t(p)];
            }

            for (int j = 0; j < step_res.count; ++j) {
                const TokenId tok = step_res.licensed[j];
                generated.push_back(tok);
                live_seq_.push_back(tok);
                live_key_seq_.push_back(tok);
                if (out_sess.push_token(tok)) {
                    stopped = true;
                    break;
                }
                if (generated.size() >= max_out) {
                    finish_fallback = (max_out == ctx_room) ? FinishReason::ContextCapacity
                                                            : FinishReason::OutputLimit;
                    break;
                }
            }
            anchor = step_res.licensed[step_res.count - 1];

            dflash_drafts.assign(step_res.dflash_drafts,
                                 step_res.dflash_drafts + step_res.dflash_count);
            has_tree_alts = step_res.has_tree_alts;
            if (has_tree_alts) {
                std::memcpy(dflash_tree_alts.data(), step_res.dflash_tree_alts,
                            sizeof(dflash_tree_alts));
            }
            draft_conf.assign(step_res.draft_conf, step_res.draft_conf + step_res.dflash_count);
            draft_conf_exp.assign(step_res.draft_conf_expected,
                                  step_res.draft_conf_expected + step_res.dflash_count);

            if (streaming && req.handle->observation.live_timings && (decode_steps & 7) == 0) {
                GenerationTimingObservation obs{};
                obs.generated_tokens = static_cast<std::uint32_t>(generated.size());
                obs.prompt_elapsed_ns =
                    static_cast<std::uint64_t>(std::llround(pstats.seconds * 1e9));
                obs.generation_elapsed_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - gen_t0)
                        .count());
                sink.timing(obs);
            }
        }

        if (!stopped && runtime_->position() + 1 >= max_ctx && generated.size() < max_out) {
            finish_fallback = FinishReason::ContextCapacity;
        }

        // If speculative decode stopped early before consuming all committed draft tokens,
        // rewind runtime_ to match live_key_seq_ so snapshots stay 1:1 with committed tokens.
        if (live_key_seq_.size() < std::size_t(runtime_->position()) &&
            runtime_->can_rewind_in_place(static_cast<std::int32_t>(live_key_seq_.size()))) {
            runtime_->set_position(static_cast<std::int32_t>(live_key_seq_.size()));
        }

        // Record output into cross-request suffix cache + take end-of-turn snapshot!
        prompt_lookup_.record_output(generated);
        if (runtime_->position() >= 256) {
            sessions_->take(*runtime_);
        }

        auto sess_res       = out_sess.finish(finish_fallback);
        const auto req_done = Clock::now();

        GenerationResult out{};
        out.prompt               = req.prompt.summary;
        out.generated_token_ids  = std::move(generated);
        out.content              = std::move(sess_res.content);
        out.reasoning            = std::move(sess_res.reasoning);
        out.tool_calls           = std::move(sess_res.tool_calls);
        out.tool_call_parse      = sess_res.tool_call_parse;
        out.reasoning_tokens     = sess_res.reasoning_tokens;
        out.finish_reason        = sess_res.finish_reason;
        out.matched_stop_string  = std::move(sess_res.matched_stop_string);
        out.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
        out.speculative          = std::move(req_spec);
        think_stats.model_thinking_tokens =
            think_stats.applied ? think_stats.model_thinking_tokens : out.reasoning_tokens;
        out.thinking = think_stats;

        out.timings.prepare_seconds         = req.prompt.stats.seconds;
        out.timings.first_token_seconds     = ttft;
        out.timings.prefill_seconds         = pstats.seconds;
        out.timings.decode_seconds          = decode_seconds;
        out.timings.prompt_wall_seconds     = std::chrono::duration<double>(gen_t0 - req_t0).count();
        out.timings.generation_wall_seconds = std::chrono::duration<double>(req_done - gen_t0).count();
        out.timings.total_seconds           = std::chrono::duration<double>(req_done - req_t0).count();

        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.requests;
            stats_.computed_prefill_tokens += std::uint64_t(pstats.tokens);
            stats_.reused_prompt_tokens += std::uint64_t(reused);
            stats_.committed_decode_tokens += out.generated_token_ids.size();
            stats_.decode_steps += decode_steps;
            stats_.prefill_seconds += pstats.seconds;
            stats_.decode_seconds += decode_seconds;
            stats_.dflash_rounds += out.speculative.dflash_rounds;
            stats_.dflash_drafted_tokens += out.speculative.dflash_drafted;
            stats_.dflash_accepted_tokens += out.speculative.dflash_accepted;
            stats_.lookup_rounds += out.speculative.lookup_rounds;
            stats_.lookup_drafted_tokens += out.speculative.lookup_drafted;
            stats_.lookup_accepted_tokens += out.speculative.lookup_accepted;
            if (stats_.dflash_rounds > 0) {
                stats_.accepted_tokens_per_round_dflash =
                    double(stats_.dflash_accepted_tokens + stats_.dflash_rounds) /
                    double(stats_.dflash_rounds);
            }
            if (stats_.lookup_rounds > 0) {
                stats_.accepted_tokens_per_round_lookup =
                    double(stats_.lookup_accepted_tokens + stats_.lookup_rounds) /
                    double(stats_.lookup_rounds);
            }
            if (restored_any) ++stats_.snapshot_restores;
        }
        return out;
    }
};

// ------------------------------------------------------------------ Engine public API
Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                             = default;
Engine::Engine(Engine&&) noexcept             = default;
Engine& Engine::operator=(Engine&&) noexcept  = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto pi  = std::make_unique<PreparedPrompt::Impl>();
    pi->data = impl_->frontend_->prepare(input, control, impl_->runtime_->has_vision());
    return PreparedPrompt(std::move(pi));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto pi  = std::make_unique<PreparedPrompt::Impl>();
    pi->data = impl_->frontend_->prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    return PreparedPrompt(std::move(pi));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend_->tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend_->count_tokens(input, control, impl_->runtime_->has_vision());
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->runtime_->weights().config.sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                Clock::time_point pending_deadline) {
    if (!prompt.impl_) {
        throw RequestError(RequestErrorKind::InvalidRequest, "empty PreparedPrompt");
    }
    auto st           = std::make_shared<HandleState>();
    st->sampling      = resolve_sampling(sampling_defaults(), options.execution.sampling,
                                         impl_->options_.seed);
    st->consumer_mode = consumer_mode;
    st->observation   = observation;

    {
        std::lock_guard<std::mutex> lk(impl_->queue_mu_);
        if (impl_->stopping_) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is shutting down");
        }
        if (impl_->queue_.size() >= impl_->options_.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "request queue is full");
        }
        const auto now       = Clock::now();
        Clock::time_point dl = pending_deadline;
        if (dl == Clock::time_point{} && impl_->options_.pending_timeout_ms > 0) {
            dl = now + std::chrono::milliseconds(impl_->options_.pending_timeout_ms);
        }
        impl_->queue_.push_back(QueuedRequest{std::move(prompt.impl_->data), std::move(options), st,
                                              now, dl});
    }
    impl_->queue_cv_.notify_one();

    auto hi   = std::make_unique<GenerationHandle::Impl>();
    hi->state = std::move(st);
    return GenerationHandle(std::move(hi));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const auto mode = (sink != nullptr) ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    auto handle     = submit(std::move(prompt), std::move(options), mode);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options_; }
LoadSummary Engine::load_summary() const { return impl_->load_summary_; }

MemorySummary Engine::memory_summary() const {
    MemorySummary ms{};
    ms.device               = impl_->options_.device;
    ms.max_context          = static_cast<std::uint32_t>(impl_->runtime_->max_context());
    ms.kv_cache             = impl_->options_.kv_cache;
    ms.device_total_bytes   = impl_->runtime_->device_total_bytes();
    ms.device_free_at_start = impl_->runtime_->device_free_at_start();
    ms.target_weight_bytes  = impl_->runtime_->weights().metrics.device_bytes;
    ms.dflash_weight_bytes  = impl_->runtime_->dflash_weights()
                                  ? impl_->runtime_->dflash_weights()->metrics.device_bytes
                                  : 0;
    ms.vision_weight_bytes  = impl_->runtime_->vision_encoder()
                                  ? impl_->runtime_->vision_encoder()->weight_bytes()
                                  : 0;
    ms.state_bytes          = impl_->runtime_->state().mapped_bytes();
    ms.workspace_bytes      = impl_->runtime_->workspace().bytes();
    ms.host_pinned_bytes       = impl_->sessions_->pinned_bytes();
    ms.snapshot_slots          = impl_->sessions_->slots();
    ms.snapshot_occupied       = impl_->sessions_->occupied();
    ms.ram_branch_budget_bytes = impl_->sessions_->branch_budget_bytes();
    ms.ram_branch_bytes        = impl_->sessions_->branch_bytes();
    ms.ram_branch_max          = static_cast<std::uint32_t>(impl_->sessions_->max_branches());
    ms.ram_branch_count        = static_cast<std::uint32_t>(impl_->sessions_->branch_count());
    ms.disk_kv_max_bytes       = impl_->sessions_->disk_max_bytes();
    ms.disk_kv_bytes           = impl_->sessions_->disk_bytes();
    ms.disk_kv_entries         = static_cast<std::uint32_t>(impl_->sessions_->disk_entry_count());
    return ms;
}

RuntimeStats Engine::runtime_stats() const {
    RuntimeStats rs{};
    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu_);
        rs = impl_->stats_;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->queue_mu_);
        rs.waiting_requests = static_cast<std::uint32_t>(impl_->queue_.size());
        rs.active_request   = impl_->active_request_;
    }
    return rs;
}

bool Engine::is_available() const { return impl_->available_.load(std::memory_order_acquire); }
void Engine::reset_memory_peaks() noexcept {}

} // namespace mengine
