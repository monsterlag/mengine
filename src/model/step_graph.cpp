#include "model/step_graph.h"

#include "core/device.h"
#include "kernels/attention/attention.h"
#include "model/forward.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace mengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

bool is_raw_greedy_config(const kernels::SamplingConfig& c) {
    return c.temperature <= 0.0f && c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f;
}

std::unique_ptr<DecodeGraphExecutable> capture_step_graph(cudaStream_t s,
                                                          const std::function<void()>& body) {
    DecodeGraphDefinition def;
    def.capture(s, body);
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(s);
    return exec;
}

} // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool enable_dflash)
    : rt_(rt), use_graphs_(use_graphs), dflash_(enable_dflash && rt.has_dflash()) {
    rt_.device().bind_to_current_thread();

    const std::size_t dev_bytes =
        align_up(sizeof(StepInDev)) + align_up(sizeof(StepOutDev)) +
        align_up(sizeof(StepScratch)) + align_up(sizeof(StepDraftDists)) +
        align_up(sizeof(kernels::SamplingConfig)) +
        align_up(std::size_t(dims::kVocab) * sizeof(std::int32_t)) + align_up(sizeof(std::int32_t));
    dev_ = DeviceBuffer(dev_bytes);
    dev_.fill(0);

    DeviceArena arena(DeviceSpan{dev_.p, dev_.bytes});
    in_dev_             = static_cast<StepInDev*>(arena.alloc_bytes(sizeof(StepInDev)).data);
    out_dev_            = static_cast<StepOutDev*>(arena.alloc_bytes(sizeof(StepOutDev)).data);
    scratch_            = static_cast<StepScratch*>(arena.alloc_bytes(sizeof(StepScratch)).data);
    dists_              = static_cast<StepDraftDists*>(arena.alloc_bytes(sizeof(StepDraftDists)).data);
    cfg_dev_            = static_cast<kernels::SamplingConfig*>(
        arena.alloc_bytes(sizeof(kernels::SamplingConfig)).data);
    token_counts_       = static_cast<std::int32_t*>(
        arena.alloc_bytes(std::size_t(dims::kVocab) * sizeof(std::int32_t)).data);
    first_add_zero_dev_ = static_cast<std::int32_t*>(arena.alloc_bytes(sizeof(std::int32_t)).data);

    const std::size_t host_bytes = align_up(sizeof(StepInDev)) + align_up(sizeof(StepOutDev));
    host_                        = MappedHostBuffer(host_bytes);
    auto* hbase                  = static_cast<unsigned char*>(host_.data());
    auto* dbase                  = static_cast<unsigned char*>(host_.device_ptr());
    in_host_                     = reinterpret_cast<StepInDev*>(hbase);
    out_host_                    = reinterpret_cast<StepOutDev*>(hbase + align_up(sizeof(StepInDev)));
    in_mapped_                   = reinterpret_cast<const StepInDev*>(dbase);
    out_mapped_                  = reinterpret_cast<StepOutDev*>(dbase + align_up(sizeof(StepInDev)));

    kernels::SamplingConfig def{};
    def.temperature = 0.0f;
    set_sampling(def);
}

void StepRunner::set_sampling(const kernels::SamplingConfig& config) {
    rt_.device().bind_to_current_thread();
    kernels::SamplingConfig c = config;
    const bool use_penalties  = (c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f);
    c.token_counts            = use_penalties ? token_counts_ : nullptr;
    raw_greedy_               = is_raw_greedy_config(c);

    CUDA_CHECK(cudaMemcpyAsync(cfg_dev_, &c, sizeof(c), cudaMemcpyHostToDevice, rt_.device().stream));
    if (use_penalties) {
        CUDA_CHECK(cudaMemsetAsync(token_counts_, 0,
                                   std::size_t(dims::kVocab) * sizeof(std::int32_t),
                                   rt_.device().stream));
    }
    rt_.device().synchronize();
}

void StepRunner::reset_graphs() {
    for (auto& g_bank : graphs_) {
        for (auto& d_bank : g_bank) {
            for (auto& g : d_bank) g.reset();
        }
    }
    for (auto& g : tree_graphs_) g.reset();
}

void StepRunner::enqueue_step(std::int32_t T, cudaStream_t stream, bool run_draft, bool tree_mode) {
    // 1. Copy StepInDev from mapped host memory to device memory.
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), stream);

    // 2. Run 52-layer Muse Glimmer 1.5 forward pass on T tokens.
    //    When DFlash-2 is enabled, fork context projection onto the concurrent compute stream
    //    right after layer 48 finishes capturing the 5th tap (overlapping with layers 49-51 +
    //    lm_head + verify, fully CUDA-graph capturable!).
    const bool overlap_df_ctx =
        dflash_ && rt_.dflash_weights() != nullptr && rt_.device().concurrent.stream != nullptr;
    DflashCtxOverlap df_overlap{};
    df_overlap.df         = rt_.dflash_weights();
    df_overlap.concurrent = &rt_.device().concurrent;

    TargetForwardOptions fopts{};
    fopts.T                   = T;
    fopts.pos0_host           = 0;
    fopts.pos0_dev            = &in_dev_->positions[0];
    fopts.logit_rows          = T;
    fopts.capture_dflash_taps = dflash_;
    fopts.tap_row_offset      = 0;
    fopts.use_w4a4_mlp        = rt_.options().use_w4a4_mlp;
    fopts.skip_logit_softcap  = raw_greedy_;
    fopts.ablation            = rt_.ablation().active ? &rt_.ablation() : nullptr;
    fopts.dflash_ctx_overlap  = overlap_df_ctx ? &df_overlap : nullptr;
    if (tree_mode) {
        fopts.rope_positions_dev = in_dev_->positions;
        fopts.tree_mask_dev      = in_dev_->tree_mask;
        fopts.tree_depth_dev     = in_dev_->tree_depth;
    }

    forward_target(rt_.weights(), rt_.state(), rt_.workspace(), in_dev_->tokens, fopts, stream);

    // 3. Token selection or speculative verification.
    auto& ws = rt_.workspace();
    if (T == 1) {
        if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, stream);
        } else {
            kernels::sample(ws.logits, 1, dims::kVocab, cfg_dev_, &in_dev_->length,
                            kernels::kSamplePurposeDecode, out_dev_->target, ws.sampling_ws,
                            ws.sampling_ws_bytes, stream);
            step_finish_single(in_dev_, out_dev_, stream);
        }
    } else {
        const std::int32_t k = T - 1;
        if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      stream);
            if (tree_mode) {
                kernels::KvLayerTable tbl{};
                for (std::int32_t i = 0; i < dims::kLocalLayers; ++i) {
                    tbl.swa[i] = rt_.state().swa_layer(i);
                }
                for (std::int32_t i = 0; i < dims::kGlobalLayers; ++i) {
                    tbl.global[i] = rt_.state().global_layer(i);
                }
                kernels::compact_tree_kv_cache(tbl, &in_dev_->positions[0], &out_dev_->accepted,
                                               scratch_->tree_path, stream);
            }
        } else {
            kernels::argmax(ws.logits, T, dims::kVocab, out_dev_->target, stream);
            kernels::speculative_accept(
                out_dev_->target, ws.logits, in_dev_->drafts, &in_dev_->k, k,
                dims::kVocab, cfg_dev_, &out_dev_->length, &out_dev_->anchor, out_dev_->licensed,
                &out_dev_->licensed_count, &out_dev_->accepted, ws.sampling_ws,
                ws.sampling_ws_bytes, stream, dists_->next, &in_dev_->draft_kind,
                &in_dev_->length, nullptr);
        }
    }

    // 4. DFlash-2 context KV update (only rows < out_dev_->licensed_count are written to ring!)
    //    and optional block-16 draft pass for the next round.
    if (dflash_ && rt_.dflash_weights() != nullptr) {
        if (overlap_df_ctx) {
            // Join concurrent context projection fork back into main stream, then 1-launch commit.
            CUDA_CHECK(cudaStreamWaitEvent(stream, rt_.device().concurrent.events[1], 0));
            forward_dflash_context_commit(*rt_.dflash_weights(), rt_.state(), ws, T, 0,
                                          &in_dev_->positions[0], &out_dev_->licensed_count,
                                          tree_mode ? scratch_->tree_path : nullptr, stream);
        } else {
            forward_dflash_context(*rt_.dflash_weights(), rt_.state(), ws, T, 0,
                                   &in_dev_->positions[0], &out_dev_->licensed_count, stream);
        }
        if (run_draft) {
            forward_dflash_draft(rt_.weights(), *rt_.dflash_weights(), rt_.state(), ws,
                                 &out_dev_->anchor, &in_dev_->positions[0],
                                 &out_dev_->licensed_count, &in_dev_->seq, cfg_dev_,
                                 out_dev_->dflash_drafts, dists_->next, stream,
                                 raw_greedy_ ? out_dev_->dflash_tree_alts : nullptr);
            step_draft_confidence(dists_->next, out_dev_, dims::kDflashDraftSlots, stream);
        }
    }

    // 5. Copy StepOutDev back to mapped host memory.
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), stream);
}

StepResult StepRunner::finish_step(double seconds, bool ran_draft) {
    StepResult r{};
    r.count    = std::clamp(out_host_->licensed_count, 1, kStepMaxTokens);
    r.accepted = std::clamp(out_host_->accepted, 0, r.count - 1);
    std::memcpy(r.licensed, out_host_->licensed, std::size_t(r.count) * sizeof(std::int32_t));
    r.seconds = seconds;
    if (ran_draft && dflash_) {
        const std::int32_t avail = std::max(0, rt_.max_context() - rt_.position() - 1);
        r.dflash_count           = std::min(dims::kDflashDraftSlots, avail);
        std::memcpy(r.dflash_drafts, out_host_->dflash_drafts,
                    std::size_t(r.dflash_count) * sizeof(std::int32_t));
        std::memcpy(r.draft_conf, out_host_->draft_conf,
                    std::size_t(r.dflash_count) * sizeof(float));
        std::memcpy(r.draft_conf_expected, out_host_->draft_conf_expected,
                    std::size_t(r.dflash_count) * sizeof(float));
        if (raw_greedy_ && r.dflash_count >= 10) {
            std::memcpy(r.dflash_tree_alts, out_host_->dflash_tree_alts, sizeof(r.dflash_tree_alts));
            r.has_tree_alts = true;
        }
    }
    return r;
}

StepResult StepRunner::first_token(std::int32_t prompt_length) {
    rt_.device().bind_to_current_thread();
    const auto t0  = std::chrono::steady_clock::now();
    cudaStream_t s = rt_.device().stream;

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position();
    in_host_->length       = prompt_length;
    in_host_->seq          = ++seq_;
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);

    auto& ws = rt_.workspace();
    if (raw_greedy_) {
        step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, s);
    } else {
        kernels::sample(ws.logits, 1, dims::kVocab, cfg_dev_, &in_dev_->length,
                        kernels::kSamplePurposePrefill, out_dev_->target, ws.sampling_ws,
                        ws.sampling_ws_bytes, s);
        step_finish_single(in_dev_, out_dev_, s);
    }

    const bool run_draft =
        dflash_ && rt_.dflash_weights() != nullptr && (rt_.position() + 2 <= rt_.max_context());
    if (run_draft) {
        // After prefill, DFlash-2 context ring already covers [0, rt_.position()).
        // The new anchor will be evaluated at pos = rt_.position(), so frontier = pos0 + 0!
        forward_dflash_draft(rt_.weights(), *rt_.dflash_weights(), rt_.state(), ws,
                             &out_dev_->anchor, &in_dev_->positions[0], first_add_zero_dev_,
                             &in_dev_->seq, cfg_dev_, out_dev_->dflash_drafts, dists_->next, s,
                             raw_greedy_ ? out_dev_->dflash_tree_alts : nullptr);
        step_draft_confidence(dists_->next, out_dev_, dims::kDflashDraftSlots, s);
    }

    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    rt_.device().synchronize();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return finish_step(sec, run_draft);
}

StepResult StepRunner::step(std::int32_t anchor, std::span<const std::int32_t> drafts,
                            bool drafts_from_dflash, bool run_dflash_draft) {
    rt_.device().bind_to_current_thread();
    const std::int32_t k = static_cast<std::int32_t>(drafts.size());
    const std::int32_t T = k + 1;
    if (T < 1 || T > kStepMaxTokens) {
        throw std::invalid_argument("StepRunner::step: invalid T (must be 1..16)");
    }

    const std::int32_t pos0 = rt_.position();
    if (pos0 + T > rt_.max_context()) {
        throw std::out_of_range("StepRunner::step exceeds max_context");
    }
    rt_.state().ensure_capacity(pos0 + T);

    const bool do_draft = dflash_ && run_dflash_draft && (pos0 + T + 1 <= rt_.max_context());

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0]    = anchor;
    in_host_->positions[0] = pos0;
    for (std::int32_t j = 0; j < k; ++j) {
        in_host_->tokens[j + 1]    = drafts[std::size_t(j)];
        in_host_->positions[j + 1] = pos0 + j + 1;
        in_host_->drafts[j]        = drafts[std::size_t(j)];
    }
    in_host_->k          = k;
    in_host_->length     = pos0 + 1; // anchor is already committed logically; drafts follow
    in_host_->seq        = ++seq_;
    in_host_->draft_kind = drafts_from_dflash ? 1 : 0;

    const auto t0  = std::chrono::steady_clock::now();
    cudaStream_t s = rt_.device().stream;

    // Bypass CUDA graphs if runtime ablation is toggled or graphs disabled.
    const bool graph_ok = use_graphs_ && !rt_.ablation().active;
    if (graph_ok) {
        const int gbank = raw_greedy_ ? 1 : 0;
        const int dbank = do_draft ? 1 : 0;
        auto& slot      = graphs_[std::size_t(gbank)][std::size_t(dbank)][std::size_t(T)];
        if (!slot) {
            slot = capture_step_graph(s, [&]() { enqueue_step(T, s, do_draft); });
        }
        slot->launch(s);
    } else {
        enqueue_step(T, s, do_draft);
    }

    rt_.device().synchronize();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    StepResult res = finish_step(sec, do_draft);
    rt_.commit_tokens(res.count);
    return res;
}

StepResult StepRunner::step_tree(std::int32_t anchor, std::span<const std::int32_t> drafts,
                                 const std::int32_t tree_alts[5], bool run_dflash_draft) {
    rt_.device().bind_to_current_thread();
    if (!raw_greedy_ || drafts.size() < 10) {
        return step(anchor, drafts, /*drafts_from_dflash=*/true, run_dflash_draft);
    }
    constexpr std::int32_t T = 16;
    const std::int32_t pos0  = rt_.position();
    if (pos0 + T > rt_.max_context()) {
        return step(anchor, drafts.first(std::min<std::size_t>(drafts.size(), 10)), true,
                    run_dflash_draft);
    }
    rt_.state().ensure_capacity(pos0 + T);
    const bool do_draft = dflash_ && run_dflash_draft && (pos0 + T + 1 <= rt_.max_context());

    // Fixed 16-node DFlash-2 verify tree:
    //   0 -> 1..10 (main chain depth 1..10)
    //   0 -> 11 (alt0_2nd) -> 12 (alt0_2nd_next)
    //   0 -> 13 (alt0_3rd)
    //   1 -> 14 (alt1_2nd)
    //   2 -> 15 (alt2_2nd)
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0]      = anchor;
    in_host_->tree_parent[0] = -1;
    in_host_->tree_depth[0]  = 0;
    in_host_->tree_mask[0]   = 1u;
    in_host_->positions[0]   = pos0;

    std::uint16_t chain_mask = 1u;
    for (int i = 1; i <= 10; ++i) {
        chain_mask |= std::uint16_t(1u << i);
        in_host_->tokens[i]      = drafts[std::size_t(i - 1)];
        in_host_->tree_parent[i] = static_cast<std::int8_t>(i - 1);
        in_host_->tree_depth[i]  = static_cast<std::int8_t>(i);
        in_host_->tree_mask[i]   = chain_mask;
        in_host_->positions[i]   = pos0 + i;
    }
    auto set_node = [&](int idx, std::int32_t tok, int parent, int depth) {
        in_host_->tokens[idx]      = tok;
        in_host_->tree_parent[idx] = static_cast<std::int8_t>(parent);
        in_host_->tree_depth[idx]  = static_cast<std::int8_t>(depth);
        in_host_->tree_mask[idx]   = static_cast<std::uint16_t>(in_host_->tree_mask[parent] | (1u << idx));
        in_host_->positions[idx]   = pos0 + depth;
    };
    set_node(11, tree_alts[0], 0, 1);  // alt0_2nd
    set_node(12, tree_alts[1], 11, 2); // alt0_2nd_next
    set_node(13, tree_alts[2], 0, 1);  // alt0_3rd
    set_node(14, tree_alts[3], 1, 2);  // alt1_2nd
    set_node(15, tree_alts[4], 2, 3);  // alt2_2nd

    in_host_->k          = 15;
    in_host_->length     = pos0 + 1;
    in_host_->seq        = ++seq_;
    in_host_->draft_kind = 2; // tree mode

    const auto t0  = std::chrono::steady_clock::now();
    cudaStream_t s = rt_.device().stream;

    const bool graph_ok = use_graphs_ && !rt_.ablation().active;
    if (graph_ok) {
        auto& slot = tree_graphs_[std::size_t(do_draft ? 1 : 0)];
        if (!slot) {
            slot = capture_step_graph(s, [&]() { enqueue_step(T, s, do_draft, /*tree_mode=*/true); });
        }
        slot->launch(s);
    } else {
        enqueue_step(T, s, do_draft, /*tree_mode=*/true);
    }

    rt_.device().synchronize();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult res   = finish_step(sec, do_draft);
    rt_.commit_tokens(res.count);
    return res;
}

void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    rt_.device().bind_to_current_thread();
    const std::int32_t saved_pos = rt_.position();
    cudaStream_t s               = rt_.device().stream;

    // Warm up T=1 and hot 1-batch / 2-batch DFlash/lookup widths (T=1, 4, 8, 16) in both banks,
    // plus Lookup-Skip bank (dbank=0, T=16) so skipping DFlash-2 draft incurs zero capture hitch.
    const std::array<std::int32_t, 4> hot_widths = {1, 4, 8, 16};
    const bool saved_greedy                      = raw_greedy_;
    const bool do_draft                          = dflash_;
    for (int gbank = 0; gbank < 2; ++gbank) {
        raw_greedy_ = (gbank == 1);
        for (std::int32_t T : hot_widths) {
            if (!dflash_ && T > 1) continue;
            auto& slot = graphs_[std::size_t(gbank)][std::size_t(do_draft ? 1 : 0)][std::size_t(T)];
            if (!slot) {
                slot = capture_step_graph(s, [&]() { enqueue_step(T, s, do_draft); });
            }
        }
        if (dflash_) {
            auto& lk_slot = graphs_[std::size_t(gbank)][0][std::size_t(16)];
            if (!lk_slot) {
                lk_slot = capture_step_graph(s, [&]() { enqueue_step(16, s, false); });
            }
        }
    }
    raw_greedy_ = saved_greedy;
    rt_.set_position(saved_pos);
    rt_.reset();
    rt_.device().synchronize();
}

} // namespace mengine::model
