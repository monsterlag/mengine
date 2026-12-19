#include "model/dflash_weights.h"

#include "core/safetensors.h"
#include "kernels/norm/norm.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace mengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

std::size_t nvfp4_code_bytes(std::int32_t N, std::int32_t K) {
    return std::size_t(N) * std::size_t(K / 2);
}
std::size_t nvfp4_scale_bytes(std::int32_t N, std::int32_t K) {
    return std::size_t(N) * std::size_t(K / 16);
}
std::size_t nvfp4_total_bytes(std::int32_t N, std::int32_t K) {
    return align_up(nvfp4_code_bytes(N, K)) + align_up(nvfp4_scale_bytes(N, K));
}

float read_scale2_f32(const SafetensorsModel& st, const std::string& name) {
    const SafetensorsRef ref = st.at(name);
    if (ref->dtype != "F32" || ref->bytes != sizeof(float)) {
        throw std::runtime_error("dflash: expected scalar F32 weight_scale_2 for " + name);
    }
    float v = 0.0f;
    ref.file->read(*ref.tensor, &v);
    if (!std::isfinite(v) || v <= 0.0f) {
        throw std::runtime_error("dflash: invalid weight_scale_2 value for " + name);
    }
    return v;
}

void check_scale2_match(const char* label, float a, float b) {
    if (std::fabs(a - b) > 1e-12f * std::max(1.0f, std::fabs(a))) {
        throw std::runtime_error(std::string("dflash: mismatched weight_scale_2 across ") + label);
    }
}

SafetensorsRef require_tensor(const SafetensorsModel& st, const std::string& name,
                              const char* dtype, std::initializer_list<std::int64_t> shape) {
    const SafetensorsRef ref = st.at(name);
    if (ref->dtype != dtype) {
        throw std::runtime_error("dflash: unexpected dtype for " + name);
    }
    if (ref->shape.size() != shape.size() ||
        !std::equal(ref->shape.begin(), ref->shape.end(), shape.begin())) {
        throw std::runtime_error("dflash: unexpected shape for " + name);
    }
    return ref;
}

} // namespace

DflashWeights DflashWeights::load(const std::filesystem::path& dflash_dir,
                                  const DeviceContext& device, int read_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    device.bind_to_current_thread();

    DflashWeights w;
    w.config = DflashConfig::load(dflash_dir);
    SafetensorsModel st(dflash_dir);

    constexpr std::size_t kBf = sizeof(__nv_bfloat16);
    std::size_t total_bytes   = 0;
    total_bytes += nvfp4_total_bytes(dims::kDflashHidden, dims::kDflashFcIn);
    total_bytes += align_up(std::size_t(dims::kDflashHidden) * sizeof(float)); // hidden_norm_f32
    total_bytes += align_up(std::size_t(dims::kDflashHidden) * kBf);           // norm_bf16
    total_bytes += align_up(std::size_t(dims::kDflashSelectorRank) * dims::kDflashHidden * kBf);
    total_bytes += 2 * align_up(std::size_t(dims::kVocab) * dims::kDflashSelectorRank * kBf);

    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        total_bytes += nvfp4_total_bytes(dims::kDflashQkvDim, dims::kDflashHidden);
        total_bytes += nvfp4_total_bytes(dims::kDflashHidden, dims::kDflashQDim);
        total_bytes += nvfp4_total_bytes(2 * dims::kDflashInter, dims::kDflashHidden);
        total_bytes += nvfp4_total_bytes(dims::kDflashHidden, dims::kDflashInter);
        total_bytes += 2 * align_up(std::size_t(dims::kDflashHidden) * kBf);
        total_bytes += 2 * align_up(std::size_t(dims::kDflashHeadDim) * kBf);
        total_bytes += 2 * align_up(std::size_t(4) * dims::kDflashHidden * kBf);
        total_bytes += 2 * align_up(std::size_t(dims::kDflashConvProjOut) * dims::kDflashHidden * kBf);
    }

    w.storage = DeviceBuffer(total_bytes);
    DeviceArena arena(DeviceSpan{w.storage.p, w.storage.bytes});

    auto alloc_nvfp4 = [&](std::int32_t N, std::int32_t K, float scale2) -> kernels::Nvfp4Matrix {
        kernels::Nvfp4Matrix m{};
        m.codes  = static_cast<std::uint8_t*>(arena.alloc_bytes(nvfp4_code_bytes(N, K)).data);
        m.scales = static_cast<std::uint8_t*>(arena.alloc_bytes(nvfp4_scale_bytes(N, K)).data);
        m.scale2 = scale2;
        m.N      = N;
        m.K      = K;
        return m;
    };

    std::vector<UploadRequest> reqs;
    reqs.reserve(256);
    std::uint64_t meta_bytes = 0;

    auto queue_bf16 = [&](const std::string& name,
                          std::initializer_list<std::int64_t> shape) -> const __nv_bfloat16* {
        auto ref  = require_tensor(st, name, "BF16", shape);
        auto* dst = static_cast<__nv_bfloat16*>(arena.alloc_bytes(ref->bytes).data);
        reqs.push_back(upload_request(ref, dst));
        return dst;
    };

    auto queue_nvfp4 = [&](const std::string& prefix, std::int32_t N,
                           std::int32_t K) -> kernels::Nvfp4Matrix {
        auto wref      = require_tensor(st, prefix + ".weight", "U8", {N, K / 2});
        auto sref      = require_tensor(st, prefix + ".weight_scale", "F8_E4M3", {N, K / 16});
        const float s2 = read_scale2_f32(st, prefix + ".weight_scale_2");
        meta_bytes += sizeof(float);
        kernels::Nvfp4Matrix mat = alloc_nvfp4(N, K, s2);
        reqs.push_back(upload_request(wref, const_cast<std::uint8_t*>(mat.codes)));
        reqs.push_back(upload_request(sref, const_cast<std::uint8_t*>(mat.scales)));
        return mat;
    };

    w.fc = queue_nvfp4("fc", dims::kDflashHidden, dims::kDflashFcIn);

    DeviceBuffer tmp_hidden_norm_bf16(std::size_t(dims::kDflashHidden) * kBf);
    auto hnorm_ref = require_tensor(st, "hidden_norm.weight", "BF16", {dims::kDflashHidden});
    reqs.push_back(upload_request(hnorm_ref, tmp_hidden_norm_bf16.p));
    float* hnorm_f32_dst =
        static_cast<float*>(arena.alloc_bytes(std::size_t(dims::kDflashHidden) * sizeof(float)).data);
    w.hidden_norm_f32 = hnorm_f32_dst;

    w.norm_bf16 = queue_bf16("norm.weight", {dims::kDflashHidden});
    w.hidden_projection =
        queue_bf16("candidate_selector.hidden_projection.weight",
                   {dims::kDflashSelectorRank, dims::kDflashHidden});
    w.predecessor_codebook =
        queue_bf16("candidate_selector.predecessor_codebook",
                   {dims::kVocab, dims::kDflashSelectorRank});
    w.successor_codebook =
        queue_bf16("candidate_selector.successor_codebook",
                   {dims::kVocab, dims::kDflashSelectorRank});

    // Temporary staging for all 5 layers' gate/up interleaving (~740 MB, freed after load).
    const std::size_t g_cb = nvfp4_code_bytes(dims::kDflashInter, dims::kDflashHidden);
    const std::size_t g_sb = nvfp4_scale_bytes(dims::kDflashInter, dims::kDflashHidden);
    const std::size_t gu_slot_bytes = 2 * align_up(g_cb) + 2 * align_up(g_sb);
    DeviceBuffer tmp_gu(std::size_t(dims::kDflashLayers) * gu_slot_bytes);
    auto* tmp_gu_base = static_cast<std::uint8_t*>(tmp_gu.p);

    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        const std::string lp = "layers." + std::to_string(l);
        DflashLayerWeights& lw = w.layers[std::size_t(l)];

        // Packed QKV [6144, 6656] + zero-copy KV slice [2048, 6656]
        const std::string qp = lp + ".self_attn.q_proj";
        const std::string kp = lp + ".self_attn.k_proj";
        const std::string vp = lp + ".self_attn.v_proj";
        const float sq       = read_scale2_f32(st, qp + ".weight_scale_2");
        const float sk       = read_scale2_f32(st, kp + ".weight_scale_2");
        const float sv       = read_scale2_f32(st, vp + ".weight_scale_2");
        check_scale2_match("qkv(q,k)", sq, sk);
        check_scale2_match("qkv(q,v)", sq, sv);
        meta_bytes += 3 * sizeof(float);

        lw.qkv = alloc_nvfp4(dims::kDflashQkvDim, dims::kDflashHidden, sq);
        auto* c_dst = const_cast<std::uint8_t*>(lw.qkv.codes);
        auto* s_dst = const_cast<std::uint8_t*>(lw.qkv.scales);
        constexpr std::size_t kCRow = dims::kDflashHidden / 2;
        constexpr std::size_t kSRow = dims::kDflashHidden / 16;

        reqs.push_back(upload_request(
            require_tensor(st, qp + ".weight", "U8", {dims::kDflashQDim, dims::kDflashHidden / 2}),
            c_dst));
        reqs.push_back(upload_request(
            require_tensor(st, kp + ".weight", "U8", {dims::kDflashKvDim, dims::kDflashHidden / 2}),
            c_dst + std::size_t(dims::kDflashQDim) * kCRow));
        reqs.push_back(upload_request(
            require_tensor(st, vp + ".weight", "U8", {dims::kDflashKvDim, dims::kDflashHidden / 2}),
            c_dst + std::size_t(dims::kDflashQDim + dims::kDflashKvDim) * kCRow));

        reqs.push_back(upload_request(
            require_tensor(st, qp + ".weight_scale", "F8_E4M3",
                           {dims::kDflashQDim, dims::kDflashHidden / 16}),
            s_dst));
        reqs.push_back(upload_request(
            require_tensor(st, kp + ".weight_scale", "F8_E4M3",
                           {dims::kDflashKvDim, dims::kDflashHidden / 16}),
            s_dst + std::size_t(dims::kDflashQDim) * kSRow));
        reqs.push_back(upload_request(
            require_tensor(st, vp + ".weight_scale", "F8_E4M3",
                           {dims::kDflashKvDim, dims::kDflashHidden / 16}),
            s_dst + std::size_t(dims::kDflashQDim + dims::kDflashKvDim) * kSRow));

        lw.kv.codes  = lw.qkv.codes + std::size_t(dims::kDflashQDim) * kCRow;
        lw.kv.scales = lw.qkv.scales + std::size_t(dims::kDflashQDim) * kSRow;
        lw.kv.scale2 = sq;
        lw.kv.N      = 2 * dims::kDflashKvDim;
        lw.kv.K      = dims::kDflashHidden;

        lw.o_proj    = queue_nvfp4(lp + ".self_attn.o_proj", dims::kDflashHidden, dims::kDflashQDim);
        lw.down_proj = queue_nvfp4(lp + ".mlp.down_proj", dims::kDflashHidden, dims::kDflashInter);

        // Interleaved MLP gate_up [39936, 6656]
        const float smg = read_scale2_f32(st, lp + ".mlp.gate_proj.weight_scale_2");
        const float smu = read_scale2_f32(st, lp + ".mlp.up_proj.weight_scale_2");
        check_scale2_match("mlp(gate,up)", smg, smu);
        meta_bytes += 2 * sizeof(float);
        lw.gate_up = alloc_nvfp4(2 * dims::kDflashInter, dims::kDflashHidden, smg);

        auto* sb = tmp_gu_base + std::size_t(l) * gu_slot_bytes;
        auto* gc = sb;
        auto* uc = gc + align_up(g_cb);
        auto* gs = uc + align_up(g_cb);
        auto* us = gs + align_up(g_sb);
        reqs.push_back(upload_request(
            require_tensor(st, lp + ".mlp.gate_proj.weight", "U8",
                           {dims::kDflashInter, dims::kDflashHidden / 2}),
            gc));
        reqs.push_back(upload_request(
            require_tensor(st, lp + ".mlp.up_proj.weight", "U8",
                           {dims::kDflashInter, dims::kDflashHidden / 2}),
            uc));
        reqs.push_back(upload_request(
            require_tensor(st, lp + ".mlp.gate_proj.weight_scale", "F8_E4M3",
                           {dims::kDflashInter, dims::kDflashHidden / 16}),
            gs));
        reqs.push_back(upload_request(
            require_tensor(st, lp + ".mlp.up_proj.weight_scale", "F8_E4M3",
                           {dims::kDflashInter, dims::kDflashHidden / 16}),
            us));

        lw.input_layernorm_bf16 = queue_bf16(lp + ".input_layernorm.weight", {dims::kDflashHidden});
        lw.post_attention_layernorm_bf16 =
            queue_bf16(lp + ".post_attention_layernorm.weight", {dims::kDflashHidden});
        lw.q_norm_bf16 = queue_bf16(lp + ".self_attn.q_norm.weight", {dims::kDflashHeadDim});
        lw.k_norm_bf16 = queue_bf16(lp + ".self_attn.k_norm.weight", {dims::kDflashHeadDim});

        lw.attention_conv.base_kernel =
            queue_bf16(lp + ".attention_conv.base_kernel", {2, 2, dims::kDflashHidden});
        lw.attention_conv.kernel_projection =
            queue_bf16(lp + ".attention_conv.kernel_projection.weight",
                       {dims::kDflashConvProjOut, dims::kDflashHidden});
        lw.mlp_conv.base_kernel =
            queue_bf16(lp + ".mlp_conv.base_kernel", {2, 2, dims::kDflashHidden});
        lw.mlp_conv.kernel_projection =
            queue_bf16(lp + ".mlp_conv.kernel_projection.weight",
                       {dims::kDflashConvProjOut, dims::kDflashHidden});
    }

    UploadOptions uopts{};
    uopts.reader_threads = std::max(1, read_threads);
    DeviceUploader uploader(uopts);
    const std::uint64_t uploaded = uploader.upload(reqs, device.stream).bytes;

    // Convert hidden_norm to plain FP32 (offset = 0.0f) and interleave all 5 layers' gate_up.
    kernels::prepare_norm_weight_f32(static_cast<const __nv_bfloat16*>(tmp_hidden_norm_bf16.p),
                                     dims::kDflashHidden, 0.0f, hnorm_f32_dst, device.stream);
    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        auto* sb = tmp_gu_base + std::size_t(l) * gu_slot_bytes;
        auto* gc = sb;
        auto* uc = gc + align_up(g_cb);
        auto* gs = uc + align_up(g_cb);
        auto* us = gs + align_up(g_sb);
        kernels::nvfp4_interleave_gate_up(
            gc, gs, uc, us, dims::kDflashInter, dims::kDflashHidden,
            const_cast<std::uint8_t*>(w.layers[std::size_t(l)].gate_up.codes),
            const_cast<std::uint8_t*>(w.layers[std::size_t(l)].gate_up.scales), device.stream);
    }
    device.synchronize();

    const auto t1          = std::chrono::steady_clock::now();
    w.metrics.seconds      = std::chrono::duration<double>(t1 - t0).count();
    w.metrics.bytes_read   = uploaded + meta_bytes;
    w.metrics.h2d_bytes    = uploaded;
    w.metrics.device_bytes = w.storage.bytes;

    spdlog::info("Loaded Muse Glimmer 1.5 DFlash-2 drafter ({} layers, {:.2f} GiB VRAM) in {:.2f}s",
                 dims::kDflashLayers, double(w.metrics.device_bytes) / double(1ULL << 30),
                 w.metrics.seconds);
    return w;
}

} // namespace mengine::model
