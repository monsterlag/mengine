#include "model/weights.h"

#include "core/safetensors.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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
        throw std::runtime_error("expected scalar F32 weight_scale_2 for " + name);
    }
    float v = 0.0f;
    ref.file->read(*ref.tensor, &v);
    if (!std::isfinite(v) || v <= 0.0f) {
        throw std::runtime_error("invalid weight_scale_2 value for " + name);
    }
    return v;
}

void check_scale2_match(const char* label, float a, float b) {
    if (std::fabs(a - b) > 1e-12f * std::max(1.0f, std::fabs(a))) {
        throw std::runtime_error(std::string("mismatched weight_scale_2 across packed ") + label +
                                 ": " + std::to_string(a) + " vs " + std::to_string(b));
    }
}

SafetensorsRef require_tensor(const SafetensorsModel& st, const std::string& name,
                              const char* dtype, std::int64_t d0, std::int64_t d1 = -1) {
    const SafetensorsRef ref = st.at(name);
    if (ref->dtype != dtype) {
        throw std::runtime_error("unexpected dtype for " + name + ": got " + ref->dtype +
                                 ", expected " + dtype);
    }
    if (d1 < 0) {
        if (ref->shape.size() != 1 || ref->shape[0] != d0) {
            throw std::runtime_error("unexpected 1D shape for " + name);
        }
    } else {
        if (ref->shape.size() != 2 || ref->shape[0] != d0 || ref->shape[1] != d1) {
            throw std::runtime_error("unexpected 2D shape for " + name);
        }
    }
    return ref;
}

struct NormConvertOp {
    __nv_bfloat16* src_bf16 = nullptr;
    float* dst_f32          = nullptr;
    float offset            = 0.0f;
};

} // namespace

ModelWeights ModelWeights::load(const std::filesystem::path& model_dir, const DeviceContext& device,
                                int read_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    device.bind_to_current_thread();

    ModelWeights w;
    w.config = ModelConfig::load(model_dir);

    SafetensorsModel st(model_dir);

    // 1. Compute exact permanent arena size and allocate single contiguous DeviceBuffer.
    std::size_t total_bytes = 0;
    total_bytes += nvfp4_total_bytes(dims::kVocab, dims::kHidden);
    total_bytes += nvfp4_total_bytes(dims::kVocab, dims::kHidden);
    total_bytes += align_up(std::size_t(dims::kHidden) * sizeof(float));
    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        total_bytes += nvfp4_total_bytes(dims::kQkvgDim, dims::kHidden);
        total_bytes += nvfp4_total_bytes(dims::kHidden, dims::kQDim);
        total_bytes += nvfp4_total_bytes(2 * dims::kInter, dims::kHidden);
        total_bytes += nvfp4_total_bytes(dims::kHidden, dims::kInter);
        total_bytes += 4 * align_up(std::size_t(dims::kHidden) * sizeof(float));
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

    // Staging for all 209 BF16 norm vectors (1 final + 52 * 4 = 2.7 MB).
    constexpr int kTotalNorms = 1 + dims::kLayers * 4;
    DeviceBuffer tmp_norms(std::size_t(kTotalNorms) * dims::kHidden * sizeof(__nv_bfloat16));
    auto* tmp_norm_ptr = static_cast<__nv_bfloat16*>(tmp_norms.p);
    int norm_slot      = 0;

    std::vector<UploadRequest> direct_reqs;
    direct_reqs.reserve(1024);
    std::vector<NormConvertOp> norm_ops;
    norm_ops.reserve(kTotalNorms);
    std::uint64_t meta_bytes_read = 0;

    auto queue_nvfp4 = [&](const std::string& prefix, std::int32_t N,
                           std::int32_t K) -> kernels::Nvfp4Matrix {
        auto w_ref = require_tensor(st, prefix + ".weight", "U8", N, K / 2);
        auto s_ref = require_tensor(st, prefix + ".weight_scale", "F8_E4M3", N, K / 16);
        const float s2 = read_scale2_f32(st, prefix + ".weight_scale_2");
        meta_bytes_read += sizeof(float);
        kernels::Nvfp4Matrix mat = alloc_nvfp4(N, K, s2);
        direct_reqs.push_back(upload_request(w_ref, const_cast<std::uint8_t*>(mat.codes)));
        direct_reqs.push_back(upload_request(s_ref, const_cast<std::uint8_t*>(mat.scales)));
        return mat;
    };

    auto queue_norm = [&](const std::string& name, float offset) -> const float* {
        auto ref = require_tensor(st, name, "BF16", dims::kHidden);
        auto* dst = static_cast<float*>(arena.alloc_bytes(std::size_t(dims::kHidden) * sizeof(float)).data);
        __nv_bfloat16* stage = tmp_norm_ptr + std::size_t(norm_slot++) * dims::kHidden;
        direct_reqs.push_back(upload_request(ref, stage));
        norm_ops.push_back({stage, dst, offset});
        return dst;
    };

    // 2. Plan direct uploads for embeddings, lm_head, final norm, and all 52 layers (except gate_up).
    w.embed_tokens   = queue_nvfp4("model.language_model.embed_tokens", dims::kVocab, dims::kHidden);
    w.lm_head        = queue_nvfp4("lm_head", dims::kVocab, dims::kHidden);
    w.final_norm_f32 = queue_norm("model.language_model.norm.weight", 0.0f);

    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l);
        LayerWeights& lw     = w.layers[std::size_t(l)];

        // Packed QKVG [8704, 6656]
        const std::string qp = lp + ".self_attn.q_proj";
        const std::string kp = lp + ".self_attn.k_proj";
        const std::string vp = lp + ".self_attn.v_proj";
        const std::string gp = lp + ".self_attn.gate_proj";

        const float sq = read_scale2_f32(st, qp + ".weight_scale_2");
        const float sk = read_scale2_f32(st, kp + ".weight_scale_2");
        const float sv = read_scale2_f32(st, vp + ".weight_scale_2");
        const float sg = read_scale2_f32(st, gp + ".weight_scale_2");
        check_scale2_match("qkvg(q,k)", sq, sk);
        check_scale2_match("qkvg(q,v)", sq, sv);
        check_scale2_match("qkvg(q,g)", sq, sg);
        meta_bytes_read += 4 * sizeof(float);

        auto qw  = require_tensor(st, qp + ".weight", "U8", dims::kQDim, dims::kHidden / 2);
        auto kw  = require_tensor(st, kp + ".weight", "U8", dims::kKvDim, dims::kHidden / 2);
        auto vw  = require_tensor(st, vp + ".weight", "U8", dims::kKvDim, dims::kHidden / 2);
        auto gw  = require_tensor(st, gp + ".weight", "U8", dims::kGateDim, dims::kHidden / 2);
        auto qs  = require_tensor(st, qp + ".weight_scale", "F8_E4M3", dims::kQDim, dims::kHidden / 16);
        auto ks  = require_tensor(st, kp + ".weight_scale", "F8_E4M3", dims::kKvDim, dims::kHidden / 16);
        auto vs  = require_tensor(st, vp + ".weight_scale", "F8_E4M3", dims::kKvDim, dims::kHidden / 16);
        auto gs  = require_tensor(st, gp + ".weight_scale", "F8_E4M3", dims::kGateDim, dims::kHidden / 16);

        lw.qkvg = alloc_nvfp4(dims::kQkvgDim, dims::kHidden, sq);
        auto* c_dst = const_cast<std::uint8_t*>(lw.qkvg.codes);
        auto* s_dst = const_cast<std::uint8_t*>(lw.qkvg.scales);
        constexpr std::size_t kCodeRow  = dims::kHidden / 2;
        constexpr std::size_t kScaleRow = dims::kHidden / 16;

        direct_reqs.push_back(upload_request(qw, c_dst));
        direct_reqs.push_back(upload_request(kw, c_dst + std::size_t(dims::kQDim) * kCodeRow));
        direct_reqs.push_back(
            upload_request(vw, c_dst + std::size_t(dims::kQDim + dims::kKvDim) * kCodeRow));
        direct_reqs.push_back(
            upload_request(gw, c_dst + std::size_t(dims::kQDim + 2 * dims::kKvDim) * kCodeRow));

        direct_reqs.push_back(upload_request(qs, s_dst));
        direct_reqs.push_back(upload_request(ks, s_dst + std::size_t(dims::kQDim) * kScaleRow));
        direct_reqs.push_back(
            upload_request(vs, s_dst + std::size_t(dims::kQDim + dims::kKvDim) * kScaleRow));
        direct_reqs.push_back(
            upload_request(gs, s_dst + std::size_t(dims::kQDim + 2 * dims::kKvDim) * kScaleRow));

        lw.o_proj    = queue_nvfp4(lp + ".self_attn.o_proj", dims::kHidden, dims::kQDim);
        lw.down_proj = queue_nvfp4(lp + ".mlp.down_proj", dims::kHidden, dims::kInter);

        // Allocate gate_up destination now; we will upload + interleave in groups below.
        const float smg = read_scale2_f32(st, lp + ".mlp.gate_proj.weight_scale_2");
        const float smu = read_scale2_f32(st, lp + ".mlp.up_proj.weight_scale_2");
        check_scale2_match("mlp(gate,up)", smg, smu);
        meta_bytes_read += 2 * sizeof(float);
        lw.gate_up = alloc_nvfp4(2 * dims::kInter, dims::kHidden, smg);

        lw.input_layernorm_f32 = queue_norm(lp + ".input_layernorm.weight", 1.0f);
        lw.post_attention_layernorm_f32 =
            queue_norm(lp + ".post_attention_layernorm.weight", 1.0f);
        lw.pre_feedforward_layernorm_f32 =
            queue_norm(lp + ".pre_feedforward_layernorm.weight", 1.0f);
        lw.post_feedforward_layernorm_f32 =
            queue_norm(lp + ".post_feedforward_layernorm.weight", 1.0f);
    }

    UploadOptions uopts{};
    uopts.reader_threads = std::max(1, read_threads);
    DeviceUploader uploader(uopts);

    // 3. Execute batched parallel direct upload + convert all norms to FP32.
    std::uint64_t uploaded_bytes = uploader.upload(direct_reqs, device.stream).bytes;
    for (const auto& op : norm_ops) {
        kernels::prepare_norm_weight_f32(op.src_bf16, dims::kHidden, op.offset, op.dst_f32,
                                         device.stream);
    }

    // 4. Upload and interleave MLP gate_proj + up_proj in batches of 4 layers (~600 MB temp buffer).
    constexpr int kInterleaveBatch = 4;
    const std::size_t gate_code_b  = nvfp4_code_bytes(dims::kInter, dims::kHidden);
    const std::size_t gate_scale_b = nvfp4_scale_bytes(dims::kInter, dims::kHidden);
    const std::size_t slot_bytes =
        2 * align_up(gate_code_b) + 2 * align_up(gate_scale_b);
    DeviceBuffer tmp_gu(std::size_t(kInterleaveBatch) * slot_bytes);
    auto* tmp_gu_base = static_cast<std::uint8_t*>(tmp_gu.p);

    for (std::int32_t l0 = 0; l0 < dims::kLayers; l0 += kInterleaveBatch) {
        const std::int32_t l1 = std::min(dims::kLayers, l0 + kInterleaveBatch);
        std::vector<UploadRequest> gu_reqs;
        gu_reqs.reserve(std::size_t(l1 - l0) * 4);
        for (std::int32_t l = l0; l < l1; ++l) {
            const std::string lp = "model.language_model.layers." + std::to_string(l);
            auto* sb             = tmp_gu_base + std::size_t(l - l0) * slot_bytes;
            auto* gc             = sb;
            auto* uc             = gc + align_up(gate_code_b);
            auto* gs             = uc + align_up(gate_code_b);
            auto* us             = gs + align_up(gate_scale_b);
            gu_reqs.push_back(upload_request(
                require_tensor(st, lp + ".mlp.gate_proj.weight", "U8", dims::kInter, dims::kHidden / 2),
                gc));
            gu_reqs.push_back(upload_request(
                require_tensor(st, lp + ".mlp.up_proj.weight", "U8", dims::kInter, dims::kHidden / 2),
                uc));
            gu_reqs.push_back(upload_request(
                require_tensor(st, lp + ".mlp.gate_proj.weight_scale", "F8_E4M3", dims::kInter,
                               dims::kHidden / 16),
                gs));
            gu_reqs.push_back(upload_request(
                require_tensor(st, lp + ".mlp.up_proj.weight_scale", "F8_E4M3", dims::kInter,
                               dims::kHidden / 16),
                us));
        }
        uploaded_bytes += uploader.upload(gu_reqs, device.stream).bytes;
        for (std::int32_t l = l0; l < l1; ++l) {
            auto* sb         = tmp_gu_base + std::size_t(l - l0) * slot_bytes;
            auto* gc         = sb;
            auto* uc         = gc + align_up(gate_code_b);
            auto* gs         = uc + align_up(gate_code_b);
            auto* us         = gs + align_up(gate_scale_b);
            LayerWeights& lw = w.layers[std::size_t(l)];
            kernels::nvfp4_interleave_gate_up(
                gc, gs, uc, us, dims::kInter, dims::kHidden,
                const_cast<std::uint8_t*>(lw.gate_up.codes),
                const_cast<std::uint8_t*>(lw.gate_up.scales), device.stream);
        }
        device.synchronize();
    }

    const auto t1          = std::chrono::steady_clock::now();
    w.metrics.seconds      = std::chrono::duration<double>(t1 - t0).count();
    w.metrics.bytes_read   = uploaded_bytes + meta_bytes_read;
    w.metrics.h2d_bytes    = uploaded_bytes;
    w.metrics.device_bytes = w.storage.bytes;

    spdlog::info(
        "Loaded Muse Glimmer 1.5 NVFP4 text backbone ({} layers, {:.2f} GiB VRAM) in {:.2f}s "
        "({:.1f} GiB/s)",
        dims::kLayers, double(w.metrics.device_bytes) / double(1ULL << 30), w.metrics.seconds,
        (double(w.metrics.bytes_read) / double(1ULL << 30)) / std::max(1e-6, w.metrics.seconds));
    return w;
}

} // namespace mengine::model
