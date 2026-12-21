#include "model/vision_encoder.h"

#include "core/device.h"
#include "core/safetensors.h"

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
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

SafetensorsRef require_tensor(const SafetensorsModel& st, const std::string& name,
                              const char* dtype, std::int64_t d0, std::int64_t d1 = -1) {
    const SafetensorsRef ref = st.at(name);
    if (ref->dtype != dtype) {
        throw std::runtime_error("vision: unexpected dtype for " + name + ": got " + ref->dtype +
                                 ", expected " + dtype);
    }
    if (d1 < 0) {
        if (ref->shape.size() != 1 || ref->shape[0] != d0) {
            throw std::runtime_error("vision: unexpected 1D shape for " + name);
        }
    } else {
        if (ref->shape.size() != 2 || ref->shape[0] != d0 || ref->shape[1] != d1) {
            throw std::runtime_error("vision: unexpected 2D shape for " + name);
        }
    }
    return ref;
}

float read_scale2_f32(const SafetensorsModel& st, const std::string& name) {
    const SafetensorsRef ref = st.at(name);
    if (ref->dtype != "F32" || ref->bytes != sizeof(float)) {
        throw std::runtime_error("vision: expected scalar F32 weight_scale_2 for " + name);
    }
    float v = 0.0f;
    ref.file->read(*ref.tensor, &v);
    if (!std::isfinite(v) || v <= 0.0f) {
        throw std::runtime_error("vision: invalid weight_scale_2 for " + name);
    }
    return v;
}

std::size_t mxfp8_total_bytes(std::int32_t N, std::int32_t K) {
    return align_up(std::size_t(N) * std::size_t(K)) +
           align_up(std::size_t(N) * std::size_t(K / 32));
}

std::size_t nvfp4_total_bytes(std::int32_t N, std::int32_t K) {
    return align_up(std::size_t(N) * std::size_t(K / 2)) +
           align_up(std::size_t(N) * std::size_t(K / 16));
}

std::size_t bf16_bytes(std::int64_t elems) {
    return align_up(static_cast<std::size_t>(elems) * sizeof(__nv_bfloat16));
}

} // namespace

std::unique_ptr<VisionEncoder> VisionEncoder::try_load(const std::filesystem::path& model_dir,
                                                       const DeviceContext& device,
                                                       bool use_ij_pos_encoding,
                                                       int read_threads) {
    device.bind_to_current_thread();
    SafetensorsModel sf(model_dir);
    if (!sf.contains("model.vision_tower.patch_embedder.patch_embedding.weight")) {
        return nullptr;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<VisionEncoder> enc(new VisionEncoder());
    enc->use_ij_pos_encoding_ = use_ij_pos_encoding;

    constexpr std::int32_t H = dims::kVisionHidden;        // 1536
    constexpr std::int32_t I = dims::kVisionInter;         // 8960
    constexpr std::int32_t P = dims::kVisionPatchDim;      // 1176
    constexpr std::int32_t T = dims::kVisionPosTable;      // 1024
    constexpr std::int32_t O = dims::kVisionOutHidden;     // 6144
    constexpr std::int32_t A = dims::kVisionAdapterHidden; // 4096
    constexpr std::int32_t D = dims::kHidden;              // 6656

    // 1. Compute exact arena size for all 1,159 vision tensors.
    std::size_t total_bytes = 0;
    total_bytes += bf16_bytes(std::int64_t(H) * P); // patch_embedding
    total_bytes += bf16_bytes(std::int64_t(T) * H); // position_embedding_table
    total_bytes += 4 * bf16_bytes(H);               // ln_pre.{w,b}, ln_post.{w,b}
    total_bytes += bf16_bytes(std::int64_t(A) * O); // adapter.fc1
    total_bytes += bf16_bytes(std::int64_t(A) * A); // adapter.fc2
    total_bytes += bf16_bytes(std::int64_t(D) * A); // vision_projection

    for (std::int32_t l = 0; l < dims::kVisionLayers; ++l) {
        total_bytes += 4 * bf16_bytes(H);                 // norm1.{w,b}, norm2.{w,b}
        total_bytes += mxfp8_total_bytes(3 * H, H);       // packed qkv
        total_bytes += bf16_bytes(3 * H);                 // packed qkv bias
        total_bytes += mxfp8_total_bytes(H, H);           // attn.proj
        total_bytes += bf16_bytes(H);                     // attn.proj bias
        total_bytes += nvfp4_total_bytes(I, H);           // mlp.fc1
        total_bytes += bf16_bytes(I);                     // mlp.fc1 bias
        total_bytes += mxfp8_total_bytes(H, I);           // mlp.fc2
        total_bytes += bf16_bytes(H);                     // mlp.fc2 bias
    }

    enc->weights_buf_ = DeviceBuffer(total_bytes);
    DeviceArena arena(DeviceSpan{enc->weights_buf_.p, enc->weights_buf_.bytes});

    std::vector<UploadRequest> reqs;
    reqs.reserve(1200);
    std::uint64_t meta_bytes_read = 0;

    auto queue_bf16 = [&](const std::string& name, std::int64_t d0,
                          std::int64_t d1 = -1) -> const __nv_bfloat16* {
        auto ref              = require_tensor(sf, name, "BF16", d0, d1);
        const std::size_t nb  = static_cast<std::size_t>(ref->bytes);
        auto* dst             = static_cast<__nv_bfloat16*>(arena.alloc_bytes(nb).data);
        reqs.push_back(upload_request(ref, dst));
        return dst;
    };

    auto queue_mxfp8 = [&](const std::string& prefix, std::int32_t N,
                           std::int32_t K) -> Mxfp8Matrix {
        auto w_ref = require_tensor(sf, prefix + ".weight", "F8_E4M3", N, K);
        auto s_ref = require_tensor(sf, prefix + ".weight_scale_inv", "U8", N, K / 32);
        Mxfp8Matrix m{};
        m.codes  = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(N) * K).data);
        m.scales = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(N) * (K / 32)).data);
        m.N      = N;
        m.K      = K;
        reqs.push_back(upload_request(w_ref, const_cast<std::uint8_t*>(m.codes)));
        reqs.push_back(upload_request(s_ref, const_cast<std::uint8_t*>(m.scales)));
        return m;
    };

    auto queue_nvfp4 = [&](const std::string& prefix, std::int32_t N,
                           std::int32_t K) -> kernels::Nvfp4Matrix {
        auto w_ref     = require_tensor(sf, prefix + ".weight", "U8", N, K / 2);
        auto s_ref     = require_tensor(sf, prefix + ".weight_scale", "F8_E4M3", N, K / 16);
        const float s2 = read_scale2_f32(sf, prefix + ".weight_scale_2");
        meta_bytes_read += sizeof(float);
        kernels::Nvfp4Matrix m{};
        m.codes  = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(N) * (K / 2)).data);
        m.scales = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(N) * (K / 16)).data);
        m.scale2 = s2;
        m.N      = N;
        m.K      = K;
        reqs.push_back(upload_request(w_ref, const_cast<std::uint8_t*>(m.codes)));
        reqs.push_back(upload_request(s_ref, const_cast<std::uint8_t*>(m.scales)));
        return m;
    };

    enc->patch_embed_w_ =
        queue_bf16("model.vision_tower.patch_embedder.patch_embedding.weight", H, P);
    enc->pos_embed_w_ =
        queue_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight", T, H);
    enc->ln_pre_w_      = queue_bf16("model.vision_tower.ln_pre.weight", H);
    enc->ln_pre_b_      = queue_bf16("model.vision_tower.ln_pre.bias", H);
    enc->ln_post_w_     = queue_bf16("model.vision_tower.ln_post.weight", H);
    enc->ln_post_b_     = queue_bf16("model.vision_tower.ln_post.bias", H);
    enc->adapter_fc1_w_ = queue_bf16("model.vision_adapter.fc1.weight", A, O);
    enc->adapter_fc2_w_ = queue_bf16("model.vision_adapter.fc2.weight", A, A);
    enc->vision_proj_w_ = queue_bf16("model.vision_projection.weight", D, A);

    for (std::int32_t l = 0; l < dims::kVisionLayers; ++l) {
        const std::string lp = "model.vision_tower.layers." + std::to_string(l) + ".";
        Layer& lw            = enc->layers_[std::size_t(l)];

        lw.norm1_w = queue_bf16(lp + "norm1.weight", H);
        lw.norm1_b = queue_bf16(lp + "norm1.bias", H);

        // Pack Q, K, V into contiguous [4608, 1536] MXFP8 + [4608] BF16 bias.
        auto* qkv_c =
            static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(3 * H) * H).data);
        auto* qkv_s =
            static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(3 * H) * (H / 32)).data);
        auto* qkv_b =
            static_cast<__nv_bfloat16*>(arena.alloc_bytes(std::size_t(3 * H) * sizeof(__nv_bfloat16)).data);

        const std::size_t c_stride = std::size_t(H) * H;
        const std::size_t s_stride = std::size_t(H) * (H / 32);
        const char* names[3]       = {"attn.q_proj", "attn.k_proj", "attn.v_proj"};
        for (int p = 0; p < 3; ++p) {
            const std::string pp = lp + names[p];
            reqs.push_back(upload_request(require_tensor(sf, pp + ".weight", "F8_E4M3", H, H),
                                          qkv_c + std::size_t(p) * c_stride));
            reqs.push_back(upload_request(
                require_tensor(sf, pp + ".weight_scale_inv", "U8", H, H / 32),
                qkv_s + std::size_t(p) * s_stride));
            reqs.push_back(upload_request(require_tensor(sf, pp + ".bias", "BF16", H),
                                          qkv_b + std::size_t(p) * H));
        }
        lw.qkv   = Mxfp8Matrix{qkv_c, qkv_s, 3 * H, H};
        lw.qkv_b = qkv_b;

        lw.proj    = queue_mxfp8(lp + "attn.proj", H, H);
        lw.proj_b  = queue_bf16(lp + "attn.proj.bias", H);
        lw.norm2_w = queue_bf16(lp + "norm2.weight", H);
        lw.norm2_b = queue_bf16(lp + "norm2.bias", H);
        lw.fc1     = queue_nvfp4(lp + "mlp.fc1", I, H);
        lw.fc1_b   = queue_bf16(lp + "mlp.fc1.bias", I);
        lw.fc2     = queue_mxfp8(lp + "mlp.fc2", H, I);
        lw.fc2_b   = queue_bf16(lp + "mlp.fc2.bias", H);
    }

    UploadOptions uopts{};
    uopts.reader_threads      = std::max(1, read_threads);
    DeviceUploader uploader(uopts);
    const UploadStats ustats  = uploader.upload(reqs, device.stream);

    // Reusable BF16 weight dequant buffer (sized for largest quantized matrix: [8960, 1536] = 27.5 MiB)
    // and cuBLASLt workspace (32 MiB).
    enc->dequant_buf_ = DeviceBuffer(std::size_t(I) * std::size_t(H) * sizeof(__nv_bfloat16));
    enc->cublas_ws_   = DeviceBuffer(kernels::kVisionCublasWorkspaceBytes);

    const double secs          = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    enc->metrics_.seconds      = secs;
    enc->metrics_.bytes_read   = ustats.bytes + meta_bytes_read;
    enc->metrics_.h2d_bytes    = ustats.bytes;
    enc->metrics_.device_bytes = enc->weights_buf_.bytes + enc->dequant_buf_.bytes + enc->cublas_ws_.bytes;

    spdlog::info(
        "Loaded Muse Glimmer 1.5 vision encoder (50L MXFP8/NVFP4, {:.2f} GiB VRAM, ij_pos={}) in "
        "{:.2f}s ({:.1f} GiB/s)",
        double(enc->weights_buf_.bytes) / double(1ULL << 30), use_ij_pos_encoding ? "true" : "false",
        secs, (double(enc->metrics_.bytes_read) / double(1ULL << 30)) / std::max(1e-6, secs));
    return enc;
}

void VisionEncoder::ensure_scratch(std::int32_t max_patches) {
    if (max_patches <= scratch_cap_patches_) return;
    const std::int32_t cap = std::max<std::int32_t>(max_patches, 2048);

    const std::size_t sz_x    = bf16_bytes(std::int64_t(cap) * dims::kVisionHidden); // 1536
    const std::size_t sz_norm = bf16_bytes(std::int64_t(cap) * dims::kVisionHidden); // 1536
    const std::size_t sz_tmp  = bf16_bytes(std::int64_t(cap) * dims::kVisionHidden); // 1536
    // Shared between patches[N, 1176], qkv[N, 4608]+Q/K/V[3*N, 1536] (= N*9216),
    // mlp_fc1[N, 8960], shuffle[N/4, 6144], adapter[N/4, 4096].
    const std::size_t sz_wide = bf16_bytes(std::int64_t(cap) * (2 * dims::kVisionQkvDim)); // 9216

    std::size_t off          = 0;
    const std::size_t off_x  = off; off += sz_x;
    const std::size_t off_n  = off; off += sz_norm;
    const std::size_t off_t  = off; off += sz_tmp;
    const std::size_t off_w  = off; off += sz_wide;

    scratch_buf_         = DeviceBuffer(off);
    scratch_cap_patches_ = cap;
    auto* base           = static_cast<unsigned char*>(scratch_buf_.p);
    ws_x_                = reinterpret_cast<__nv_bfloat16*>(base + off_x);
    ws_norm_             = reinterpret_cast<__nv_bfloat16*>(base + off_n);
    ws_tmp_              = reinterpret_cast<__nv_bfloat16*>(base + off_t);
    ws_wide_             = reinterpret_cast<__nv_bfloat16*>(base + off_w);
}

void VisionEncoder::ensure_grid_meta(std::int32_t grid_h, std::int32_t grid_w,
                                     cudaStream_t stream) {
    if (grid_h == meta_grid_h_ && grid_w == meta_grid_w_) return;

    const std::int32_t N   = grid_h * grid_w;
    constexpr std::int32_t W = dims::kVisionWindowPatches; // 32
    const std::int32_t nwh = (grid_h + W - 1) / W;
    const std::int32_t nww = (grid_w + W - 1) / W;

    std::vector<std::int32_t> win_idx;
    win_idx.reserve(std::size_t(N));
    std::vector<std::int32_t> inv_win_idx(std::size_t(N), 0);
    std::vector<std::int32_t> pos_xy;
    pos_xy.reserve(std::size_t(N) * 2);
    std::vector<kernels::VisionAttnTile> win_tiles;
    std::vector<kernels::VisionAttnTile> full_tiles;

    std::int32_t cursor = 0;
    for (std::int32_t wh = 0; wh < nwh; ++wh) {
        const std::int32_t r0 = wh * W;
        const std::int32_t r1 = std::min(grid_h, r0 + W);
        for (std::int32_t ww = 0; ww < nww; ++ww) {
            const std::int32_t c0        = ww * W;
            const std::int32_t c1        = std::min(grid_w, c0 + W);
            const std::int32_t win_start = cursor;
            for (std::int32_t r = r0; r < r1; ++r) {
                for (std::int32_t c = c0; c < c1; ++c) {
                    const std::int32_t orig = r * grid_w + c;
                    win_idx.push_back(orig);
                    inv_win_idx[std::size_t(orig)] = cursor;
                    // MuseGlimmer: position_ids = get_vision_position_ids(...).flip(-1) + 1 -> (w+1, h+1)
                    pos_xy.push_back(c + 1);
                    pos_xy.push_back(r + 1);
                    ++cursor;
                }
            }
            const std::int32_t win_end = cursor;
            for (std::int32_t q0 = win_start; q0 < win_end; q0 += 64) {
                win_tiles.push_back(
                    kernels::VisionAttnTile{q0, std::min(q0 + 64, win_end), win_start, win_end});
            }
        }
    }
    for (std::int32_t q0 = 0; q0 < N; q0 += 64) {
        full_tiles.push_back(kernels::VisionAttnTile{q0, std::min(q0 + 64, N), 0, N});
    }

    const std::size_t sz_wi = align_up(win_idx.size() * sizeof(std::int32_t));
    const std::size_t sz_iw = align_up(inv_win_idx.size() * sizeof(std::int32_t));
    const std::size_t sz_px = align_up(pos_xy.size() * sizeof(std::int32_t));
    const std::size_t sz_wt = align_up(win_tiles.size() * sizeof(kernels::VisionAttnTile));
    const std::size_t sz_ft = align_up(full_tiles.size() * sizeof(kernels::VisionAttnTile));
    const std::size_t total = sz_wi + sz_iw + sz_px + sz_wt + sz_ft;

    std::vector<unsigned char> host_meta(total, 0);
    std::size_t off = 0;
    const std::size_t off_wi = off;
    std::memcpy(host_meta.data() + off_wi, win_idx.data(), win_idx.size() * sizeof(std::int32_t));
    off += sz_wi;
    const std::size_t off_iw = off;
    std::memcpy(host_meta.data() + off_iw, inv_win_idx.data(),
                inv_win_idx.size() * sizeof(std::int32_t));
    off += sz_iw;
    const std::size_t off_px = off;
    std::memcpy(host_meta.data() + off_px, pos_xy.data(), pos_xy.size() * sizeof(std::int32_t));
    off += sz_px;
    const std::size_t off_wt = off;
    std::memcpy(host_meta.data() + off_wt, win_tiles.data(),
                win_tiles.size() * sizeof(kernels::VisionAttnTile));
    off += sz_wt;
    const std::size_t off_ft = off;
    std::memcpy(host_meta.data() + off_ft, full_tiles.data(),
                full_tiles.size() * sizeof(kernels::VisionAttnTile));

    if (meta_buf_.bytes < total) {
        meta_buf_ = DeviceBuffer(total);
    }
    CUDA_CHECK(cudaMemcpyAsync(meta_buf_.p, host_meta.data(), total, cudaMemcpyHostToDevice, stream));
    // Ensure host_meta stays alive until H2D copy finishes (meta is tiny, < 300 KB).
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto* base          = static_cast<const unsigned char*>(meta_buf_.p);
    d_window_index_     = reinterpret_cast<const std::int32_t*>(base + off_wi);
    d_inv_window_index_ = reinterpret_cast<const std::int32_t*>(base + off_iw);
    d_pos_xy_           = reinterpret_cast<const std::int32_t*>(base + off_px);
    d_win_tiles_        = reinterpret_cast<const kernels::VisionAttnTile*>(base + off_wt);
    d_full_tiles_       = reinterpret_cast<const kernels::VisionAttnTile*>(base + off_ft);
    num_win_tiles_      = static_cast<std::int32_t>(win_tiles.size());
    num_full_tiles_     = static_cast<std::int32_t>(full_tiles.size());
    meta_grid_h_        = grid_h;
    meta_grid_w_        = grid_w;
}

void VisionEncoder::encode_image(const std::uint16_t* patches_bf16_host, std::int32_t grid_h,
                                 std::int32_t grid_w, __nv_bfloat16* out_dev, cudaStream_t stream,
                                 std::uint64_t content_hash) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % dims::kVisionMergeSize) != 0 ||
        (grid_w % dims::kVisionMergeSize) != 0) {
        throw std::invalid_argument("vision: grid_h and grid_w must be positive multiples of 2");
    }

    const std::int32_t n        = grid_h * grid_w;
    const std::int32_t n_tokens = n / dims::kVisionMergeUnit;
    const std::size_t out_bytes =
        static_cast<std::size_t>(n_tokens) * dims::kHidden * sizeof(__nv_bfloat16);

    if (content_hash != 0) {
        const EmbedCacheKey key{content_hash, grid_h, grid_w};
        auto it = embed_index_.find(key);
        if (it != embed_index_.end()) {
            embed_lru_.splice(embed_lru_.begin(), embed_lru_, it->second);
            CUDA_CHECK(cudaMemcpyAsync(out_dev, it->second->buf.p, out_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            return;
        }
    }

    ensure_scratch(n);
    ensure_grid_meta(grid_h, grid_w, stream);

    auto* deq = static_cast<__nv_bfloat16*>(dequant_buf_.p);

    // 1. Upload BF16 patches [N, 1176] -> patch_embedding -> pos_embed -> ln_pre -> window permute
    //    -> layer-0 norm1.
    const std::size_t patch_bytes =
        static_cast<std::size_t>(n) * dims::kVisionPatchDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(ws_wide_, patches_bf16_host, patch_bytes, cudaMemcpyHostToDevice,
                               stream));
    cublas_.gemm_bf16(ws_wide_, patch_embed_w_, ws_norm_, n, dims::kVisionHidden,
                      dims::kVisionPatchDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_pos_embed_add(ws_norm_, pos_embed_w_, grid_h, grid_w, use_ij_pos_encoding_,
                                  stream);
    kernels::vision_layernorm(ws_norm_, ln_pre_w_, ln_pre_b_, ws_tmp_, n, stream);
    kernels::vision_gather_rows_1536(ws_tmp_, d_window_index_, ws_x_, n, stream);
    kernels::vision_layernorm(ws_x_, layers_[0].norm1_w, layers_[0].norm1_b, ws_norm_, n, stream);

    __nv_bfloat16* ws_q = ws_wide_ + static_cast<std::size_t>(n) * dims::kVisionQkvDim;
    __nv_bfloat16* ws_k = ws_q + static_cast<std::size_t>(n) * dims::kVisionHidden;
    __nv_bfloat16* ws_v = ws_k + static_cast<std::size_t>(n) * dims::kVisionHidden;

    // 2. 50 ViT encoder layers (37 window_attention + 13 full_attention).
    for (std::int32_t l = 0; l < dims::kVisionLayers; ++l) {
        const Layer& lw = layers_[std::size_t(l)];

        // 2a. Self-attention: QKV MXFP8 -> RoPE split -> FlashAttention -> proj MXFP8 -> res + norm2
        kernels::vision_dequant_mxfp8_to_bf16(lw.qkv.codes, lw.qkv.scales, deq, lw.qkv.N, lw.qkv.K,
                                              stream);
        const bool qkv_fused = cublas_.gemm_bf16(
            ws_norm_, deq, ws_wide_, n, dims::kVisionQkvDim, dims::kVisionHidden, cublas_ws_.p,
            cublas_ws_.bytes, stream, lw.qkv_b, kernels::VisionGemmEpilogue::Bias);
        kernels::vision_qkv_rope_split(ws_wide_, qkv_fused ? nullptr : lw.qkv_b, d_pos_xy_, ws_q,
                                       ws_k, ws_v, n, stream);

        const bool is_full = dims::is_vision_full_layer(l);
        kernels::vision_flash_attention_bf16(ws_q, ws_k, ws_v,
                                             is_full ? d_full_tiles_ : d_win_tiles_,
                                             is_full ? num_full_tiles_ : num_win_tiles_, n,
                                             ws_norm_, stream);

        kernels::vision_dequant_mxfp8_to_bf16(lw.proj.codes, lw.proj.scales, deq, lw.proj.N,
                                              lw.proj.K, stream);
        const bool proj_fused = cublas_.gemm_bf16(
            ws_norm_, deq, ws_tmp_, n, dims::kVisionHidden, dims::kVisionHidden, cublas_ws_.p,
            cublas_ws_.bytes, stream, lw.proj_b, kernels::VisionGemmEpilogue::Bias);
        kernels::vision_residual_add_layernorm(ws_x_, ws_tmp_, proj_fused ? nullptr : lw.proj_b,
                                               lw.norm2_w, lw.norm2_b, ws_norm_, n, stream);

        // 2b. MLP: fc1 NVFP4 -> exact erf GELU -> fc2 MXFP8 -> res + next norm1 (or ln_post)
        kernels::nvfp4_dequant_to_bf16(lw.fc1, deq, stream);
        const bool fc1_fused = cublas_.gemm_bf16(
            ws_norm_, deq, ws_wide_, n, dims::kVisionInter, dims::kVisionHidden, cublas_ws_.p,
            cublas_ws_.bytes, stream, lw.fc1_b, kernels::VisionGemmEpilogue::Bias);
        kernels::vision_bias_gelu_exact(ws_wide_, fc1_fused ? nullptr : lw.fc1_b, ws_wide_, n,
                                        dims::kVisionInter, stream);

        kernels::vision_dequant_mxfp8_to_bf16(lw.fc2.codes, lw.fc2.scales, deq, lw.fc2.N, lw.fc2.K,
                                              stream);
        const bool fc2_fused = cublas_.gemm_bf16(
            ws_wide_, deq, ws_tmp_, n, dims::kVisionHidden, dims::kVisionInter, cublas_ws_.p,
            cublas_ws_.bytes, stream, lw.fc2_b, kernels::VisionGemmEpilogue::Bias);

        const bool is_last           = (l + 1 == dims::kVisionLayers);
        const __nv_bfloat16* next_nw = is_last ? ln_post_w_ : layers_[std::size_t(l + 1)].norm1_w;
        const __nv_bfloat16* next_nb = is_last ? ln_post_b_ : layers_[std::size_t(l + 1)].norm1_b;
        kernels::vision_residual_add_layernorm(ws_x_, ws_tmp_, fc2_fused ? nullptr : lw.fc2_b,
                                               next_nw, next_nb, ws_norm_, n, stream);
    }

    // 3. Fused window un-permute + 2x2 pixel_shuffle (with permute(0,2,1)) -> [n_tokens, 6144].
    kernels::vision_unpermute_pixel_shuffle(ws_norm_, d_inv_window_index_, grid_h, grid_w, ws_wide_,
                                            stream);

    // 4. vision_adapter: fc1 [4096, 6144] -> GELU -> fc2 [4096, 4096] -> GELU (no bias).
    cublas_.gemm_bf16(ws_wide_, adapter_fc1_w_, ws_x_, n_tokens, dims::kVisionAdapterHidden,
                      dims::kVisionOutHidden, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_gelu_exact(ws_x_, nullptr, ws_x_, n_tokens, dims::kVisionAdapterHidden,
                                    stream);
    cublas_.gemm_bf16(ws_x_, adapter_fc2_w_, ws_wide_, n_tokens, dims::kVisionAdapterHidden,
                      dims::kVisionAdapterHidden, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_gelu_exact(ws_wide_, nullptr, ws_wide_, n_tokens,
                                    dims::kVisionAdapterHidden, stream);

    // 5. vision_projection [6656, 4096] (no bias) -> perception_emb_norm (weightless RMSNorm 1e-5).
    cublas_.gemm_bf16(ws_wide_, vision_proj_w_, out_dev, n_tokens, dims::kHidden,
                      dims::kVisionAdapterHidden, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_weightless_rmsnorm_6656(out_dev, out_dev, n_tokens, dims::kRmsEps, stream);

    if (content_hash != 0 && out_bytes <= kEmbedCacheMaxBytes) {
        while ((!embed_lru_.empty() && embed_cache_bytes_ + out_bytes > kEmbedCacheMaxBytes) ||
               embed_lru_.size() >= kEmbedCacheMaxEntries) {
            embed_cache_bytes_ -= embed_lru_.back().buf.bytes;
            embed_index_.erase(embed_lru_.back().key);
            embed_lru_.pop_back();
        }
        const EmbedCacheKey key{content_hash, grid_h, grid_w};
        DeviceBuffer cached(out_bytes);
        CUDA_CHECK(cudaMemcpyAsync(cached.p, out_dev, out_bytes, cudaMemcpyDeviceToDevice, stream));
        embed_cache_bytes_ += out_bytes;
        embed_lru_.push_front(EmbedCacheEntry{key, std::move(cached)});
        embed_index_[key] = embed_lru_.begin();
    }
}

} // namespace mengine::model
