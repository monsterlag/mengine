#include "model/state.h"

#include "core/device.h"

#include <cuda.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace mengine::model {
namespace {

constexpr std::size_t kAlign              = 256;
constexpr std::int32_t kInitialMappedTok  = 4096;
constexpr std::int32_t kGrowStepTok       = 4096;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr std::size_t align_up_to(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

struct VmmApi {
    using FnDeviceGetAttr = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
    using FnGetGran       = CUresult(CUDAAPI*)(std::size_t*, const CUmemAllocationProp*,
                                         CUmemAllocationGranularity_flags);
    using FnAddrReserve   = CUresult(CUDAAPI*)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                                             unsigned long long);
    using FnAddrFree      = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
    using FnMemCreate     = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, std::size_t,
                                           const CUmemAllocationProp*, unsigned long long);
    using FnMemRelease    = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
    using FnMemMap        = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, std::size_t,
                                        CUmemGenericAllocationHandle, unsigned long long);
    using FnMemUnmap      = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
    using FnMemSetAccess  = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                              std::size_t);
    using FnGetErrStr     = CUresult(CUDAAPI*)(CUresult, const char**);

    FnDeviceGetAttr device_get_attr = nullptr;
    FnGetGran get_gran              = nullptr;
    FnAddrReserve addr_reserve      = nullptr;
    FnAddrFree addr_free            = nullptr;
    FnMemCreate mem_create          = nullptr;
    FnMemRelease mem_release        = nullptr;
    FnMemMap mem_map                = nullptr;
    FnMemUnmap mem_unmap            = nullptr;
    FnMemSetAccess mem_set_access   = nullptr;
    FnGetErrStr get_err_str         = nullptr;
    bool loaded                     = false;

    template <typename Fn>
    static bool load_sym(const char* name, Fn& out) {
        void* ptr = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        const cudaError_t err =
            cudaGetDriverEntryPointByVersion(name, &ptr, 12000, cudaEnableDefault, nullptr);
#else
        const cudaError_t err = cudaGetDriverEntryPoint(name, &ptr, cudaEnableDefault, nullptr);
#endif
        if (err != cudaSuccess || ptr == nullptr) return false;
        out = reinterpret_cast<Fn>(ptr);
        return true;
    }

    static const VmmApi& get() {
        static const VmmApi api = [] {
            VmmApi a;
            a.loaded = load_sym("cuDeviceGetAttribute", a.device_get_attr) &&
                       load_sym("cuMemGetAllocationGranularity", a.get_gran) &&
                       load_sym("cuMemAddressReserve", a.addr_reserve) &&
                       load_sym("cuMemAddressFree", a.addr_free) &&
                       load_sym("cuMemCreate", a.mem_create) &&
                       load_sym("cuMemRelease", a.mem_release) &&
                       load_sym("cuMemMap", a.mem_map) &&
                       load_sym("cuMemUnmap", a.mem_unmap) &&
                       load_sym("cuMemSetAccess", a.mem_set_access);
            (void)load_sym("cuGetErrorString", a.get_err_str);
            return a;
        }();
        return api;
    }

    std::string err_msg(CUresult r) const {
        const char* s = nullptr;
        if (get_err_str && get_err_str(r, &s) == CUDA_SUCCESS && s != nullptr) return s;
        return "CUresult(" + std::to_string(int(r)) + ")";
    }
};

void mark_byte_range(std::vector<std::uint8_t>& chunks, std::size_t gran, std::size_t begin,
                     std::size_t end) {
    if (end <= begin) return;
    const std::size_t c0  = begin / gran;
    const std::size_t c1  = (end + gran - 1) / gran;
    const std::size_t lim = std::min(c1, chunks.size());
    for (std::size_t c = c0; c < lim; ++c) chunks[c] = 1;
}

std::int32_t round_capacity(std::int32_t tokens) {
    if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
    const std::int32_t page = kernels::kGlobalKvPageSize;
    if (tokens > std::numeric_limits<std::int32_t>::max() - (page - 1)) {
        throw std::invalid_argument("max_context exceeds page-aligned range");
    }
    return (tokens + page - 1) / page * page;
}

struct Layout {
    std::int32_t cap = 0;
    std::array<std::size_t, dims::kLocalLayers> swa_k{};
    std::array<std::size_t, dims::kLocalLayers> swa_v{};
    std::size_t swa_plane_bytes = 0;

    std::array<std::size_t, dims::kDflashLayers> df_k{};
    std::array<std::size_t, dims::kDflashLayers> df_v{};
    std::size_t df_plane_bytes = 0;

    std::size_t fixed_bytes = 0;

    // Global NoPE layer planes
    std::array<std::size_t, dims::kGlobalLayers> g_k0{}; // k_codes or k_bf16
    std::array<std::size_t, dims::kGlobalLayers> g_v0{}; // v_codes or v_bf16
    std::array<std::size_t, dims::kGlobalLayers> g_ks{}; // k_scales (NVFP4 only)
    std::array<std::size_t, dims::kGlobalLayers> g_vs{}; // v_scales (NVFP4 only)
    std::size_t g_data_bytes  = 0;
    std::size_t g_scale_bytes = 0;

    std::size_t total = 0;
};

Layout compute_layout(const StateOptions& o) {
    Layout l;
    l.cap = round_capacity(o.max_context);
    std::size_t off = 0;

    // 1. Fixed SWA rings (39 local layers)
    l.swa_plane_bytes =
        std::size_t(dims::kSwaRingCap) * dims::kKvDim * sizeof(__nv_bfloat16);
    for (std::int32_t i = 0; i < dims::kLocalLayers; ++i) {
        l.swa_k[std::size_t(i)] = off;
        off                     = align_up(off + l.swa_plane_bytes);
        l.swa_v[std::size_t(i)] = off;
        off                     = align_up(off + l.swa_plane_bytes);
    }

    // 2. Fixed DFlash-2 rings (5 layers, optional)
    if (o.has_dflash) {
        l.df_plane_bytes =
            std::size_t(dims::kDflashRingCap) * dims::kDflashKvDim * sizeof(__nv_bfloat16);
        for (std::int32_t i = 0; i < dims::kDflashLayers; ++i) {
            l.df_k[std::size_t(i)] = off;
            off                    = align_up(off + l.df_plane_bytes);
            l.df_v[std::size_t(i)] = off;
            off                    = align_up(off + l.df_plane_bytes);
        }
    }
    l.fixed_bytes = off;

    // 3. Position-addressed Global NoPE planes (13 layers)
    if (o.kv_cache == KvCacheStorage::NVFP4) {
        l.g_data_bytes  = std::size_t(l.cap) * dims::kKvHeads * kernels::kKvNvfp4CodeBytes;
        l.g_scale_bytes = std::size_t(l.cap) * dims::kKvHeads * kernels::kKvNvfp4Groups;
        for (std::int32_t i = 0; i < dims::kGlobalLayers; ++i) {
            l.g_k0[std::size_t(i)] = off;
            off                    = align_up(off + l.g_data_bytes);
            l.g_v0[std::size_t(i)] = off;
            off                    = align_up(off + l.g_data_bytes);
            l.g_ks[std::size_t(i)] = off;
            off                    = align_up(off + l.g_scale_bytes);
            l.g_vs[std::size_t(i)] = off;
            off                    = align_up(off + l.g_scale_bytes);
        }
    } else {
        l.g_data_bytes  = std::size_t(l.cap) * dims::kKvDim * sizeof(__nv_bfloat16);
        l.g_scale_bytes = 0;
        for (std::int32_t i = 0; i < dims::kGlobalLayers; ++i) {
            l.g_k0[std::size_t(i)] = off;
            off                    = align_up(off + l.g_data_bytes);
            l.g_v0[std::size_t(i)] = off;
            off                    = align_up(off + l.g_data_bytes);
        }
    }

    l.total = off;
    return l;
}

std::size_t count_initial_vmm_bytes(std::size_t total_bytes, std::int32_t capacity,
                                    const std::vector<PositionRegion>& pos_regions,
                                    std::size_t gran) {
    const std::size_t va_size    = align_up_to(total_bytes, gran);
    const std::size_t num_chunks = va_size / gran;
    std::vector<std::uint8_t> want(num_chunks, 0);
    std::size_t at = 0;
    for (const PositionRegion& r : pos_regions) {
        if (r.offset > at) mark_byte_range(want, gran, at, r.offset);
        at = std::max(at, r.offset + r.bytes);
    }
    if (total_bytes > at) mark_byte_range(want, gran, at, total_bytes);
    const std::size_t init_tok = std::size_t(std::min(capacity, kInitialMappedTok));
    for (const PositionRegion& r : pos_regions) {
        const std::size_t nb = std::min(r.bytes, init_tok * r.bytes_per_token);
        if (nb > 0) mark_byte_range(want, gran, r.offset, r.offset + nb);
    }
    std::size_t count = 0;
    for (std::uint8_t v : want) count += v;
    return count * gran;
}

} // namespace

struct ModelState::VmmBacking {
    struct Mapping {
        CUdeviceptr ptr                     = 0;
        std::size_t bytes                   = 0;
        CUmemGenericAllocationHandle handle = 0;
    };

    CUdeviceptr va_base = 0;
    std::size_t va_size = 0;
    std::size_t gran    = 0;
    CUmemAllocationProp prop{};
    CUmemAccessDesc access{};
    std::vector<std::uint8_t> chunk_mapped;
    std::vector<Mapping> mappings;
    std::size_t mapped_bytes = 0;

    ~VmmBacking() {
        const VmmApi& api = VmmApi::get();
        if (!api.loaded) return;
        for (const Mapping& m : mappings) {
            if (m.ptr) (void)api.mem_unmap(m.ptr, m.bytes);
            if (m.handle) (void)api.mem_release(m.handle);
        }
        if (va_base) (void)api.addr_free(va_base, va_size);
    }

    void commit_chunks(const std::vector<std::uint8_t>& want, bool zero_mapped,
                       const char* context_label) {
        const VmmApi& api = VmmApi::get();
        std::vector<Mapping> added;
        std::vector<std::pair<std::size_t, std::size_t>> added_runs;
        bool did_zero = false;
        try {
            const std::size_t n = chunk_mapped.size();
            std::size_t c       = 0;
            while (c < n) {
                if (!want[c] || chunk_mapped[c]) {
                    ++c;
                    continue;
                }
                const std::size_t r0 = c;
                while (c < n && want[c] && !chunk_mapped[c]) ++c;
                const std::size_t run_bytes = (c - r0) * gran;
                const CUdeviceptr ptr       = va_base + r0 * gran;
                CUmemGenericAllocationHandle handle = 0;
                CUresult cr = api.mem_create(&handle, run_bytes, &prop, 0);
                if (cr != CUDA_SUCCESS) {
                    throw std::runtime_error(std::string(context_label) + ": cuMemCreate(" +
                                             std::to_string(run_bytes) +
                                             " B) failed: " + api.err_msg(cr));
                }
                cr = api.mem_map(ptr, run_bytes, 0, handle, 0);
                if (cr != CUDA_SUCCESS) {
                    (void)api.mem_release(handle);
                    throw std::runtime_error(std::string(context_label) +
                                             ": cuMemMap failed: " + api.err_msg(cr));
                }
                added.push_back({ptr, run_bytes, handle});
                added_runs.push_back({r0, c});
                cr = api.mem_set_access(ptr, run_bytes, &access, 1);
                if (cr != CUDA_SUCCESS) {
                    throw std::runtime_error(std::string(context_label) +
                                             ": cuMemSetAccess failed: " + api.err_msg(cr));
                }
                if (zero_mapped) {
                    CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(ptr), 0, run_bytes));
                    did_zero = true;
                }
            }
            if (did_zero) {
                // Settle legacy default stream before consumers run on non-blocking streams.
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
            }
        } catch (...) {
            for (const Mapping& m : added) {
                (void)api.mem_unmap(m.ptr, m.bytes);
                (void)api.mem_release(m.handle);
            }
            throw;
        }
        for (const Mapping& m : added) {
            mappings.push_back(m);
            mapped_bytes += m.bytes;
        }
        for (const auto& [r0, r1] : added_runs) {
            for (std::size_t c = r0; c < r1; ++c) chunk_mapped[c] = 1;
        }
    }

    static std::unique_ptr<VmmBacking> try_create(std::size_t total_bytes, std::int32_t capacity,
                                                  const std::vector<PositionRegion>& pos_regions,
                                                  std::int32_t init_tokens) {
        const VmmApi& api = VmmApi::get();
        if (!api.loaded) return nullptr;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
        if (cudaFree(nullptr) != cudaSuccess) return nullptr;
        int vmm_supported = 0;
        if (api.device_get_attr(&vmm_supported,
                                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                dev) != CUDA_SUCCESS ||
            !vmm_supported) {
            return nullptr;
        }
        auto b               = std::make_unique<VmmBacking>();
        b->prop.type         = CU_MEM_ALLOCATION_TYPE_PINNED;
        b->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        b->prop.location.id  = dev;
        if (api.get_gran(&b->gran, &b->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            b->gran == 0) {
            return nullptr;
        }
        b->access.location = b->prop.location;
        b->access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        b->va_size         = align_up_to(total_bytes, b->gran);
        if (api.addr_reserve(&b->va_base, b->va_size, b->gran, 0, 0) != CUDA_SUCCESS ||
            b->va_base == 0) {
            return nullptr;
        }
        const std::size_t num_chunks = b->va_size / b->gran;
        b->chunk_mapped.assign(num_chunks, 0);
        std::vector<std::uint8_t> want(num_chunks, 0);
        std::size_t at = 0;
        for (const PositionRegion& r : pos_regions) {
            if (r.offset > at) mark_byte_range(want, b->gran, at, r.offset);
            at = std::max(at, r.offset + r.bytes);
        }
        if (total_bytes > at) mark_byte_range(want, b->gran, at, total_bytes);
        const std::size_t init_page_tok =
            std::size_t(round_capacity(std::min(capacity, init_tokens)));
        for (const PositionRegion& r : pos_regions) {
            const std::size_t nb = std::min(r.bytes, init_page_tok * r.bytes_per_token);
            if (nb > 0) mark_byte_range(want, b->gran, r.offset, r.offset + nb);
        }
        b->commit_chunks(want, /*zero_mapped=*/true, "ModelState VMM init");
        return b;
    }

    void ensure_position_tokens(const std::vector<PositionRegion>& pos_regions,
                                std::size_t page_tokens) {
        std::vector<std::uint8_t> want(chunk_mapped.size(), 0);
        bool any_new = false;
        for (const PositionRegion& r : pos_regions) {
            const std::size_t nb = std::min(r.bytes, page_tokens * r.bytes_per_token);
            if (nb == 0) continue;
            const std::size_t c0 = r.offset / gran;
            const std::size_t c1 = std::min((r.offset + nb + gran - 1) / gran, chunk_mapped.size());
            for (std::size_t c = c0; c < c1; ++c) {
                if (!chunk_mapped[c]) {
                    want[c] = 1;
                    any_new = true;
                }
            }
        }
        if (any_new) {
            commit_chunks(want, /*zero_mapped=*/false, "ModelState VMM grow");
        }
    }
};

std::size_t ModelState::bytes_per_global_token(KvCacheStorage storage) noexcept {
    if (storage == KvCacheStorage::NVFP4) {
        return std::size_t(dims::kGlobalLayers) * 2 * dims::kKvHeads *
               (kernels::kKvNvfp4CodeBytes + kernels::kKvNvfp4Groups); // 3,744 B/tok
    }
    return std::size_t(dims::kGlobalLayers) * 2 * dims::kKvDim * sizeof(__nv_bfloat16); // 13,312
}

std::size_t ModelState::device_bytes(const StateOptions& options) {
    return compute_layout(options).total;
}

std::size_t ModelState::initial_device_bytes(const StateOptions& options) {
    const Layout l = compute_layout(options);
    if (l.cap <= kInitialMappedTok) return l.total;
    constexpr std::size_t kTypicalVmmGran = 2ULL << 20;
    return std::min(l.total, count_initial_vmm_bytes(l.total, l.cap, position_regions(options),
                                                     kTypicalVmmGran));
}

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
    const Layout l = compute_layout(options);
    std::vector<PositionRegion> regions;
    if (options.kv_cache == KvCacheStorage::NVFP4) {
        const std::size_t d_per_tok = l.g_data_bytes / std::size_t(l.cap);
        const std::size_t s_per_tok = l.g_scale_bytes / std::size_t(l.cap);
        regions.reserve(dims::kGlobalLayers * 4);
        for (std::int32_t i = 0; i < dims::kGlobalLayers; ++i) {
            regions.push_back({l.g_k0[std::size_t(i)], l.g_data_bytes, d_per_tok});
            regions.push_back({l.g_v0[std::size_t(i)], l.g_data_bytes, d_per_tok});
            regions.push_back({l.g_ks[std::size_t(i)], l.g_scale_bytes, s_per_tok});
            regions.push_back({l.g_vs[std::size_t(i)], l.g_scale_bytes, s_per_tok});
        }
    } else {
        const std::size_t d_per_tok = l.g_data_bytes / std::size_t(l.cap);
        regions.reserve(dims::kGlobalLayers * 2);
        for (std::int32_t i = 0; i < dims::kGlobalLayers; ++i) {
            regions.push_back({l.g_k0[std::size_t(i)], l.g_data_bytes, d_per_tok});
            regions.push_back({l.g_v0[std::size_t(i)], l.g_data_bytes, d_per_tok});
        }
    }
    return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
    const Layout l = compute_layout(options);
    bytes_         = l.total;
    fixed_bytes_   = l.fixed_bytes;
    pos_regions_   = position_regions(options);

    if (memory) {
        base_          = static_cast<unsigned char*>(memory);
        mapped_tokens_ = capacity_;
        mapped_bytes_  = bytes_;
    } else {
        bool use_vmm = capacity_ > kInitialMappedTok;
        if (const char* env = std::getenv("MENGINE_KV_VMM")) {
            if (std::atoi(env) == 0) use_vmm = false;
        }
        if (use_vmm) {
            const std::int32_t init_tok = std::min(capacity_, kInitialMappedTok);
            vmm_ = VmmBacking::try_create(l.total, capacity_, pos_regions_, init_tok);
            if (vmm_) {
                base_          = reinterpret_cast<unsigned char*>(vmm_->va_base);
                mapped_tokens_ = init_tok;
                mapped_bytes_  = vmm_->mapped_bytes;
            }
        }
        if (!vmm_) {
            buffer_ = DeviceBuffer(l.total);
            buffer_.fill(0);
            base_          = static_cast<unsigned char*>(buffer_.p);
            mapped_tokens_ = capacity_;
            mapped_bytes_  = bytes_;
        }
    }

    for (std::int32_t i = 0; i < dims::kLocalLayers; ++i) {
        swa_[std::size_t(i)].k_ring =
            reinterpret_cast<__nv_bfloat16*>(base_ + l.swa_k[std::size_t(i)]);
        swa_[std::size_t(i)].v_ring =
            reinterpret_cast<__nv_bfloat16*>(base_ + l.swa_v[std::size_t(i)]);
    }

    if (options_.has_dflash) {
        for (std::int32_t i = 0; i < dims::kDflashLayers; ++i) {
            dflash_k_[std::size_t(i)] =
                reinterpret_cast<__nv_bfloat16*>(base_ + l.df_k[std::size_t(i)]);
            dflash_v_[std::size_t(i)] =
                reinterpret_cast<__nv_bfloat16*>(base_ + l.df_v[std::size_t(i)]);
        }
    }

    for (std::int32_t i = 0; i < dims::kGlobalLayers; ++i) {
        auto& g  = global_[std::size_t(i)];
        g.format = options_.kv_cache;
        if (options_.kv_cache == KvCacheStorage::NVFP4) {
            g.k_codes  = base_ + l.g_k0[std::size_t(i)];
            g.v_codes  = base_ + l.g_v0[std::size_t(i)];
            g.k_scales = base_ + l.g_ks[std::size_t(i)];
            g.v_scales = base_ + l.g_vs[std::size_t(i)];
        } else {
            g.k_bf16 = reinterpret_cast<__nv_bfloat16*>(base_ + l.g_k0[std::size_t(i)]);
            g.v_bf16 = reinterpret_cast<__nv_bfloat16*>(base_ + l.g_v0[std::size_t(i)]);
        }
    }
}

ModelState::~ModelState() = default;

void ModelState::grow_capacity(std::int32_t needed_tokens) {
    if (needed_tokens > capacity_) {
        throw std::out_of_range("ModelState::ensure_capacity exceeds max_context");
    }
    if (!vmm_) {
        mapped_tokens_ = capacity_;
        return;
    }
    const std::int32_t target = std::min(
        capacity_, ((needed_tokens + kGrowStepTok - 1) / kGrowStepTok) * kGrowStepTok);
    const std::size_t page_tokens = std::size_t(round_capacity(target));
    vmm_->ensure_position_tokens(pos_regions_, page_tokens);
    mapped_tokens_ = target;
    mapped_bytes_  = vmm_->mapped_bytes;
}

void ModelState::reset(cudaStream_t stream) {
    if (fixed_bytes_ > 0) {
        CUDA_CHECK(cudaMemsetAsync(base_, 0, fixed_bytes_, stream));
    }
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
    std::vector<Region> out;
    if (fixed_bytes_ > 0) {
        out.push_back({base_, fixed_bytes_});
    }
    return out;
}

} // namespace mengine::model
