#include "kepler/hal.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define KB_CUDA_CALL __stdcall
#else
#include <dlfcn.h>
#define KB_CUDA_CALL
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace kepler {

// CUDA Driver API constants (zero CUDA Toolkit headers required)
constexpr int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEM_PER_BLK  = 8;
constexpr int CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12;
constexpr int CU_DEVICE_ATTRIBUTE_CLOCK_RATE              = 13;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT    = 16;
constexpr int CU_DEVICE_ATTRIBUTE_PCI_BUS_ID              = 33;
constexpr int CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID           = 34;
constexpr int CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE       = 36;
constexpr int CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37;
constexpr int CU_DEVICE_ATTRIBUTE_CC_MAJOR                = 75;
constexpr int CU_DEVICE_ATTRIBUTE_CC_MINOR                = 76;

constexpr int CU_FUNC_CACHE_PREFER_SHARED = 1;
constexpr int CU_JIT_INFO_LOG_BUFFER      = 3;
constexpr int CU_JIT_INFO_LOG_BUFFER_SIZE = 4;
constexpr int CU_JIT_ERROR_LOG_BUFFER     = 5;
constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE= 6;
constexpr int CU_JIT_TARGET               = 9;
constexpr int CU_JIT_LOG_VERBOSE          = 12;

struct KeplerHAL::DriverFns {
    CUresult(KB_CUDA_CALL* cuInit)(unsigned int) = nullptr;
    CUresult(KB_CUDA_CALL* cuDriverGetVersion)(int*) = nullptr;
    CUresult(KB_CUDA_CALL* cuDeviceGetCount)(int*) = nullptr;
    CUresult(KB_CUDA_CALL* cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult(KB_CUDA_CALL* cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult(KB_CUDA_CALL* cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult(KB_CUDA_CALL* cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
    CUresult(KB_CUDA_CALL* cuDeviceCanAccessPeer)(int*, CUdevice, CUdevice) = nullptr;
    CUresult(KB_CUDA_CALL* cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult(KB_CUDA_CALL* cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult(KB_CUDA_CALL* cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult(KB_CUDA_CALL* cuCtxSynchronize)() = nullptr;
    CUresult(KB_CUDA_CALL* cuCtxEnablePeerAccess)(CUcontext, unsigned int) = nullptr;
    CUresult(KB_CUDA_CALL* cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult(KB_CUDA_CALL* cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuStreamSynchronize)(CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult(KB_CUDA_CALL* cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult(KB_CUDA_CALL* cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult(KB_CUDA_CALL* cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuEventSynchronize)(CUevent) = nullptr;
    CUresult(KB_CUDA_CALL* cuEventQuery)(CUevent) = nullptr;
    CUresult(KB_CUDA_CALL* cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemFreeHost)(void*) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemcpyPeerAsync)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t) = nullptr;
    CUresult(KB_CUDA_CALL* cuMemsetD32_v2)(CUdeviceptr, unsigned int, size_t) = nullptr;
    CUresult(KB_CUDA_CALL* cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult(KB_CUDA_CALL* cuModuleUnload)(CUmodule) = nullptr;
    CUresult(KB_CUDA_CALL* cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult(KB_CUDA_CALL* cuFuncSetCacheConfig)(CUfunction, int) = nullptr;
    CUresult(KB_CUDA_CALL* cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                           unsigned int, unsigned int, unsigned int,
                                           unsigned int, CUstream, void**, void**) = nullptr;
};

namespace {
inline void cu_check(CUresult rc, const char* what) {
    if (rc != CUDA_SUCCESS) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "KeplerHAL CUDA error %d in %s", rc, what);
        throw std::runtime_error(buf);
    }
}

template <typename T>
void load_sym(void* dll, T& out, const char* name, bool optional = false) {
#ifdef _WIN32
    out = reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(dll), name));
#else
    out = reinterpret_cast<T>(dlsym(dll, name));
#endif
    if (!out && !optional) {
        throw std::runtime_error(std::string("KeplerHAL missing host CUDA driver symbol: ") + name);
    }
}

KeplerArchProfile build_arch_profile(int cc_maj, int cc_min, int drv_ver) {
    KeplerArchProfile p{};
    p.sm_arch = cc_maj * 10 + cc_min;
    if (cc_maj == 3 && cc_min == 0) {
        p.max_regs_per_thread = 63;
        p.max_smem_per_sm_bytes = 49152;
        p.has_ldg_ro_cache = false;
        p.has_funnel_shift = false;
        p.arch_codename = "Kepler GK104/106/107 (sm_30)";
    } else if (cc_maj == 3 && cc_min == 2) {
        p.max_regs_per_thread = 255;
        p.max_smem_per_sm_bytes = 49152;
        p.has_ldg_ro_cache = true;
        p.has_funnel_shift = true;
        p.arch_codename = "Kepler GK20A (sm_32)";
    } else if (cc_maj == 3 && cc_min == 5) {
        p.max_regs_per_thread = 255;
        p.max_smem_per_sm_bytes = 49152;
        p.has_ldg_ro_cache = true;
        p.has_funnel_shift = true;
        p.arch_codename = "Kepler GK110/GK208 (sm_35)";
    } else if (cc_maj == 3 && cc_min == 7) {
        p.max_regs_per_thread = 255;
        p.max_smem_per_sm_bytes = 114688; // 112 KB/SMX on GK210 (Tesla K80)
        p.has_ldg_ro_cache = true;
        p.has_funnel_shift = true;
        p.arch_codename = "Kepler GK210 (sm_37)";
    } else {
        p.max_regs_per_thread = 255;
        p.max_smem_per_sm_bytes = 65536;
        p.has_ldg_ro_cache = true;
        p.has_funnel_shift = true;
        p.arch_codename = "NVIDIA sm_" + std::to_string(p.sm_arch);
    }

    if (drv_ver >= 11040)      p.max_ptx_version = "6.5";
    else if (drv_ver >= 10000) p.max_ptx_version = "6.3";
    else if (drv_ver >= 9010)  p.max_ptx_version = "6.1";
    else                       p.max_ptx_version = "5.0";
    return p;
}
} // namespace

// ============================================================================
// CachingAllocator (Power-of-Two Slab Pool per GPU Die)
// ============================================================================
CachingAllocator::CachingAllocator(int device_id, KeplerHAL* hal)
    : device_id_(device_id), hal_(hal) {}

CachingAllocator::~CachingAllocator() {
    if (hal_ && hal_->is_initialized()) {
        empty_cache();
    }
}

size_t CachingAllocator::round_bucket(size_t bytes) {
    if (bytes <= 256) return 256;
    if (bytes <= (16ull << 20)) {
        size_t b = 256;
        while (b < bytes) b <<= 1;
        return b;
    }
    constexpr size_t step = (4ull << 20);
    return ((bytes + step - 1) / step) * step;
}

CUdeviceptr CachingAllocator::allocate(size_t bytes) {
    if (bytes == 0) return 0;
    const size_t bucket = round_bucket(bytes);
    std::lock_guard<std::mutex> lk(mu_);

    auto it = free_buckets_.find(bucket);
    if (it != free_buckets_.end() && !it->second.empty()) {
        CUdeviceptr ptr = it->second.back();
        it->second.pop_back();
        live_allocs_[ptr] = bucket;
        stats_.active_bytes += bucket;
        stats_.peak_active_bytes = std::max(stats_.peak_active_bytes, stats_.active_bytes);
        stats_.cache_hits++;
        return ptr;
    }

    CUdeviceptr ptr = 0;
    CUresult rc = hal_->raw_mem_alloc(device_id_, &ptr, bucket);
    if (rc != CUDA_SUCCESS) {
        for (auto& kv : free_buckets_) {
            for (CUdeviceptr p : kv.second) {
                hal_->raw_mem_free(device_id_, p);
                stats_.reserved_bytes -= kv.first;
            }
            kv.second.clear();
        }
        rc = hal_->raw_mem_alloc(device_id_, &ptr, bucket);
        cu_check(rc, "cuMemAlloc_v2 (after cache eviction)");
    }

    live_allocs_[ptr] = bucket;
    stats_.active_bytes += bucket;
    stats_.reserved_bytes += bucket;
    stats_.peak_active_bytes = std::max(stats_.peak_active_bytes, stats_.active_bytes);
    stats_.cache_misses++;
    return ptr;
}

void CachingAllocator::free(CUdeviceptr ptr) {
    if (ptr == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_allocs_.find(ptr);
    if (it == live_allocs_.end()) return;
    const size_t bucket = it->second;
    live_allocs_.erase(it);
    stats_.active_bytes -= bucket;
    free_buckets_[bucket].push_back(ptr);
}

void CachingAllocator::empty_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : free_buckets_) {
        for (CUdeviceptr p : kv.second) {
            hal_->raw_mem_free(device_id_, p);
            stats_.reserved_bytes -= kv.first;
        }
        kv.second.clear();
    }
}

AllocatorStats CachingAllocator::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

// ============================================================================
// KeplerHAL (Universal Kepler sm_30/32/35/37 + Windows/Linux)
// ============================================================================
KeplerHAL& KeplerHAL::instance() {
    static KeplerHAL inst;
    return inst;
}

KeplerHAL::~KeplerHAL() {
    if (!initialized_) return;
#ifdef _WIN32
    // On Windows, static destructors execute under the OS Loader Lock (DLL_PROCESS_DETACH),
    // where nvcuda.dll may already be detached. Calling cuCtxDestroy/cuStreamSynchronize
    // inside DLL_PROCESS_DETACH causes 0xC0000409 fastfail; the OS/driver reclaims contexts cleanly.
    initialized_ = false;
    return;
#else
    try {
        if (fns_ && fns_->cuCtxSynchronize) {
            for (size_t i = 0; i < contexts_.size(); ++i) {
                if (contexts_[i] && fns_->cuCtxSetCurrent(contexts_[i]) == CUDA_SUCCESS) {
                    if (compute_streams_[i]) fns_->cuStreamSynchronize(compute_streams_[i]);
                    if (dma_streams_[i]) fns_->cuStreamSynchronize(dma_streams_[i]);
                }
            }
        }
        allocators_.clear();
        for (int i = 0; i < 2; ++i) {
            if (staging_buf_[i] && fns_ && fns_->cuMemFreeHost) {
                fns_->cuMemFreeHost(staging_buf_[i]);
                staging_buf_[i] = nullptr;
            }
        }
        for (size_t i = 0; i < contexts_.size(); ++i) {
            if (contexts_[i] && fns_) {
                if (fns_->cuCtxSetCurrent(contexts_[i]) == CUDA_SUCCESS) {
                    if (compute_streams_[i]) fns_->cuStreamDestroy_v2(compute_streams_[i]);
                    if (dma_streams_[i]) fns_->cuStreamDestroy_v2(dma_streams_[i]);
                    fns_->cuCtxDestroy_v2(contexts_[i]);
                }
            }
        }
    } catch (...) {
    }
    initialized_ = false;
#endif
}

void KeplerHAL::load_driver_symbols() {
#ifdef _WIN32
    char sysdir[MAX_PATH]{};
    GetSystemDirectoryA(sysdir, MAX_PATH);
    std::string full_path = std::string(sysdir) + "\\nvcuda.dll";
    void* dll = LoadLibraryA(full_path.c_str());
    if (!dll) dll = LoadLibraryA("nvcuda.dll");
    if (!dll) throw std::runtime_error("Failed to load host System32\\nvcuda.dll");
#else
    void* dll = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!dll) dll = dlopen("/usr/lib/x86_64-linux-gnu/libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!dll) throw std::runtime_error("Failed to load host libcuda.so.1");
#endif
    nvcuda_dll_ = dll;

    fns_ = std::make_unique<DriverFns>();
    load_sym(dll, fns_->cuInit, "cuInit");
    load_sym(dll, fns_->cuDriverGetVersion, "cuDriverGetVersion");
    load_sym(dll, fns_->cuDeviceGetCount, "cuDeviceGetCount");
    load_sym(dll, fns_->cuDeviceGet, "cuDeviceGet");
    load_sym(dll, fns_->cuDeviceGetName, "cuDeviceGetName");
    load_sym(dll, fns_->cuDeviceGetAttribute, "cuDeviceGetAttribute");
    load_sym(dll, fns_->cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2");
    load_sym(dll, fns_->cuDeviceCanAccessPeer, "cuDeviceCanAccessPeer");
    load_sym(dll, fns_->cuCtxCreate_v2, "cuCtxCreate_v2");
    load_sym(dll, fns_->cuCtxDestroy_v2, "cuCtxDestroy_v2");
    load_sym(dll, fns_->cuCtxSetCurrent, "cuCtxSetCurrent");
    load_sym(dll, fns_->cuCtxSynchronize, "cuCtxSynchronize");
    load_sym(dll, fns_->cuCtxEnablePeerAccess, "cuCtxEnablePeerAccess");
    load_sym(dll, fns_->cuStreamCreate, "cuStreamCreate");
    load_sym(dll, fns_->cuStreamDestroy_v2, "cuStreamDestroy_v2");
    load_sym(dll, fns_->cuStreamSynchronize, "cuStreamSynchronize");
    load_sym(dll, fns_->cuStreamWaitEvent, "cuStreamWaitEvent", true);
    load_sym(dll, fns_->cuEventCreate, "cuEventCreate");
    load_sym(dll, fns_->cuEventDestroy_v2, "cuEventDestroy_v2");
    load_sym(dll, fns_->cuEventRecord, "cuEventRecord");
    load_sym(dll, fns_->cuEventSynchronize, "cuEventSynchronize");
    load_sym(dll, fns_->cuEventQuery, "cuEventQuery", true);
    load_sym(dll, fns_->cuEventElapsedTime, "cuEventElapsedTime");
    load_sym(dll, fns_->cuMemGetInfo_v2, "cuMemGetInfo_v2", true);
    load_sym(dll, fns_->cuMemAlloc_v2, "cuMemAlloc_v2");
    load_sym(dll, fns_->cuMemFree_v2, "cuMemFree_v2");
    load_sym(dll, fns_->cuMemHostAlloc, "cuMemHostAlloc");
    load_sym(dll, fns_->cuMemFreeHost, "cuMemFreeHost");
    load_sym(dll, fns_->cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2");
    load_sym(dll, fns_->cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2");
    load_sym(dll, fns_->cuMemcpyDtoD_v2, "cuMemcpyDtoD_v2");
    load_sym(dll, fns_->cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2");
    load_sym(dll, fns_->cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2");
    load_sym(dll, fns_->cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync_v2");
    load_sym(dll, fns_->cuMemcpyPeerAsync, "cuMemcpyPeerAsync");
    load_sym(dll, fns_->cuMemsetD8_v2, "cuMemsetD8_v2", true);
    load_sym(dll, fns_->cuMemsetD32_v2, "cuMemsetD32_v2");
    load_sym(dll, fns_->cuModuleLoadDataEx, "cuModuleLoadDataEx");
    load_sym(dll, fns_->cuModuleUnload, "cuModuleUnload");
    load_sym(dll, fns_->cuModuleGetFunction, "cuModuleGetFunction");
    load_sym(dll, fns_->cuFuncSetCacheConfig, "cuFuncSetCacheConfig");
    load_sym(dll, fns_->cuLaunchKernel, "cuLaunchKernel");
}

bool KeplerHAL::initialize() {
    if (initialized_) return true;
    load_driver_symbols();
    cu_check(fns_->cuInit(0), "cuInit");

    int drv_ver = 0;
    cu_check(fns_->cuDriverGetVersion(&drv_ver), "cuDriverGetVersion");

    int raw_count = 0;
    cu_check(fns_->cuDeviceGetCount(&raw_count), "cuDeviceGetCount");
    if (raw_count <= 0) return false;

    devices_.clear();
    contexts_.clear();
    compute_streams_.clear();
    dma_streams_.clear();
    allocators_.clear();

    // Select all sm_30+ compute GPUs (skips Fermi display-only GPUs like Quadro 2000 CC 2.1!)
    std::vector<CUdevice> cu_devs;
    for (int i = 0; i < raw_count; ++i) {
        CUdevice dev = 0;
        cu_check(fns_->cuDeviceGet(&dev, i), "cuDeviceGet");

        int cc_maj = 0, cc_min = 0, bus_id = -1, pci_dev = 0;
        fns_->cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_CC_MAJOR, dev);
        fns_->cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_CC_MINOR, dev);
        fns_->cuDeviceGetAttribute(&bus_id, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev);
        fns_->cuDeviceGetAttribute(&pci_dev, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, dev);
        if (cc_maj < 3) continue;

        const int logical_idx = static_cast<int>(devices_.size());
        DeviceInfo info{};
        info.index = logical_idx;
        info.cuda_ordinal = i;
        info.pci_bus_id = bus_id;
        info.pci_device_id = pci_dev;
        char bdf[32]{};
        std::snprintf(bdf, sizeof(bdf), "0000:%02x:%02x.0", bus_id >= 0 ? bus_id : 0, pci_dev);
        info.pci_bus_str = bdf;
        info.driver_version = drv_ver;
        char name_buf[128]{};
        fns_->cuDeviceGetName(name_buf, sizeof(name_buf), dev);
        info.name = name_buf[0] ? std::string(name_buf) : ("NVIDIA Kepler GPU #" + std::to_string(logical_idx));
        info.cc_major = cc_maj;
        info.cc_minor = cc_min;
        info.arch = build_arch_profile(cc_maj, cc_min, drv_ver);
        fns_->cuDeviceGetAttribute(&info.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        fns_->cuDeviceGetAttribute(&info.clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
        fns_->cuDeviceGetAttribute(&info.mem_clock_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
        fns_->cuDeviceGetAttribute(&info.bus_width_bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
        fns_->cuDeviceGetAttribute(&info.regs_per_sm, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, dev);
        fns_->cuDeviceGetAttribute(&info.shared_mem_per_block, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEM_PER_BLK, dev);
        fns_->cuDeviceTotalMem_v2(&info.total_vram_bytes, dev);
        info.temp_c = nvapi_.read_temp_by_bus_id(bus_id, i);

        CUcontext ctx = nullptr;
        cu_check(fns_->cuCtxCreate_v2(&ctx, 0, dev), "cuCtxCreate_v2");
        CUstream cs = nullptr, ds = nullptr;
        cu_check(fns_->cuStreamCreate(&cs, 0), "cuStreamCreate(compute)");
        cu_check(fns_->cuStreamCreate(&ds, 0), "cuStreamCreate(dma)");

        devices_.push_back(info);
        contexts_.push_back(ctx);
        compute_streams_.push_back(cs);
        dma_streams_.push_back(ds);
        cu_devs.push_back(dev);
        allocators_.push_back(std::make_unique<CachingAllocator>(logical_idx, this));
    }

    if (devices_.empty()) return false;

    // N x N P2P topology matrix (works for dual GRID K2, GTX 690, Titan Z, multi-K80 rigs!)
    const size_t n = devices_.size();
    p2p_matrix_.assign(n, std::vector<bool>(n, false));
    for (size_t i = 0; i < n; ++i) {
        p2p_matrix_[i][i] = true;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            int can = 0;
            fns_->cuDeviceCanAccessPeer(&can, cu_devs[i], cu_devs[j]);
            if (can) {
                fns_->cuCtxSetCurrent(contexts_[i]);
                if (fns_->cuCtxEnablePeerAccess(contexts_[j], 0) == CUDA_SUCCESS) {
                    p2p_matrix_[i][j] = true;
                    devices_[i].peer_to_peer_capable = true;
                }
            }
        }
    }

    fns_->cuCtxSetCurrent(contexts_[0]);
    initialized_ = true;
    return true;
}

bool KeplerHAL::can_access_peer(int src_dev, int dst_dev) const {
    if (src_dev < 0 || dst_dev < 0 ||
        static_cast<size_t>(src_dev) >= p2p_matrix_.size() ||
        static_cast<size_t>(dst_dev) >= p2p_matrix_.size()) {
        return false;
    }
    return p2p_matrix_[src_dev][dst_dev];
}

void KeplerHAL::mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) {
    set_device(dev);
    size_t f = 0, t = devices_.at(dev).total_vram_bytes;
    if (fns_->cuMemGetInfo_v2) {
        fns_->cuMemGetInfo_v2(&f, &t);
    } else {
        auto st = allocator_stats(dev);
        f = (t > st.active_bytes) ? (t - st.active_bytes) : 0;
    }
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
}

void KeplerHAL::set_device(int dev) {
    cu_check(fns_->cuCtxSetCurrent(contexts_.at(dev)), "cuCtxSetCurrent");
}

void KeplerHAL::synchronize(int dev) {
    set_device(dev);
    cu_check(fns_->cuStreamSynchronize(compute_streams_[dev]), "cuStreamSynchronize(compute)");
    cu_check(fns_->cuStreamSynchronize(dma_streams_[dev]), "cuStreamSynchronize(dma)");
}

void KeplerHAL::synchronize_all() {
    for (int i = 0; i < device_count(); ++i) synchronize(i);
}

CUstream KeplerHAL::create_stream(int dev) {
    set_device(dev);
    CUstream st = nullptr;
    cu_check(fns_->cuStreamCreate(&st, 0), "cuStreamCreate");
    return st;
}

void KeplerHAL::destroy_stream(int dev, CUstream stream) {
    if (!stream) return;
    set_device(dev);
    fns_->cuStreamDestroy_v2(stream);
}

void KeplerHAL::synchronize_stream(int dev, CUstream stream) {
    set_device(dev);
    cu_check(fns_->cuStreamSynchronize(stream ? stream : compute_streams_[dev]), "cuStreamSynchronize");
}

CUevent KeplerHAL::create_event(int dev) {
    set_device(dev);
    CUevent ev = nullptr;
    cu_check(fns_->cuEventCreate(&ev, 0), "cuEventCreate");
    return ev;
}

void KeplerHAL::destroy_event(int dev, CUevent ev) {
    if (!ev) return;
    set_device(dev);
    fns_->cuEventDestroy_v2(ev);
}

void KeplerHAL::record_event(int dev, CUevent ev, CUstream stream) {
    set_device(dev);
    cu_check(fns_->cuEventRecord(ev, stream ? stream : compute_streams_[dev]), "cuEventRecord");
}

void KeplerHAL::stream_wait_event(int dev, CUstream stream, CUevent ev) {
    if (!fns_->cuStreamWaitEvent) return;
    set_device(dev);
    cu_check(fns_->cuStreamWaitEvent(stream ? stream : compute_streams_[dev], ev, 0), "cuStreamWaitEvent");
}

void KeplerHAL::synchronize_event(int dev, CUevent ev) {
    set_device(dev);
    cu_check(fns_->cuEventSynchronize(ev), "cuEventSynchronize");
}

bool KeplerHAL::query_event_complete(int dev, CUevent ev) {
    if (!fns_->cuEventQuery) return true;
    set_device(dev);
    return fns_->cuEventQuery(ev) == CUDA_SUCCESS;
}

float KeplerHAL::event_elapsed_ms(CUevent start, CUevent stop) {
    float ms = 0.0f;
    if (fns_->cuEventElapsedTime( &ms, start, stop) == CUDA_SUCCESS) return ms;
    return 0.0f;
}

CUdeviceptr KeplerHAL::alloc(int dev, size_t bytes) {
    return allocators_.at(dev)->allocate(bytes);
}

void KeplerHAL::free(int dev, CUdeviceptr ptr) {
    allocators_.at(dev)->free(ptr);
}

void KeplerHAL::empty_cache(int dev) {
    allocators_.at(dev)->empty_cache();
}

AllocatorStats KeplerHAL::allocator_stats(int dev) const {
    return allocators_.at(dev)->stats();
}

CUresult KeplerHAL::raw_mem_alloc(int dev, CUdeviceptr* dptr, size_t bytes) {
    set_device(dev);
    return fns_->cuMemAlloc_v2(dptr, bytes);
}

CUresult KeplerHAL::raw_mem_free(int dev, CUdeviceptr dptr) {
    set_device(dev);
    return fns_->cuMemFree_v2(dptr);
}

CUresult KeplerHAL::raw_host_alloc(void** pp, size_t bytes, unsigned int flags) {
    set_device(0);
    return fns_->cuMemHostAlloc(pp, bytes, flags);
}

CUresult KeplerHAL::raw_host_free(void* p) {
    set_device(0);
    return fns_->cuMemFreeHost(p);
}

void KeplerHAL::memcpy_htod(int dev, CUdeviceptr dst, const void* src, size_t bytes, bool async) {
    if (bytes == 0) return;
    set_device(dev);
    if (async) {
        cu_check(fns_->cuMemcpyHtoDAsync_v2(dst, src, bytes, dma_streams_[dev]), "cuMemcpyHtoDAsync_v2");
    } else {
        cu_check(fns_->cuMemcpyHtoD_v2(dst, src, bytes), "cuMemcpyHtoD_v2");
    }
}

void KeplerHAL::memcpy_dtoh(int dev, void* dst, CUdeviceptr src, size_t bytes, bool async) {
    if (bytes == 0) return;
    set_device(dev);
    if (async) {
        cu_check(fns_->cuMemcpyDtoHAsync_v2(dst, src, bytes, dma_streams_[dev]), "cuMemcpyDtoHAsync_v2");
    } else {
        cu_check(fns_->cuMemcpyDtoH_v2(dst, src, bytes), "cuMemcpyDtoH_v2");
    }
}

void KeplerHAL::memcpy_dtod(int dev, CUdeviceptr dst, CUdeviceptr src, size_t bytes, bool async) {
    if (bytes == 0) return;
    set_device(dev);
    if (async) {
        cu_check(fns_->cuMemcpyDtoDAsync_v2(dst, src, bytes, compute_streams_[dev]), "cuMemcpyDtoDAsync_v2");
    } else {
        cu_check(fns_->cuMemcpyDtoD_v2(dst, src, bytes), "cuMemcpyDtoD_v2");
    }
}

void KeplerHAL::memcpy_htod_stream(int dev, CUdeviceptr dst, const void* src, size_t bytes, CUstream stream) {
    if (bytes == 0) return;
    set_device(dev);
    cu_check(fns_->cuMemcpyHtoDAsync_v2(dst, src, bytes, stream ? stream : compute_streams_[dev]), "cuMemcpyHtoDAsync_v2");
}

void KeplerHAL::memcpy_dtoh_stream(int dev, void* dst, CUdeviceptr src, size_t bytes, CUstream stream) {
    if (bytes == 0) return;
    set_device(dev);
    cu_check(fns_->cuMemcpyDtoHAsync_v2(dst, src, bytes, stream ? stream : compute_streams_[dev]), "cuMemcpyDtoHAsync_v2");
}

void KeplerHAL::memcpy_dtod_stream(int dev, CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream) {
    if (bytes == 0) return;
    set_device(dev);
    cu_check(fns_->cuMemcpyDtoDAsync_v2(dst, src, bytes, stream ? stream : compute_streams_[dev]), "cuMemcpyDtoDAsync_v2");
}

void KeplerHAL::ensure_staging_buffer(size_t bytes) {
    constexpr size_t kChunkMax = 16ull << 20;
    const size_t target = std::min(bytes, kChunkMax);
    if (staging_bytes_ >= target && staging_buf_[0] && staging_buf_[1]) return;
    for (int i = 0; i < 2; ++i) {
        if (staging_buf_[i]) {
            fns_->cuMemFreeHost(staging_buf_[i]);
            staging_buf_[i] = nullptr;
        }
        set_device(0);
        cu_check(fns_->cuMemHostAlloc(&staging_buf_[i], target, 0x01), "cuMemHostAlloc(staging)");
    }
    staging_bytes_ = target;
}

void KeplerHAL::memcpy_peer(int dst_dev, CUdeviceptr dst, int src_dev, CUdeviceptr src, size_t bytes) {
    if (bytes == 0) return;
    if (dst_dev == src_dev) {
        memcpy_dtod(dst_dev, dst, src, bytes, false);
        return;
    }

    if (can_access_peer(src_dev, dst_dev)) {
        set_device(dst_dev);
        cu_check(fns_->cuMemcpyPeerAsync(dst, contexts_[dst_dev], src, contexts_[src_dev], bytes, dma_streams_[dst_dev]),
                 "cuMemcpyPeerAsync");
        cu_check(fns_->cuStreamSynchronize(dma_streams_[dst_dev]), "cuStreamSynchronize(peer)");
        return;
    }

    std::lock_guard<std::mutex> lk(staging_mu_);
    ensure_staging_buffer(bytes);
    const size_t chunk = staging_bytes_;

    synchronize(src_dev);
    synchronize(dst_dev);

    size_t offset = 0;
    int buf_idx = 0;
    while (offset < bytes) {
        const size_t len = std::min(chunk, bytes - offset);
        set_device(src_dev);
        cu_check(fns_->cuMemcpyDtoHAsync_v2(staging_buf_[buf_idx], src + offset, len, dma_streams_[src_dev]),
                 "peer_ring DtoH");
        cu_check(fns_->cuStreamSynchronize(dma_streams_[src_dev]), "peer_ring sync src");

        set_device(dst_dev);
        cu_check(fns_->cuMemcpyHtoDAsync_v2(dst + offset, staging_buf_[buf_idx], len, dma_streams_[dst_dev]),
                 "peer_ring HtoD");
        offset += len;
        buf_idx ^= 1;
    }
    set_device(dst_dev);
    cu_check(fns_->cuStreamSynchronize(dma_streams_[dst_dev]), "peer_ring sync dst");
}

void KeplerHAL::memset_u8(int dev, CUdeviceptr dst, uint8_t value, size_t bytes) {
    if (bytes == 0) return;
    set_device(dev);
    if (fns_->cuMemsetD8_v2) {
        cu_check(fns_->cuMemsetD8_v2(dst, value, bytes), "cuMemsetD8_v2");
    } else {
        std::vector<uint8_t> tmp(bytes, value);
        memcpy_htod(dev, dst, tmp.data(), bytes, false);
    }
}

void KeplerHAL::memset_u32(int dev, CUdeviceptr dst, uint32_t value, size_t count) {
    if (count == 0) return;
    set_device(dev);
    cu_check(fns_->cuMemsetD32_v2(dst, value, count), "cuMemsetD32_v2");
}

CUmodule KeplerHAL::load_ptx(int dev, const std::string& ptx_source, std::string* error_log) {
    set_device(dev);
    char err_buf[8192]{};
    char info_buf[16384]{};
    const bool verbose = (std::getenv("KEPLER_JIT_VERBOSE") != nullptr);
    const int jit_target = devices_.at(dev).arch.sm_arch; // Dynamic: 30, 32, 35, 37, ...!
    int opts[6] = {
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE,
        CU_JIT_TARGET,
        CU_JIT_LOG_VERBOSE
    };
    void* vals[6] = {
        info_buf,
        reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(info_buf))),
        err_buf,
        reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(err_buf))),
        reinterpret_cast<void*>(static_cast<uintptr_t>(jit_target)),
        reinterpret_cast<void*>(static_cast<uintptr_t>(verbose ? 1 : 0))
    };

    CUmodule mod = nullptr;
    CUresult rc = fns_->cuModuleLoadDataEx(&mod, ptx_source.c_str(), verbose ? 6 : 5, opts, vals);
    if (verbose && info_buf[0]) {
        std::fprintf(stderr, "[KeplerHAL JIT dev=%d sm_%d]\n%s\n", dev, jit_target, info_buf);
    }
    if (error_log) *error_log = err_buf;
    if (rc != CUDA_SUCCESS) {
        std::string msg = "PTX JIT failed on sm_" + std::to_string(jit_target) +
                          " (rc=" + std::to_string(rc) + "): " + std::string(err_buf);
        throw std::runtime_error(msg);
    }
    return mod;
}

void KeplerHAL::unload_module(int dev, CUmodule mod) {
    if (!mod) return;
    set_device(dev);
    fns_->cuModuleUnload(mod);
}

CUfunction KeplerHAL::get_function(CUmodule mod, const std::string& name) {
    CUfunction fn = nullptr;
    cu_check(fns_->cuModuleGetFunction(&fn, mod, name.c_str()), name.c_str());
    return fn;
}

void KeplerHAL::set_prefer_shared(CUfunction fn) {
    fns_->cuFuncSetCacheConfig(fn, CU_FUNC_CACHE_PREFER_SHARED);
}

void KeplerHAL::launch_kernel(int dev, CUfunction fn,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t bx, uint32_t by, uint32_t bz,
                              uint32_t shared_mem_bytes,
                              void** kernel_params,
                              bool use_dma_stream) {
    set_device(dev);
    CUstream st = use_dma_stream ? dma_streams_[dev] : compute_streams_[dev];
    cu_check(fns_->cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared_mem_bytes, st, kernel_params, nullptr),
             "cuLaunchKernel");
}

void KeplerHAL::launch_kernel_on_stream(int dev, CUfunction fn,
                                        uint32_t gx, uint32_t gy, uint32_t gz,
                                        uint32_t bx, uint32_t by, uint32_t bz,
                                        uint32_t shared_mem_bytes,
                                        CUstream stream,
                                        void** kernel_params) {
    set_device(dev);
    CUstream st = stream ? stream : compute_streams_[dev];
    cu_check(fns_->cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared_mem_bytes, st, kernel_params, nullptr),
             "cuLaunchKernel(stream)");
}

float KeplerHAL::time_kernel(int dev, const std::function<void()>& fn) {
    set_device(dev);
    CUevent start = nullptr, stop = nullptr;
    cu_check(fns_->cuEventCreate(&start, 0), "cuEventCreate(start)");
    cu_check(fns_->cuEventCreate(&stop, 0), "cuEventCreate(stop)");
    cu_check(fns_->cuEventRecord(start, compute_streams_[dev]), "cuEventRecord(start)");
    fn();
    cu_check(fns_->cuEventRecord(stop, compute_streams_[dev]), "cuEventRecord(stop)");
    cu_check(fns_->cuEventSynchronize(stop), "cuEventSynchronize");
    float ms = 0.0f;
    cu_check(fns_->cuEventElapsedTime(&ms, start, stop), "cuEventElapsedTime");
    fns_->cuEventDestroy_v2(start);
    fns_->cuEventDestroy_v2(stop);
    return ms;
}

} // namespace kepler
