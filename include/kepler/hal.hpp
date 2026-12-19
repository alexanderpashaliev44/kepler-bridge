#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace kepler {

// Minimal CUDA Driver API typedefs so KeplerBridge builds with ZERO CUDA Toolkit installed!
using CUresult    = int;
using CUdevice    = int;
using CUdeviceptr = uint64_t;
using CUcontext   = void*;
using CUmodule    = void*;
using CUfunction  = void*;
using CUstream    = void*;
using CUevent     = void*;

constexpr CUresult CUDA_SUCCESS = 0;

// Dynamic Kepler Microarchitecture Profile (supports full Kepler family: sm_30, sm_32, sm_35, sm_37)
struct KeplerArchProfile {
    int sm_arch = 30;                 // 30 (GK104/106/107), 32 (GK20A), 35 (GK110/208), 37 (GK210 K80)
    int max_regs_per_thread = 63;     // 63 on sm_30/32; 255 on sm_35/37
    int max_smem_per_sm_bytes = 49152;// 48 KB on sm_30/32/35; 112 KB on sm_37 (GK210)
    bool has_ldg_ro_cache = false;    // ld.global.nc read-only texture cache (sm_32/35/37)
    bool has_funnel_shift = false;    // shf.l / shf.r (sm_32/35/37)
    std::string max_ptx_version = "5.0"; // Dynamic from cuDriverGetVersion (5.0 / 6.1 / 6.5)
    std::string arch_codename = "GK10x (sm_30)";
};

struct DeviceInfo {
    int index = 0;
    int cuda_ordinal = 0;
    int pci_bus_id = -1;
    int pci_device_id = 0;
    std::string pci_bus_str;
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int clock_khz = 0;
    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    int regs_per_sm = 0;
    int shared_mem_per_block = 0;
    size_t total_vram_bytes = 0;
    int driver_version = 0;
    int temp_c = -1;
    bool peer_to_peer_capable = false;
    KeplerArchProfile arch{};
};

struct AllocatorStats {
    size_t active_bytes = 0;
    size_t reserved_bytes = 0;
    size_t peak_active_bytes = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
};

struct TelemetrySnapshot {
    int device_index = 0;
    int temp_c = -1;
    bool nvapi_valid = false;
};

// Cross-platform thermal telemetry:
//   Windows -> NVAPI64 (bypasses legacy NVML 0C/ERR! string-table bugs on GRID K2)
//   Linux   -> libnvidia-ml.so.1 (NVML)
class NvApiTelemetry {
public:
    NvApiTelemetry();
    ~NvApiTelemetry() = default;
    bool available() const { return initialized_; }
    int device_count() const { return gpu_count_; }
    int read_temp_c(int gpu_index) const;
    int read_temp_by_bus_id(int pci_bus_id, int fallback_index) const;

private:
    bool initialized_ = false;
    int gpu_count_ = 0;
    void* handles_[64]{};
    int bus_ids_[64]{};
    void* get_thermal_fn_ = nullptr;
};

// Power-of-two slab/caching allocator per GPU die
class CachingAllocator {
public:
    CachingAllocator(int device_id, class KeplerHAL* hal);
    ~CachingAllocator();

    CUdeviceptr allocate(size_t bytes);
    void free(CUdeviceptr ptr);
    void empty_cache();
    AllocatorStats stats() const;

private:
    static size_t round_bucket(size_t bytes);

    int device_id_;
    KeplerHAL* hal_;
    mutable std::mutex mu_;
    std::unordered_map<size_t, std::vector<CUdeviceptr>> free_buckets_;
    std::unordered_map<CUdeviceptr, size_t> live_allocs_;
    AllocatorStats stats_{};
};

// Universal Kepler-Family (sm_30/sm_32/sm_35/sm_37) Hardware Abstraction Layer
class KeplerHAL {
public:
    static KeplerHAL& instance();

    bool initialize();
    bool is_initialized() const { return initialized_; }
    int device_count() const { return static_cast<int>(devices_.size()); }
    const DeviceInfo& device_info(int dev) const { return devices_.at(dev); }
    int read_temp_c(int dev) const {
        const auto& d = devices_.at(dev);
        return nvapi_.read_temp_by_bus_id(d.pci_bus_id, d.cuda_ordinal);
    }
    bool can_access_peer(int src_dev, int dst_dev) const;
    void mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes);

    // Context, Stream & Event management
    void set_device(int dev);
    CUcontext context(int dev) const { return contexts_.at(dev); }
    CUstream compute_stream(int dev) const { return compute_streams_.at(dev); }
    CUstream dma_stream(int dev) const { return dma_streams_.at(dev); }
    void synchronize(int dev);
    void synchronize_all();

    CUstream create_stream(int dev);
    void destroy_stream(int dev, CUstream stream);
    void synchronize_stream(int dev, CUstream stream);
    CUevent create_event(int dev);
    void destroy_event(int dev, CUevent ev);
    void record_event(int dev, CUevent ev, CUstream stream);
    void stream_wait_event(int dev, CUstream stream, CUevent ev);
    void synchronize_event(int dev, CUevent ev);
    bool query_event_complete(int dev, CUevent ev);
    float event_elapsed_ms(CUevent start, CUevent stop);

    // Cached device memory
    CUdeviceptr alloc(int dev, size_t bytes);
    void free(int dev, CUdeviceptr ptr);
    void empty_cache(int dev);
    AllocatorStats allocator_stats(int dev) const;

    // Raw Driver API wrappers (used by allocator, cuda_shim & TF PluggableDevice)
    CUresult raw_mem_alloc(int dev, CUdeviceptr* dptr, size_t bytes);
    CUresult raw_mem_free(int dev, CUdeviceptr dptr);
    CUresult raw_host_alloc(void** pp, size_t bytes, unsigned int flags = 0);
    CUresult raw_host_free(void* p);

    // Transfers (including N-GPU fabric: auto-selects P2P or double-buffered pinned host ring!)
    void memcpy_htod(int dev, CUdeviceptr dst, const void* src, size_t bytes, bool async = false);
    void memcpy_dtoh(int dev, void* dst, CUdeviceptr src, size_t bytes, bool async = false);
    void memcpy_dtod(int dev, CUdeviceptr dst, CUdeviceptr src, size_t bytes, bool async = false);
    void memcpy_htod_stream(int dev, CUdeviceptr dst, const void* src, size_t bytes, CUstream stream);
    void memcpy_dtoh_stream(int dev, void* dst, CUdeviceptr src, size_t bytes, CUstream stream);
    void memcpy_dtod_stream(int dev, CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream);
    void memcpy_peer(int dst_dev, CUdeviceptr dst, int src_dev, CUdeviceptr src, size_t bytes);
    void memset_u8(int dev, CUdeviceptr dst, uint8_t value, size_t bytes);
    void memset_u32(int dev, CUdeviceptr dst, uint32_t value, size_t count);

    // PTX Module & Kernel Execution (dynamic CU_JIT_TARGET per Kepler arch!)
    CUmodule load_ptx(int dev, const std::string& ptx_source, std::string* error_log = nullptr);
    void unload_module(int dev, CUmodule mod);
    CUfunction get_function(CUmodule mod, const std::string& name);
    void set_prefer_shared(CUfunction fn);
    void launch_kernel(int dev, CUfunction fn,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       uint32_t shared_mem_bytes,
                       void** kernel_params,
                       bool use_dma_stream = false);
    void launch_kernel_on_stream(int dev, CUfunction fn,
                                 uint32_t gx, uint32_t gy, uint32_t gz,
                                 uint32_t bx, uint32_t by, uint32_t bz,
                                 uint32_t shared_mem_bytes,
                                 CUstream stream,
                                 void** kernel_params);

    // Event timing helper (returns milliseconds)
    float time_kernel(int dev, const std::function<void()>& fn);

private:
    KeplerHAL() = default;
    ~KeplerHAL();
    KeplerHAL(const KeplerHAL&) = delete;
    KeplerHAL& operator=(const KeplerHAL&) = delete;

    void load_driver_symbols();
    void ensure_staging_buffer(size_t bytes);

    bool initialized_ = false;
    void* nvcuda_dll_ = nullptr;
    NvApiTelemetry nvapi_;
    std::vector<DeviceInfo> devices_;
    std::vector<CUcontext> contexts_;
    std::vector<CUstream> compute_streams_;
    std::vector<CUstream> dma_streams_;
    std::vector<std::unique_ptr<CachingAllocator>> allocators_;
    std::vector<std::vector<bool>> p2p_matrix_;

    // Double-buffered pinned host staging ring for WDDM multi-GPU transfers
    std::mutex staging_mu_;
    void* staging_buf_[2]{nullptr, nullptr};
    size_t staging_bytes_ = 0;

    // Function pointers loaded dynamically from host nvcuda.dll / libcuda.so.1
    struct DriverFns;
    std::unique_ptr<DriverFns> fns_;
};

} // namespace kepler
