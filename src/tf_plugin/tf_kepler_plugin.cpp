// ============================================================================
// KeplerBridge Native TensorFlow 2.x PluggableDevice C++ Plugin
// Implements the official TensorFlow StreamExecutor C API (SE_InitPlugin)
// and C Kernel API (TF_InitKernel) — the exact same architecture used by
// tensorflow-metal and tensorflow-directml-plugin!
//
// Registers /physical_device:KEPLER:0, /physical_device:KEPLER:1, ...
// across ALL NVIDIA Kepler GPUs (sm_30, sm_32, sm_35, sm_37) with ZERO-COPY
// VRAM tensors and native Kepler PTX 5.0 compute kernels!
// ============================================================================
#include "kepler/hal.hpp"
#include "kepler/blas.hpp"

#include "tensorflow/c/experimental/stream_executor/stream_executor.h"
#include "tensorflow/c/kernels.h"
#include "tensorflow/c/kernels_experimental.h"
#include "tensorflow/c/tf_datatype.h"
#include "tensorflow/c/tf_status.h"
#include "tensorflow/c/tf_tensor.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define TF_KEPLER_EXPORT __declspec(dllexport)
#else
#define TF_KEPLER_EXPORT __attribute__((visibility("default")))
#endif

struct SP_Stream_st {
    int dev;
    kepler::CUstream cu_stream;
};

struct SP_Event_st {
    int dev;
    kepler::CUevent cu_event;
};

struct SP_Timer_st {
    int dev;
    kepler::CUevent start;
    kepler::CUevent stop;
};

namespace {

static constexpr char kPlatformName[] = "KEPLER";
static constexpr char kDeviceType[]   = "KEPLER";
static constexpr char kDeviceVendor[] = "NVIDIA (KeplerBridge)";

static std::atomic<uint64_t> g_tf_native_kernel_calls{0};

struct KeplerDeviceHandle {
    int ordinal;
    std::string hw_name;
    std::string pci_bus;
};

inline int dev_id_of(const SP_Device* d) {
    return d ? d->ordinal : 0;
}

inline kepler::CUdeviceptr ptr_of(const SP_DeviceMemoryBase* mem) {
    return mem ? reinterpret_cast<kepler::CUdeviceptr>(mem->opaque) : 0;
}

inline kepler::CUdeviceptr tensor_ptr(const TF_Tensor* t) {
    return reinterpret_cast<kepler::CUdeviceptr>(TF_TensorData(t));
}

inline void ok(TF_Status* status) {
    if (status) TF_SetStatus(status, TF_OK, "");
}

inline void fail(TF_Status* status, const char* msg) {
    if (status) TF_SetStatus(status, TF_INTERNAL, msg ? msg : "KeplerBridge TF error");
}

// ============================================================================
// 1. StreamExecutor C API Callbacks (Zero-Copy Device Memory, Streams, Events)
// ============================================================================
void se_allocate(const SP_Device* device, uint64_t size, int64_t, SP_DeviceMemoryBase* mem) {
    mem->struct_size = SP_DEVICE_MEMORY_BASE_STRUCT_SIZE;
    mem->ext = nullptr;
    mem->payload = 0;
    if (size == 0) {
        mem->opaque = nullptr;
        mem->size = 0;
        return;
    }
    try {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) hal.initialize();
        kepler::CUdeviceptr p = hal.alloc(dev_id_of(device), static_cast<size_t>(size));
        mem->opaque = reinterpret_cast<void*>(p);
        mem->size = size;
    } catch (...) {
        mem->opaque = nullptr;
        mem->size = 0;
    }
}

void se_deallocate(const SP_Device* device, SP_DeviceMemoryBase* memory) {
    if (!memory || !memory->opaque) return;
    try {
        auto& hal = kepler::KeplerHAL::instance();
        if (hal.is_initialized()) {
            hal.free(dev_id_of(device), reinterpret_cast<kepler::CUdeviceptr>(memory->opaque));
        }
    } catch (...) {}
    memory->opaque = nullptr;
    memory->size = 0;
}

void* se_host_memory_allocate(const SP_Device*, uint64_t size) {
    if (size == 0) return nullptr;
    void* ptr = nullptr;
    auto& hal = kepler::KeplerHAL::instance();
    if (hal.is_initialized() && hal.raw_host_alloc(&ptr, static_cast<size_t>(size), 0x01) == kepler::CUDA_SUCCESS) {
        return ptr;
    }
    return std::malloc(static_cast<size_t>(size));
}

void se_host_memory_deallocate(const SP_Device*, void* mem) {
    if (!mem) return;
    auto& hal = kepler::KeplerHAL::instance();
    if (hal.is_initialized() && hal.raw_host_free(mem) == kepler::CUDA_SUCCESS) {
        return;
    }
    std::free(mem);
}

TF_Bool se_get_allocator_stats(const SP_Device* device, SP_AllocatorStats* stats) {
    if (!stats) return 0;
    auto st = kepler::KeplerHAL::instance().allocator_stats(dev_id_of(device));
    stats->struct_size = SP_ALLOCATORSTATS_STRUCT_SIZE;
    stats->num_allocs = static_cast<int64_t>(st.cache_hits + st.cache_misses);
    stats->bytes_in_use = static_cast<int64_t>(st.active_bytes);
    stats->peak_bytes_in_use = static_cast<int64_t>(st.peak_active_bytes);
    stats->largest_alloc_size = static_cast<int64_t>(st.peak_active_bytes);
    stats->has_bytes_limit = 1;
    stats->bytes_limit = static_cast<int64_t>(kepler::KeplerHAL::instance().device_info(dev_id_of(device)).total_vram_bytes);
    stats->bytes_reserved = static_cast<int64_t>(st.reserved_bytes);
    stats->peak_bytes_reserved = static_cast<int64_t>(st.reserved_bytes);
    stats->has_bytes_reservable_limit = 0;
    stats->bytes_reservable_limit = 0;
    stats->largest_free_block_bytes = 0;
    return 1;
}

TF_Bool se_device_memory_usage(const SP_Device* device, int64_t* free_b, int64_t* total_b) {
    try {
        size_t f = 0, t = 0;
        kepler::KeplerHAL::instance().mem_get_info(dev_id_of(device), &f, &t);
        if (free_b) *free_b = static_cast<int64_t>(f);
        if (total_b) *total_b = static_cast<int64_t>(t);
        return 1;
    } catch (...) {
        return 0;
    }
}

void se_create_stream(const SP_Device* device, SP_Stream* stream, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        auto cu = kepler::KeplerHAL::instance().create_stream(d);
        *stream = new SP_Stream_st{d, cu};
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_create_stream_with_options(const SP_Device* device, const SP_StreamOptions*,
                                   SP_Stream* stream, TF_Status* status) {
    se_create_stream(device, stream, status);
}

void se_destroy_stream(const SP_Device* device, SP_Stream stream) {
    if (!stream) return;
    try {
        if (kepler::KeplerHAL::instance().is_initialized()) {
            kepler::KeplerHAL::instance().destroy_stream(dev_id_of(device), stream->cu_stream);
        }
    } catch (...) {}
    delete stream;
}

void se_create_stream_dependency(const SP_Device* device, SP_Stream dependent, SP_Stream other, TF_Status* status) {
    try {
        int d_dep = dependent ? dependent->dev : dev_id_of(device);
        int d_oth = other ? other->dev : d_dep;
        auto& hal = kepler::KeplerHAL::instance();
        if (d_dep != d_oth) {
            hal.synchronize_stream(d_oth, other ? other->cu_stream : nullptr);
        } else {
            auto ev = hal.create_event(d_dep);
            hal.record_event(d_dep, ev, other ? other->cu_stream : nullptr);
            hal.stream_wait_event(d_dep, dependent ? dependent->cu_stream : nullptr, ev);
            hal.destroy_event(d_dep, ev);
        }
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_get_stream_status(const SP_Device*, SP_Stream, TF_Status* status) { ok(status); }

void se_create_event(const SP_Device* device, SP_Event* event, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        *event = new SP_Event_st{d, kepler::KeplerHAL::instance().create_event(d)};
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_destroy_event(const SP_Device* device, SP_Event event) {
    if (!event) return;
    try {
        if (kepler::KeplerHAL::instance().is_initialized()) {
            kepler::KeplerHAL::instance().destroy_event(event->dev, event->cu_event);
        }
    } catch (...) {}
    delete event;
}

SE_EventStatus se_get_event_status(const SP_Device* device, SP_Event event) {
    if (!event) return SE_EVENT_COMPLETE;
    return kepler::KeplerHAL::instance().query_event_complete(event->dev, event->cu_event)
           ? SE_EVENT_COMPLETE : SE_EVENT_PENDING;
}

void se_record_event(const SP_Device* device, SP_Stream stream, SP_Event event, TF_Status* status) {
    try {
        if (!event) { ok(status); return; }
        int d_st = stream ? stream->dev : dev_id_of(device);
        auto& hal = kepler::KeplerHAL::instance();
        if (d_st != event->dev) {
            hal.synchronize_stream(d_st, stream ? stream->cu_stream : nullptr);
            hal.record_event(event->dev, event->cu_event, nullptr);
        } else {
            hal.record_event(event->dev, event->cu_event, stream ? stream->cu_stream : nullptr);
        }
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_wait_for_event(const SP_Device* const device, SP_Stream stream, SP_Event event, TF_Status* const status) {
    try {
        if (!event) { ok(status); return; }
        int d_st = stream ? stream->dev : dev_id_of(device);
        auto& hal = kepler::KeplerHAL::instance();
        if (d_st != event->dev) {
            hal.synchronize_event(event->dev, event->cu_event);
        } else {
            hal.stream_wait_event(d_st, stream ? stream->cu_stream : nullptr, event->cu_event);
        }
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_create_timer(const SP_Device* device, SP_Timer* timer, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        auto& hal = kepler::KeplerHAL::instance();
        *timer = new SP_Timer_st{d, hal.create_event(d), hal.create_event(d)};
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_destroy_timer(const SP_Device* device, SP_Timer timer) {
    if (!timer) return;
    try {
        auto& hal = kepler::KeplerHAL::instance();
        if (hal.is_initialized()) {
            hal.destroy_event(dev_id_of(device), timer->start);
            hal.destroy_event(dev_id_of(device), timer->stop);
        }
    } catch (...) {}
    delete timer;
}

void se_start_timer(const SP_Device* device, SP_Stream stream, SP_Timer timer, TF_Status* status) {
    try {
        kepler::KeplerHAL::instance().record_event(dev_id_of(device), timer->start,
                                                   stream ? stream->cu_stream : nullptr);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_stop_timer(const SP_Device* device, SP_Stream stream, SP_Timer timer, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        auto& hal = kepler::KeplerHAL::instance();
        hal.record_event(d, timer->stop, stream ? stream->cu_stream : nullptr);
        hal.synchronize_event(d, timer->stop);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

uint64_t se_timer_nanoseconds(SP_Timer timer) {
    if (!timer) return 0;
    float ms = kepler::KeplerHAL::instance().event_elapsed_ms(timer->start, timer->stop);
    return static_cast<uint64_t>(ms > 0.0f ? ms * 1e6f : 0.0f);
}

void se_memcpy_dtoh(const SP_Device* device, SP_Stream stream, void* host_dst,
                    const SP_DeviceMemoryBase* device_src, uint64_t size, TF_Status* status) {
    try {
        if (size > 0) {
            kepler::KeplerHAL::instance().memcpy_dtoh_stream(
                dev_id_of(device), host_dst, ptr_of(device_src), size,
                stream ? stream->cu_stream : nullptr);
        }
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_memcpy_htod(const SP_Device* device, SP_Stream stream, SP_DeviceMemoryBase* device_dst,
                    const void* host_src, uint64_t size, TF_Status* status) {
    try {
        if (size > 0) {
            kepler::KeplerHAL::instance().memcpy_htod_stream(
                dev_id_of(device), ptr_of(device_dst), host_src, size,
                stream ? stream->cu_stream : nullptr);
        }
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_memcpy_dtod(const SP_Device* device, SP_Stream stream, SP_DeviceMemoryBase* device_dst,
                    const SP_DeviceMemoryBase* device_src, uint64_t size, TF_Status* status) {
    try {
        if (size > 0) {
            kepler::KeplerHAL::instance().memcpy_dtod_stream(
                dev_id_of(device), ptr_of(device_dst), ptr_of(device_src), size,
                stream ? stream->cu_stream : nullptr);
        }
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_sync_memcpy_dtoh(const SP_Device* device, void* host_dst,
                         const SP_DeviceMemoryBase* device_src, uint64_t size, TF_Status* status) {
    try {
        if (size > 0) kepler::KeplerHAL::instance().memcpy_dtoh(dev_id_of(device), host_dst, ptr_of(device_src), size, false);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_sync_memcpy_htod(const SP_Device* device, SP_DeviceMemoryBase* device_dst,
                         const void* host_src, uint64_t size, TF_Status* status) {
    try {
        if (size > 0) kepler::KeplerHAL::instance().memcpy_htod(dev_id_of(device), ptr_of(device_dst), host_src, size, false);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_sync_memcpy_dtod(const SP_Device* device, SP_DeviceMemoryBase* device_dst,
                         const SP_DeviceMemoryBase* device_src, uint64_t size, TF_Status* status) {
    try {
        if (size > 0) kepler::KeplerHAL::instance().memcpy_dtod(dev_id_of(device), ptr_of(device_dst), ptr_of(device_src), size, false);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_block_host_for_event(const SP_Device* device, SP_Event event, TF_Status* status) {
    try {
        if (event) kepler::KeplerHAL::instance().synchronize_event(dev_id_of(device), event->cu_event);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_block_host_until_done(const SP_Device* device, SP_Stream stream, TF_Status* status) {
    try {
        kepler::KeplerHAL::instance().synchronize_stream(dev_id_of(device), stream ? stream->cu_stream : nullptr);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_synchronize_all_activity(const SP_Device* device, TF_Status* status) {
    try {
        kepler::KeplerHAL::instance().synchronize(dev_id_of(device));
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_mem_zero(const SP_Device* device, SP_Stream stream, SP_DeviceMemoryBase* location,
                 uint64_t size, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        if (stream) kepler::KeplerHAL::instance().synchronize_stream(d, stream->cu_stream);
        kepler::KeplerHAL::instance().memset_u8(d, ptr_of(location), 0, size);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_memset(const SP_Device* device, SP_Stream stream, SP_DeviceMemoryBase* location,
               uint8_t pattern, uint64_t size, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        if (stream) kepler::KeplerHAL::instance().synchronize_stream(d, stream->cu_stream);
        kepler::KeplerHAL::instance().memset_u8(d, ptr_of(location), pattern, size);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void se_memset32(const SP_Device* device, SP_Stream stream, SP_DeviceMemoryBase* location,
                 uint32_t pattern, uint64_t size, TF_Status* status) {
    try {
        int d = dev_id_of(device);
        if (stream) kepler::KeplerHAL::instance().synchronize_stream(d, stream->cu_stream);
        kepler::KeplerHAL::instance().memset_u32(d, ptr_of(location), pattern, size / 4);
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

TF_Bool se_host_callback(const SP_Device* device, SP_Stream stream,
                         SE_StatusCallbackFn callback_fn, void* callback_arg) {
    TF_Status* st = TF_NewStatus();
    try {
        kepler::KeplerHAL::instance().synchronize_stream(dev_id_of(device), stream ? stream->cu_stream : nullptr);
        ok(st);
    } catch (const std::exception& e) { fail(st, e.what()); }
    if (callback_fn) callback_fn(callback_arg, st);
    TF_DeleteStatus(st);
    return 1;
}

// Platform Functions
void pf_get_device_count(const SP_Platform*, int* device_count, TF_Status* status) {
    try {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) hal.initialize();
        *device_count = hal.device_count();
        ok(status);
    } catch (const std::exception& e) {
        *device_count = 0;
        fail(status, e.what());
    }
}

void pf_create_device(const SP_Platform*, SE_CreateDeviceParams* params, TF_Status* status) {
    try {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) hal.initialize();
        const auto& info = hal.device_info(params->ordinal);
        auto* h = new KeplerDeviceHandle{params->ordinal, info.name + " [" + info.arch.arch_codename + "]", info.pci_bus_str};
        params->device->struct_size = SP_DEVICE_STRUCT_SIZE;
        params->device->ext = nullptr;
        params->device->ordinal = params->ordinal;
        params->device->device_handle = h;
        params->device->hardware_name = h->hw_name.c_str();
        params->device->device_vendor = kDeviceVendor;
        params->device->pci_bus_id = h->pci_bus.c_str();
        ok(status);
    } catch (const std::exception& e) { fail(status, e.what()); }
}

void pf_destroy_device(const SP_Platform*, SP_Device* device) {
    if (device && device->device_handle) {
        delete static_cast<KeplerDeviceHandle*>(device->device_handle);
        device->device_handle = nullptr;
    }
}

int32_t df_get_numa_node(const SP_Device*) { return 0; }
int64_t df_get_memory_bandwidth(const SP_Device* device) {
    const auto& info = kepler::KeplerHAL::instance().device_info(dev_id_of(device));
    return static_cast<int64_t>(info.mem_clock_khz) * 1000LL * 2LL * (info.bus_width_bits / 8);
}
double df_get_gflops(const SP_Device* device) {
    const auto& info = kepler::KeplerHAL::instance().device_info(dev_id_of(device));
    return (double(info.sm_count) * 192.0 * 2.0 * double(info.clock_khz)) / 1e6;
}

void pf_create_device_fns(const SP_Platform*, SE_CreateDeviceFnsParams* params, TF_Status* status) {
    params->device_fns->struct_size = SP_DEVICE_FNS_STRUCT_SIZE;
    params->device_fns->ext = nullptr;
    params->device_fns->get_numa_node = df_get_numa_node;
    params->device_fns->get_memory_bandwidth = df_get_memory_bandwidth;
    params->device_fns->get_gflops = df_get_gflops;
    ok(status);
}
void pf_destroy_device_fns(const SP_Platform*, SP_DeviceFns*) {}

void pf_create_stream_executor(const SP_Platform*, SE_CreateStreamExecutorParams* params, TF_Status* status) {
    auto* se = params->stream_executor;
    se->struct_size = SP_STREAMEXECUTOR_STRUCT_SIZE;
    se->ext = nullptr;
    se->allocate = se_allocate;
    se->deallocate = se_deallocate;
    se->host_memory_allocate = se_host_memory_allocate;
    se->host_memory_deallocate = se_host_memory_deallocate;
    se->unified_memory_allocate = nullptr;
    se->unified_memory_deallocate = nullptr;
    se->get_allocator_stats = se_get_allocator_stats;
    se->device_memory_usage = se_device_memory_usage;
    se->create_stream = se_create_stream;
    se->destroy_stream = se_destroy_stream;
    se->create_stream_dependency = se_create_stream_dependency;
    se->get_stream_status = se_get_stream_status;
    se->create_event = se_create_event;
    se->destroy_event = se_destroy_event;
    se->get_event_status = se_get_event_status;
    se->record_event = se_record_event;
    se->wait_for_event = se_wait_for_event;
    se->create_timer = se_create_timer;
    se->destroy_timer = se_destroy_timer;
    se->start_timer = se_start_timer;
    se->stop_timer = se_stop_timer;
    se->memcpy_dtoh = se_memcpy_dtoh;
    se->memcpy_htod = se_memcpy_htod;
    se->memcpy_dtod = se_memcpy_dtod;
    se->sync_memcpy_dtoh = se_sync_memcpy_dtoh;
    se->sync_memcpy_htod = se_sync_memcpy_htod;
    se->sync_memcpy_dtod = se_sync_memcpy_dtod;
    se->block_host_for_event = se_block_host_for_event;
    se->block_host_until_done = se_block_host_until_done;
    se->synchronize_all_activity = se_synchronize_all_activity;
    se->mem_zero = se_mem_zero;
    se->memset = se_memset;
    se->memset32 = se_memset32;
    se->host_callback = se_host_callback;
    se->create_stream_with_options = se_create_stream_with_options;
    ok(status);
}
void pf_destroy_stream_executor(const SP_Platform*, SP_StreamExecutor*) {}

void pf_create_timer_fns(const SP_Platform*, SP_TimerFns* timer, TF_Status* status) {
    timer->struct_size = SP_TIMER_FNS_STRUCT_SIZE;
    timer->ext = nullptr;
    timer->nanoseconds = se_timer_nanoseconds;
    ok(status);
}
void pf_destroy_timer_fns(const SP_Platform*, SP_TimerFns*) {}
void pf_destroy_platform(SP_Platform*) {}
void pf_destroy_platform_fns(SP_PlatformFns*) {}

// ============================================================================
// 2. Native Zero-Copy C-API OpKernels on /device:KEPLER:*
// ============================================================================
struct MatMulAttrs {
    bool transpose_a = false;
    bool transpose_b = false;
};

void* mm_create(TF_OpKernelConstruction* ctx) {
    auto* a = new MatMulAttrs{};
    TF_Status* st = TF_NewStatus();
    TF_Bool ta = 0, tb = 0;
    TF_OpKernelConstruction_GetAttrBool(ctx, "transpose_a", &ta, st);
    if (TF_GetCode(st) == TF_OK) a->transpose_a = (ta != 0);
    TF_SetStatus(st, TF_OK, "");
    TF_OpKernelConstruction_GetAttrBool(ctx, "transpose_b", &tb, st);
    if (TF_GetCode(st) == TF_OK) a->transpose_b = (tb != 0);
    TF_DeleteStatus(st);
    return a;
}

void mm_delete(void* k) { delete static_cast<MatMulAttrs*>(k); }

void mm_compute(void* kernel, TF_OpKernelContext* ctx) {
    auto* a = static_cast<MatMulAttrs*>(kernel);
    TF_Status* st = TF_NewStatus();
    TF_Tensor *tA = nullptr, *tB = nullptr;
    TF_GetInput(ctx, 0, &tA, st);
    if (TF_GetCode(st) != TF_OK) { TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }
    TF_GetInput(ctx, 1, &tB, st);
    if (TF_GetCode(st) != TF_OK) { TF_DeleteTensor(tA); TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }

    const int64_t a0 = TF_Dim(tA, 0), a1 = TF_Dim(tA, 1);
    const int64_t b0 = TF_Dim(tB, 0), b1 = TF_Dim(tB, 1);
    const int M = static_cast<int>(a->transpose_a ? a1 : a0);
    const int K = static_cast<int>(a->transpose_a ? a0 : a1);
    const int N = static_cast<int>(a->transpose_b ? b0 : b1);
    const int lda = static_cast<int>(a1);
    const int ldb = static_cast<int>(b1);

    int64_t out_dims[2] = { M, N };
    TF_Tensor* tC = TF_AllocateOutput(ctx, 0, TF_FLOAT, out_dims, 2, size_t(M) * N * sizeof(float), st);
    if (TF_GetCode(st) != TF_OK) {
        TF_DeleteTensor(tA); TF_DeleteTensor(tB);
        TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return;
    }

    SP_Stream sp = TF_GetStream(ctx, st);
    const int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
    kepler::CUstream cust = sp ? sp->cu_stream : nullptr;

    try {
        kepler::KeplerBLAS::instance().sgemm(
            dev, a->transpose_a, a->transpose_b, M, N, K,
            1.0f, tensor_ptr(tA), lda, tensor_ptr(tB), ldb,
            0.0f, tensor_ptr(tC), N, kepler::SgemmVariant::Smx64x64Vec, 0, kepler::Activation::None, cust);
        g_tf_native_kernel_calls++;
    } catch (const std::exception& e) {
        fail(st, e.what());
        TF_OpKernelContext_Failure(ctx, st);
    }

    TF_DeleteTensor(tA);
    TF_DeleteTensor(tB);
    TF_DeleteTensor(tC);
    TF_DeleteStatus(st);
}

template <int OP>
void binary_compute(void*, TF_OpKernelContext* ctx) {
    // OP: 0=AddV2, 1=Sub, 2=Mul, 3=RealDiv
    TF_Status* st = TF_NewStatus();
    TF_Tensor *tA = nullptr, *tB = nullptr;
    TF_GetInput(ctx, 0, &tA, st);
    if (TF_GetCode(st) != TF_OK) { TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }
    TF_GetInput(ctx, 1, &tB, st);
    if (TF_GetCode(st) != TF_OK) { TF_DeleteTensor(tA); TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }

    const int64_t nA = TF_TensorElementCount(tA);
    const int64_t nB = TF_TensorElementCount(tB);
    int ndA = TF_NumDims(tA), ndB = TF_NumDims(tB);
    int nd = (ndA >= ndB) ? ndA : ndB;
    std::vector<int64_t> dims(nd, 1), dA(nd, 1), dB(nd, 1);
    for (int i = 0; i < ndA; ++i) dA[nd - ndA + i] = TF_Dim(tA, i);
    for (int i = 0; i < ndB; ++i) dB[nd - ndB + i] = TF_Dim(tB, i);
    size_t n = 1;
    for (int i = 0; i < nd; ++i) {
        dims[i] = (dA[i] >= dB[i]) ? dA[i] : dB[i];
        n *= static_cast<size_t>(dims[i]);
    }

    TF_Tensor* tO = TF_AllocateOutput(ctx, 0, TF_FLOAT, dims.data(), nd, n * sizeof(float), st);
    if (TF_GetCode(st) != TF_OK) {
        TF_DeleteTensor(tA); TF_DeleteTensor(tB);
        TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return;
    }

    SP_Stream sp = TF_GetStream(ctx, st);
    const int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
    kepler::CUstream cust = sp ? sp->cu_stream : nullptr;
    auto& blas = kepler::KeplerBLAS::instance();

    try {
        if (nA == nB && static_cast<size_t>(nA) == n) {
            if constexpr (OP == 0)      blas.add_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO), n, 1.0f, cust);
            else if constexpr (OP == 1) blas.sub_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO), n, cust);
            else if constexpr (OP == 2) blas.mul_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO), n, cust);
            else                        blas.div_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO), n, cust);
        } else if (nB == 1) {
            blas.binary_bcast_2d_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO),
                                     1, static_cast<int>(n), 0, 1, 0, 0, OP, cust);
        } else if (nA == 1) {
            blas.binary_bcast_2d_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO),
                                     1, static_cast<int>(n), 0, 0, 0, 1, OP, cust);
        } else {
            // Collapse into 2D [outer, last_dim] covering row-broadcast [1, C] AND col-broadcast [R, 1] (e.g. moments X - mean!)
            int cols = nd > 0 ? static_cast<int>(dims.back()) : static_cast<int>(n);
            int rows = cols > 0 ? static_cast<int>(n / cols) : 1;
            int a_cols = nd > 0 ? static_cast<int>(dA.back()) : 1;
            int b_cols = nd > 0 ? static_cast<int>(dB.back()) : 1;
            int a_rows = a_cols > 0 ? static_cast<int>(nA / a_cols) : 1;
            int b_rows = b_cols > 0 ? static_cast<int>(nB / b_cols) : 1;
            int sa_c = (a_cols == cols) ? 1 : 0;
            int sb_c = (b_cols == cols) ? 1 : 0;
            int sa_r = (a_rows == rows) ? a_cols : 0;
            int sb_r = (b_rows == rows) ? b_cols : 0;
            blas.binary_bcast_2d_f32(dev, tensor_ptr(tA), tensor_ptr(tB), tensor_ptr(tO),
                                     rows, cols, sa_r, sa_c, sb_r, sb_c, OP, cust);
        }
        g_tf_native_kernel_calls++;
    } catch (const std::exception& e) {
        fail(st, e.what());
        TF_OpKernelContext_Failure(ctx, st);
    }

    TF_DeleteTensor(tA); TF_DeleteTensor(tB); TF_DeleteTensor(tO); TF_DeleteStatus(st);
}

void bias_add_compute(void*, TF_OpKernelContext* ctx) {
    TF_Status* st = TF_NewStatus();
    TF_Tensor *tX = nullptr, *tB = nullptr;
    TF_GetInput(ctx, 0, &tX, st);
    if (TF_GetCode(st) != TF_OK) { TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }
    TF_GetInput(ctx, 1, &tB, st);
    if (TF_GetCode(st) != TF_OK) { TF_DeleteTensor(tX); TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }

    int nd = TF_NumDims(tX);
    std::vector<int64_t> dims(nd);
    for (int i = 0; i < nd; ++i) dims[i] = TF_Dim(tX, i);
    size_t n = static_cast<size_t>(TF_TensorElementCount(tX));
    int cols = static_cast<int>(TF_TensorElementCount(tB));
    int rows = cols > 0 ? static_cast<int>(n / cols) : 0;

    TF_Tensor* tO = TF_AllocateOutput(ctx, 0, TF_FLOAT, dims.data(), nd, n * sizeof(float), st);
    if (TF_GetCode(st) == TF_OK) {
        SP_Stream sp = TF_GetStream(ctx, st);
        int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
        kepler::CUstream cust = sp ? sp->cu_stream : nullptr;
        kepler::KeplerBLAS::instance().add_bias_row_f32(dev, tensor_ptr(tX), tensor_ptr(tB), tensor_ptr(tO), rows, cols, 1.0f, cust);
        g_tf_native_kernel_calls++;
        TF_DeleteTensor(tO);
    } else {
        TF_OpKernelContext_Failure(ctx, st);
    }
    TF_DeleteTensor(tX); TF_DeleteTensor(tB); TF_DeleteStatus(st);
}

template <int ACT>
void unary_compute(void*, TF_OpKernelContext* ctx) {
    // ACT: 0=Relu, 1=Sigmoid, 2=Tanh, 3=Softmax, 4=Identity, 5=ZerosLike
    TF_Status* st = TF_NewStatus();
    TF_Tensor* tX = nullptr;
    TF_GetInput(ctx, 0, &tX, st);
    if (TF_GetCode(st) != TF_OK) { TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }

    int nd = TF_NumDims(tX);
    std::vector<int64_t> dims(nd);
    for (int i = 0; i < nd; ++i) dims[i] = TF_Dim(tX, i);
    size_t n = static_cast<size_t>(TF_TensorElementCount(tX));

    TF_Tensor* tO = TF_AllocateOutput(ctx, 0, TF_FLOAT, dims.data(), nd, n * sizeof(float), st);
    if (TF_GetCode(st) == TF_OK) {
        SP_Stream sp = TF_GetStream(ctx, st);
        int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
        kepler::CUstream cust = sp ? sp->cu_stream : nullptr;
        auto& blas = kepler::KeplerBLAS::instance();
        if constexpr (ACT == 0)      blas.relu_f32(dev, tensor_ptr(tX), tensor_ptr(tO), n, cust);
        else if constexpr (ACT == 1) blas.sigmoid_f32(dev, tensor_ptr(tX), tensor_ptr(tO), n, cust);
        else if constexpr (ACT == 2) blas.tanh_f32(dev, tensor_ptr(tX), tensor_ptr(tO), n, cust);
        else if constexpr (ACT == 3) {
            int cols = nd > 0 ? static_cast<int>(dims.back()) : static_cast<int>(n);
            int rows = cols > 0 ? static_cast<int>(n / cols) : 0;
            blas.softmax_row_f32(dev, tensor_ptr(tX), tensor_ptr(tO), rows, cols, cust);
        } else if constexpr (ACT == 4) {
            kepler::KeplerHAL::instance().memcpy_dtod_stream(dev, tensor_ptr(tO), tensor_ptr(tX), n * sizeof(float), cust);
        } else if constexpr (ACT == 5) {
            blas.fill_f32(dev, tensor_ptr(tO), n, 0.0f, cust);
        }
        g_tf_native_kernel_calls++;
        TF_DeleteTensor(tO);
    } else {
        TF_OpKernelContext_Failure(ctx, st);
    }
    TF_DeleteTensor(tX); TF_DeleteStatus(st);
}

void relu_grad_compute(void*, TF_OpKernelContext* ctx) {
    TF_Status* st = TF_NewStatus();
    TF_Tensor *tG = nullptr, *tX = nullptr;
    TF_GetInput(ctx, 0, &tG, st);
    if (TF_GetCode(st) != TF_OK) { TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }
    TF_GetInput(ctx, 1, &tX, st);
    if (TF_GetCode(st) != TF_OK) { TF_DeleteTensor(tG); TF_OpKernelContext_Failure(ctx, st); TF_DeleteStatus(st); return; }

    int nd = TF_NumDims(tG);
    std::vector<int64_t> dims(nd);
    for (int i = 0; i < nd; ++i) dims[i] = TF_Dim(tG, i);
    size_t n = static_cast<size_t>(TF_TensorElementCount(tG));
    TF_Tensor* tO = TF_AllocateOutput(ctx, 0, TF_FLOAT, dims.data(), nd, n * sizeof(float), st);
    if (TF_GetCode(st) == TF_OK) {
        SP_Stream sp = TF_GetStream(ctx, st);
        int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
        kepler::CUstream cust = sp ? sp->cu_stream : nullptr;
        kepler::KeplerBLAS::instance().relu_backward_f32(dev, tensor_ptr(tG), tensor_ptr(tX), tensor_ptr(tO), n, cust);
        g_tf_native_kernel_calls++;
        TF_DeleteTensor(tO);
    } else {
        TF_OpKernelContext_Failure(ctx, st);
    }
    TF_DeleteTensor(tG); TF_DeleteTensor(tX); TF_DeleteStatus(st);
}

void kepler_var_copy(TF_OpKernelContext* ctx, TF_Tensor* src, TF_Tensor* dst) {
    TF_Status* st = TF_NewStatus();
    SP_Stream sp = TF_GetStream(ctx, st);
    int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
    kepler::CUstream cust = sp ? sp->cu_stream : nullptr;
    size_t nbytes = TF_TensorByteSize(src);
    if (nbytes > 0) {
        kepler::KeplerHAL::instance().memcpy_dtod_stream(dev, tensor_ptr(dst), tensor_ptr(src), nbytes, cust);
    }
    TF_DeleteStatus(st);
}

void kepler_var_update_f32(TF_OpKernelContext* ctx, TF_Tensor* tensor, TF_Tensor* value, int op) {
    TF_Status* st = TF_NewStatus();
    SP_Stream sp = TF_GetStream(ctx, st);
    int dev = sp ? sp->dev : TF_GetDeviceId(ctx);
    kepler::CUstream cust = sp ? sp->cu_stream : nullptr;
    size_t n = static_cast<size_t>(TF_TensorElementCount(tensor));
    size_t nv = static_cast<size_t>(TF_TensorElementCount(value));
    auto& blas = kepler::KeplerBLAS::instance();
    if (n == nv) {
        if (op == 0) blas.add_f32(dev, tensor_ptr(tensor), tensor_ptr(value), tensor_ptr(tensor), n, 1.0f, cust);
        else         blas.sub_f32(dev, tensor_ptr(tensor), tensor_ptr(value), tensor_ptr(tensor), n, cust);
    } else if (nv == 1) {
        blas.binary_bcast_2d_f32(dev, tensor_ptr(tensor), tensor_ptr(value), tensor_ptr(tensor),
                                 1, static_cast<int>(n), 0, 1, 0, 0, op == 0 ? 0 : 1, cust);
    }
    g_tf_native_kernel_calls++;
    TF_DeleteStatus(st);
}

void assign_var_compute(void*, TF_OpKernelContext* ctx) {
    TF_Status* st = TF_NewStatus();
    TF_AssignVariable(ctx, 0, 1, false, kepler_var_copy, st);
    if (TF_GetCode(st) != TF_OK) TF_OpKernelContext_Failure(ctx, st);
    else g_tf_native_kernel_calls++;
    TF_DeleteStatus(st);
}

template <int OP>
void assign_update_var_compute(void*, TF_OpKernelContext* ctx) {
    TF_Status* st = TF_NewStatus();
    TF_AssignUpdateVariable(ctx, 0, 1, OP, 0, kepler_var_copy, kepler_var_update_f32, st);
    if (TF_GetCode(st) != TF_OK) TF_OpKernelContext_Failure(ctx, st);
    TF_DeleteStatus(st);
}

void register_var_f32_kernel(const char* op_name, void (*compute_fn)(void*, TF_OpKernelContext*)) {
    TF_Status* st = TF_NewStatus();
    auto* b = TF_NewKernelBuilder(op_name, kDeviceType, nullptr, compute_fn, nullptr);
    TF_KernelBuilder_TypeConstraint(b, "dtype", TF_FLOAT, st);
    TF_KernelBuilder_HostMemory(b, "resource");
    if (TF_GetCode(st) == TF_OK) TF_RegisterKernelBuilder(op_name, b, st);
    else TF_DeleteKernelBuilder(b);
    TF_DeleteStatus(st);
}

void register_f32_kernel(const char* op_name, const char* type_attr,
                         void* (*create_fn)(TF_OpKernelConstruction*),
                         void (*compute_fn)(void*, TF_OpKernelContext*),
                         void (*delete_fn)(void*)) {
    TF_Status* st = TF_NewStatus();
    auto* b = TF_NewKernelBuilder(op_name, kDeviceType, create_fn, compute_fn, delete_fn);
    if (type_attr) TF_KernelBuilder_TypeConstraint(b, type_attr, TF_FLOAT, st);
    if (TF_GetCode(st) == TF_OK) TF_RegisterKernelBuilder(op_name, b, st);
    else TF_DeleteKernelBuilder(b);
    TF_DeleteStatus(st);
}

} // namespace

extern "C" {

void SE_InitPlugin(SE_PlatformRegistrationParams* params, TF_Status* status) {
    params->major_version = SE_MAJOR;
    params->minor_version = SE_MINOR;
    params->patch_version = SE_PATCH;

    params->platform->struct_size = SP_PLATFORM_STRUCT_SIZE;
    params->platform->ext = nullptr;
    params->platform->name = kPlatformName;
    params->platform->type = kDeviceType;
    params->platform->supports_unified_memory = 0;
    params->platform->use_bfc_allocator = 0;
    params->platform->force_memory_growth = 1;

    params->platform_fns->struct_size = SP_PLATFORM_FNS_STRUCT_SIZE;
    params->platform_fns->ext = nullptr;
    params->platform_fns->get_device_count = pf_get_device_count;
    params->platform_fns->create_device = pf_create_device;
    params->platform_fns->destroy_device = pf_destroy_device;
    params->platform_fns->create_device_fns = pf_create_device_fns;
    params->platform_fns->destroy_device_fns = pf_destroy_device_fns;
    params->platform_fns->create_stream_executor = pf_create_stream_executor;
    params->platform_fns->destroy_stream_executor = pf_destroy_stream_executor;
    params->platform_fns->create_timer_fns = pf_create_timer_fns;
    params->platform_fns->destroy_timer_fns = pf_destroy_timer_fns;

    params->destroy_platform = pf_destroy_platform;
    params->destroy_platform_fns = pf_destroy_platform_fns;
    ok(status);
}

void TF_InitKernel() {
    register_f32_kernel("MatMul",    "T", mm_create, mm_compute, mm_delete);
    register_f32_kernel("AddV2",     "T", nullptr, binary_compute<0>, nullptr);
    register_f32_kernel("Sub",       "T", nullptr, binary_compute<1>, nullptr);
    register_f32_kernel("Mul",       "T", nullptr, binary_compute<2>, nullptr);
    register_f32_kernel("RealDiv",   "T", nullptr, binary_compute<3>, nullptr);
    register_f32_kernel("BiasAdd",   "T", nullptr, bias_add_compute,  nullptr);
    register_f32_kernel("Relu",      "T", nullptr, unary_compute<0>,  nullptr);
    register_f32_kernel("Sigmoid",   "T", nullptr, unary_compute<1>,  nullptr);
    register_f32_kernel("Tanh",      "T", nullptr, unary_compute<2>,  nullptr);
    register_f32_kernel("Softmax",   "T", nullptr, unary_compute<3>,  nullptr);
    register_f32_kernel("Identity",  "T", nullptr, unary_compute<4>,  nullptr);
    register_f32_kernel("ZerosLike", "T", nullptr, unary_compute<5>,  nullptr);
    register_f32_kernel("ReluGrad",  "T", nullptr, relu_grad_compute, nullptr);
    register_var_f32_kernel("AssignVariableOp",    assign_var_compute);
    register_var_f32_kernel("AssignAddVariableOp", assign_update_var_compute<0>);
    register_var_f32_kernel("AssignSubVariableOp", assign_update_var_compute<1>);
}

TF_KEPLER_EXPORT uint64_t kb_tf_plugin_kernel_calls() {
    return g_tf_native_kernel_calls.load();
}

TF_KEPLER_EXPORT void kb_tf_plugin_reset_calls() {
    g_tf_native_kernel_calls.store(0);
}

} // extern "C"
