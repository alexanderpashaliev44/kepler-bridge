#include "kepler/hal.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cstring>

namespace kepler {

#ifdef _WIN32
namespace {
struct NvThermalSensor {
    int controller;
    int defaultMinTemp;
    int defaultMaxTemp;
    int currentTemp;
    int target;
};

struct NvThermalSettings {
    uint32_t version;
    uint32_t count;
    NvThermalSensor sensor[3];
};

using FnQueryInterface    = void*(__cdecl*)(uint32_t);
using FnNvInit            = int(__cdecl*)();
using FnEnumPhysicalGPUs  = int(__cdecl*)(void**, uint32_t*);
using FnGetThermal        = int(__cdecl*)(void*, uint32_t, void*);
using FnGetBusId          = int(__cdecl*)(void*, uint32_t*);
} // namespace

NvApiTelemetry::NvApiTelemetry() {
    for (int i = 0; i < 64; ++i) bus_ids_[i] = -1;
    HMODULE dll = LoadLibraryA("nvapi64.dll");
    if (!dll) return;
    auto qi = reinterpret_cast<FnQueryInterface>(GetProcAddress(dll, "nvapi_QueryInterface"));
    if (!qi) return;

    auto init = reinterpret_cast<FnNvInit>(qi(0x0150E828));
    auto enum_gpus = reinterpret_cast<FnEnumPhysicalGPUs>(qi(0xE5AC921F));
    auto get_bus = reinterpret_cast<FnGetBusId>(qi(0x1BE0B8E5));
    get_thermal_fn_ = qi(0xE3640A56);
    if (!init || !enum_gpus || !get_thermal_fn_) return;

    if (init() != 0) return;
    uint32_t cnt = 0;
    if (enum_gpus(handles_, &cnt) != 0) return;
    gpu_count_ = static_cast<int>(cnt);
    if (get_bus) {
        for (int i = 0; i < gpu_count_; ++i) {
            uint32_t b = 0;
            if (get_bus(handles_[i], &b) == 0) bus_ids_[i] = static_cast<int>(b);
        }
    }
    initialized_ = (gpu_count_ > 0);
}

int NvApiTelemetry::read_temp_c(int gpu_index) const {
    if (!initialized_ || gpu_index < 0 || gpu_index >= gpu_count_) return -1;
    auto fn = reinterpret_cast<FnGetThermal>(get_thermal_fn_);
    NvThermalSettings ts{};
    ts.version = static_cast<uint32_t>(sizeof(NvThermalSettings)) | (2u << 16);
    if (fn(handles_[gpu_index], 15u, &ts) == 0 && ts.count > 0) {
        return ts.sensor[0].currentTemp;
    }
    return -1;
}

#else
// Linux NVML thermal telemetry via dynamic libnvidia-ml.so.1
namespace {
struct NvmlPciInfo {
    char busIdLegacy[16];
    uint32_t domain;
    uint32_t bus;
    uint32_t device;
    uint32_t pciDeviceId;
    uint32_t pciSubSystemId;
    char busId[32];
};
using FnNvmlInit         = int(*)();
using FnNvmlGetCount     = int(*)(unsigned int*);
using FnNvmlGetHandle    = int(*)(unsigned int, void**);
using FnNvmlGetPci       = int(*)(void*, NvmlPciInfo*);
using FnNvmlGetTemp      = int(*)(void*, unsigned int, unsigned int*);
} // namespace

NvApiTelemetry::NvApiTelemetry() {
    for (int i = 0; i < 64; ++i) bus_ids_[i] = -1;
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;
    auto init   = reinterpret_cast<FnNvmlInit>(dlsym(lib, "nvmlInit_v2"));
    auto count  = reinterpret_cast<FnNvmlGetCount>(dlsym(lib, "nvmlDeviceGetCount_v2"));
    auto handle = reinterpret_cast<FnNvmlGetHandle>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto getpci = reinterpret_cast<FnNvmlGetPci>(dlsym(lib, "nvmlDeviceGetPciInfo_v3"));
    get_thermal_fn_ = dlsym(lib, "nvmlDeviceGetTemperature");
    if (!init || !count || !handle || !get_thermal_fn_) return;
    if (init() != 0) return;
    unsigned int cnt = 0;
    if (count(&cnt) != 0 || cnt == 0) return;
    gpu_count_ = static_cast<int>(cnt > 64 ? 64 : cnt);
    for (int i = 0; i < gpu_count_; ++i) {
        if (handle(static_cast<unsigned int>(i), &handles_[i]) == 0 && getpci) {
            NvmlPciInfo pci{};
            if (getpci(handles_[i], &pci) == 0) bus_ids_[i] = static_cast<int>(pci.bus);
        }
    }
    initialized_ = true;
}

int NvApiTelemetry::read_temp_c(int gpu_index) const {
    if (!initialized_ || gpu_index < 0 || gpu_index >= gpu_count_ || !handles_[gpu_index]) return -1;
    auto fn = reinterpret_cast<FnNvmlGetTemp>(get_thermal_fn_);
    unsigned int temp = 0;
    if (fn(handles_[gpu_index], 0u /* NVML_TEMPERATURE_GPU */, &temp) == 0) {
        return static_cast<int>(temp);
    }
    return -1;
}
#endif

int NvApiTelemetry::read_temp_by_bus_id(int pci_bus_id, int fallback_index) const {
    if (!initialized_) return -1;
    if (pci_bus_id >= 0) {
        for (int i = 0; i < gpu_count_; ++i) {
            if (bus_ids_[i] == pci_bus_id) return read_temp_c(i);
        }
    }
    return read_temp_c(fallback_index);
}

} // namespace kepler
