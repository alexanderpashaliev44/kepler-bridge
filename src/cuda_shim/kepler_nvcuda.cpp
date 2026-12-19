#define KEPLER_SHIM_EXPORT
#include "kepler/cuda_shim.hpp"
#include "kepler/hal.hpp"
#include "kepler/blas.hpp"
#include "kepler/ptx_down.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace {

thread_local int g_cur_dev = 0;
std::mutex g_mod_mu;
std::unordered_map<kbCUmodule, int> g_mod_dev;

int ctx_to_dev(kbCUcontext ctx) {
    auto& hal = kepler::KeplerHAL::instance();
    for (int i = 0; i < hal.device_count(); ++i) {
        if (hal.context(i) == ctx) return i;
    }
    return g_cur_dev;
}

std::string cache_dir() {
    const char* local = std::getenv("LOCALAPPDATA");
    std::filesystem::path p = local ? std::filesystem::path(local) / "KeplerBridge" / "ptx_cache"
                                    : std::filesystem::temp_directory_path() / "KeplerBridge_cache";
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return p.string();
}

} // namespace

extern "C" {

// ============================================================================
// CUDA 12 Driver API Shim (spoofs CUDA 12.4 / sm_80, lowers PTX -> sm_30!)
// ============================================================================
KB_API kbCUresult kb_cuInit(unsigned int) {
    try {
        return kepler::KeplerHAL::instance().initialize() ? 0 : 100;
    } catch (...) { return 999; }
}

KB_API kbCUresult kb_cuDriverGetVersion(int* version) {
    if (!version) return 1;
    *version = 12040; // Report CUDA 12.4 capability to modern apps/runtimes
    return 0;
}

KB_API kbCUresult kb_cuDeviceGetCount(int* count) {
    if (!count) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    *count = hal.device_count();
    return 0;
}

KB_API kbCUresult kb_cuDeviceGet(kbCUdevice* dev, int ordinal) {
    if (!dev) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    if (ordinal < 0 || ordinal >= hal.device_count()) return 101;
    *dev = ordinal;
    return 0;
}

KB_API kbCUresult kb_cuDeviceGetName(char* name, int len, kbCUdevice dev) {
    if (!name || len <= 0) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    std::string nm = "KeplerBridge Virtual Ampere -> " + hal.device_info(dev).name;
    std::strncpy(name, nm.c_str(), static_cast<size_t>(len - 1));
    name[len - 1] = '\0';
    return 0;
}

KB_API kbCUresult kb_cuDeviceGetAttribute(int* pi, int attrib, kbCUdevice dev) {
    if (!pi) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    const auto& info = hal.device_info(dev);
    // Spoof Compute Capability 8.0 for modern CUDA 11/12 framework admission checks
    if (attrib == 75) { *pi = 8; return 0; }
    if (attrib == 76) { *pi = 0; return 0; }
    if (attrib == 16) { *pi = info.sm_count; return 0; }
    if (attrib == 13) { *pi = info.clock_khz; return 0; }
    if (attrib == 36) { *pi = info.mem_clock_khz; return 0; }
    if (attrib == 37) { *pi = info.bus_width_bits; return 0; }
    if (attrib == 12) { *pi = info.regs_per_sm; return 0; }
    if (attrib == 8)  { *pi = info.shared_mem_per_block; return 0; }
    *pi = 0;
    return 0;
}

KB_API kbCUresult kb_cuDeviceTotalMem_v2(size_t* bytes, kbCUdevice dev) {
    if (!bytes) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    *bytes = hal.device_info(dev).total_vram_bytes;
    return 0;
}

KB_API kbCUresult kb_cuCtxCreate_v2(kbCUcontext* pctx, unsigned int, kbCUdevice dev) {
    if (!pctx) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    g_cur_dev = dev;
    hal.set_device(dev);
    *pctx = hal.context(dev);
    return 0;
}

KB_API kbCUresult kb_cuCtxSetCurrent(kbCUcontext ctx) {
    g_cur_dev = ctx_to_dev(ctx);
    kepler::KeplerHAL::instance().set_device(g_cur_dev);
    return 0;
}

KB_API kbCUresult kb_cuCtxSynchronize(void) {
    kepler::KeplerHAL::instance().synchronize(g_cur_dev);
    return 0;
}

KB_API kbCUresult kb_cuMemAlloc_v2(kbCUdeviceptr* dptr, size_t bytes) {
    if (!dptr) return 1;
    try {
        *dptr = kepler::KeplerHAL::instance().alloc(g_cur_dev, bytes);
        return 0;
    } catch (...) { return 2; }
}

KB_API kbCUresult kb_cuMemFree_v2(kbCUdeviceptr dptr) {
    kepler::KeplerHAL::instance().free(g_cur_dev, dptr);
    return 0;
}

KB_API kbCUresult kb_cuMemcpyHtoD_v2(kbCUdeviceptr dst, const void* src, size_t bytes) {
    try {
        kepler::KeplerHAL::instance().memcpy_htod(g_cur_dev, dst, src, bytes);
        return 0;
    } catch (...) { return 1; }
}

KB_API kbCUresult kb_cuMemcpyDtoH_v2(void* dst, kbCUdeviceptr src, size_t bytes) {
    try {
        kepler::KeplerHAL::instance().memcpy_dtoh(g_cur_dev, dst, src, bytes);
        return 0;
    } catch (...) { return 1; }
}

KB_API kbCUresult kb_cuMemcpyPeer(kbCUdeviceptr dst, kbCUcontext dstCtx,
                                  kbCUdeviceptr src, kbCUcontext srcCtx, size_t bytes) {
    try {
        kepler::KeplerHAL::instance().memcpy_peer(ctx_to_dev(dstCtx), dst, ctx_to_dev(srcCtx), src, bytes);
        return 0;
    } catch (...) { return 1; }
}

KB_API kbCUresult kb_cuModuleLoadDataEx(kbCUmodule* mod, const void* image,
                                        unsigned int, int*, void**) {
    if (!mod || !image) return 1;
    try {
        auto& hal = kepler::KeplerHAL::instance();
        if (!hal.is_initialized()) hal.initialize();
        const auto& arch = hal.device_info(g_cur_dev).arch;

        int lz4_cnt = 0;
        auto ptx_list = kepler::PtxDowngrader::extract_ptx_from_fatbin(image, 16 * 1024 * 1024, &lz4_cnt);
        if (ptx_list.empty()) return 209; // CUDA_ERROR_NO_BINARY_FOR_GPU (SASS-only fatbin)

        const std::string& raw_ptx = ptx_list[0];
        std::string key = kepler::PtxDowngrader::hash_source(raw_ptx);
        std::string ext = ".sm" + std::to_string(arch.sm_arch) + ".ptx";
        std::filesystem::path cached = std::filesystem::path(cache_dir()) / (key + ext);

        std::string lowered_ptx;
        if (std::filesystem::exists(cached)) {
            std::ifstream ifs(cached);
            lowered_ptx.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        } else {
            kepler::PtxLoweringOptions opts{};
            opts.target_sm = arch.sm_arch;
            opts.target_version = "5.0";
            auto lr = kepler::PtxDowngrader::lower(raw_ptx, opts);
            lowered_ptx = std::move(lr.ptx_sm30);
            std::ofstream ofs(cached);
            ofs << lowered_ptx;
        }

        std::string err;
        kepler::CUmodule m = hal.load_ptx(g_cur_dev, lowered_ptx, &err);
        {
            std::lock_guard<std::mutex> lk(g_mod_mu);
            g_mod_dev[m] = g_cur_dev;
        }
        *mod = m;
        return 0;
    } catch (...) { return 218; /* CUDA_ERROR_INVALID_PTX */ }
}

KB_API kbCUresult kb_cuFuncSetAttribute(kbCUfunction, int, int) {
    // Emulated CUDA 9.0+ dynamic shared memory / carveout hint on Kepler (no-op success)
    return 0;
}

KB_API kbCUresult kb_cuModuleUnload(kbCUmodule mod) {
    int d = g_cur_dev;
    {
        std::lock_guard<std::mutex> lk(g_mod_mu);
        auto it = g_mod_dev.find(mod);
        if (it != g_mod_dev.end()) { d = it->second; g_mod_dev.erase(it); }
    }
    kepler::KeplerHAL::instance().unload_module(d, mod);
    return 0;
}

KB_API kbCUresult kb_cuModuleGetFunction(kbCUfunction* hfunc, kbCUmodule mod, const char* name) {
    if (!hfunc || !mod || !name) return 1;
    try {
        *hfunc = kepler::KeplerHAL::instance().get_function(mod, name);
        return 0;
    } catch (...) { return 500; }
}

KB_API kbCUresult kb_cuLaunchKernel(kbCUfunction f,
                                    unsigned int gx, unsigned int gy, unsigned int gz,
                                    unsigned int bx, unsigned int by, unsigned int bz,
                                    unsigned int sharedMemBytes, kbCUstream,
                                    void** kernelParams, void**) {
    try {
        kepler::KeplerHAL::instance().launch_kernel(g_cur_dev, f, gx, gy, gz, bx, by, bz, sharedMemBytes, kernelParams);
        return 0;
    } catch (...) { return 700; }
}

// ============================================================================
// High-Level C API for TensorFlow 2.x / Keras 3 / Python ctypes Bridge
// ============================================================================
KB_API int kb_init(void) { return kepler::KeplerHAL::instance().initialize() ? 1 : 0; }
KB_API int kb_device_count(void) { return kepler::KeplerHAL::instance().device_count(); }
KB_API int kb_device_temp_c(int dev) { return kepler::KeplerHAL::instance().read_temp_c(dev); }
KB_API size_t kb_device_total_vram(int dev) { return kepler::KeplerHAL::instance().device_info(dev).total_vram_bytes; }
KB_API size_t kb_allocator_active_bytes(int dev) { return kepler::KeplerHAL::instance().allocator_stats(dev).active_bytes; }
KB_API uint64_t kb_alloc(int dev, size_t bytes) { return kepler::KeplerHAL::instance().alloc(dev, bytes); }
KB_API void kb_free(int dev, uint64_t ptr) { kepler::KeplerHAL::instance().free(dev, ptr); }
KB_API void kb_htod(int dev, uint64_t dst, const void* src, size_t bytes) { kepler::KeplerHAL::instance().memcpy_htod(dev, dst, src, bytes); }
KB_API void kb_dtoh(int dev, void* dst, uint64_t src, size_t bytes) { kepler::KeplerHAL::instance().memcpy_dtoh(dev, dst, src, bytes); }
KB_API void kb_peer_copy(int dst_dev, uint64_t dst, int src_dev, uint64_t src, size_t bytes) {
    kepler::KeplerHAL::instance().memcpy_peer(dst_dev, dst, src_dev, src, bytes);
}
KB_API void kb_sync(int dev) { kepler::KeplerHAL::instance().synchronize(dev); }

KB_API void kb_sgemm(int dev, int trans_a, int trans_b, int M, int N, int K,
                     float alpha, uint64_t A, int lda, uint64_t B, int ldb,
                     float beta, uint64_t C, int ldc, int variant, uint64_t bias, int act) {
    kepler::KeplerBLAS::instance().sgemm(dev, trans_a != 0, trans_b != 0, M, N, K,
        alpha, A, lda, B, ldb, beta, C, ldc,
        static_cast<kepler::SgemmVariant>(variant), bias, static_cast<kepler::Activation>(act));
}

KB_API void kb_sgemm_dual_host(int M, int N, int K, const float* hA, const float* hB, float* hC, int variant) {
    kepler::KeplerBLAS::instance().sgemm_dual_gpu_host(M, N, K, hA, hB, hC, static_cast<kepler::SgemmVariant>(variant));
}

KB_API void kb_softmax_row(int dev, uint64_t x, uint64_t out, int rows, int cols) {
    kepler::KeplerBLAS::instance().softmax_row_f32(dev, x, out, rows, cols);
}
KB_API void kb_layernorm_row(int dev, uint64_t x, uint64_t w, uint64_t b, uint64_t out, int rows, int cols, float eps) {
    kepler::KeplerBLAS::instance().layernorm_row_f32(dev, x, w, b, out, 0, 0, rows, cols, eps);
}
KB_API void kb_rmsnorm_row(int dev, uint64_t x, uint64_t w, uint64_t out, int rows, int cols, float eps) {
    kepler::KeplerBLAS::instance().rmsnorm_row_f32(dev, x, w, out, rows, cols, eps);
}
KB_API void kb_gelu(int dev, uint64_t x, uint64_t out, size_t n) { kepler::KeplerBLAS::instance().gelu_f32(dev, x, out, n); }
KB_API void kb_relu(int dev, uint64_t x, uint64_t out, size_t n) { kepler::KeplerBLAS::instance().relu_f32(dev, x, out, n); }
KB_API void kb_silu(int dev, uint64_t x, uint64_t out, size_t n) { kepler::KeplerBLAS::instance().silu_f32(dev, x, out, n); }
KB_API void kb_add(int dev, uint64_t a, uint64_t b, uint64_t out, size_t n, float alpha) {
    kepler::KeplerBLAS::instance().add_f32(dev, a, b, out, n, alpha);
}
KB_API void kb_im2col(int dev, uint64_t im, int C, int H, int W, int kH, int kW, int padH, int padW, int sH, int sW, uint64_t col) {
    kepler::KeplerBLAS::instance().im2col_2d_f32(dev, im, C, H, W, kH, kW, padH, padW, sH, sW, col);
}
KB_API void kb_unpack_f16(int dev, uint64_t src, uint64_t dst, size_t n) { kepler::KeplerBLAS::instance().unpack_f16_to_f32(dev, src, dst, n); }
KB_API void kb_pack_f16(int dev, uint64_t src, uint64_t dst, size_t n) { kepler::KeplerBLAS::instance().pack_f32_to_f16(dev, src, dst, n); }
KB_API void kb_unpack_bf16(int dev, uint64_t src, uint64_t dst, size_t n) { kepler::KeplerBLAS::instance().unpack_bf16_to_f32(dev, src, dst, n); }
KB_API void kb_pack_bf16(int dev, uint64_t src, uint64_t dst, size_t n) { kepler::KeplerBLAS::instance().pack_f32_to_bf16(dev, src, dst, n); }
KB_API void kb_adamw_step(int dev, uint64_t p, uint64_t g, uint64_t m, uint64_t v,
                          size_t n, float lr, float b1, float b2, float eps, float wd, int step) {
    kepler::KeplerBLAS::instance().adamw_step_f32(dev, p, g, m, v, n, lr, b1, b2, eps, wd, step);
}

} // extern "C"
