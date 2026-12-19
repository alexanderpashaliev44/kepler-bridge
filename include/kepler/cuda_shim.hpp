#pragma once

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#  ifdef KEPLER_SHIM_EXPORT
#    define KB_API __declspec(dllexport)
#  else
#    define KB_API __declspec(dllimport)
#  endif
#else
#  define KB_API
#endif

extern "C" {

// ============================================================================
// ZLUDA-Style Drop-In CUDA 12 Driver + cuBLAS Shim C ABI
// Reports CUDA 12.4 (12040) + Compute Capability 8.0 while transparently
// lowering PTX 7.x/8.x -> PTX 6.0 (sm_30) and routing cuBLAS GEMMs (FP32/FP16/BF16)
// directly into KeplerBridge's hand-tuned <=63-reg GK104 SMX SGEMM!
// ============================================================================

using kbCUresult    = int;
using kbCUdevice    = int;
using kbCUdeviceptr = uint64_t;
using kbCUcontext   = void*;
using kbCUmodule    = void*;
using kbCUfunction  = void*;
using kbCUstream    = void*;

// CUDA Driver API Shim
KB_API kbCUresult kb_cuInit(unsigned int flags);
KB_API kbCUresult kb_cuDriverGetVersion(int* version);
KB_API kbCUresult kb_cuDeviceGetCount(int* count);
KB_API kbCUresult kb_cuDeviceGet(kbCUdevice* dev, int ordinal);
KB_API kbCUresult kb_cuDeviceGetName(char* name, int len, kbCUdevice dev);
KB_API kbCUresult kb_cuDeviceGetAttribute(int* pi, int attrib, kbCUdevice dev);
KB_API kbCUresult kb_cuDeviceTotalMem_v2(size_t* bytes, kbCUdevice dev);
KB_API kbCUresult kb_cuCtxCreate_v2(kbCUcontext* pctx, unsigned int flags, kbCUdevice dev);
KB_API kbCUresult kb_cuCtxSetCurrent(kbCUcontext ctx);
KB_API kbCUresult kb_cuCtxSynchronize(void);
KB_API kbCUresult kb_cuMemAlloc_v2(kbCUdeviceptr* dptr, size_t bytes);
KB_API kbCUresult kb_cuMemFree_v2(kbCUdeviceptr dptr);
KB_API kbCUresult kb_cuMemcpyHtoD_v2(kbCUdeviceptr dst, const void* src, size_t bytes);
KB_API kbCUresult kb_cuMemcpyDtoH_v2(void* dst, kbCUdeviceptr src, size_t bytes);
KB_API kbCUresult kb_cuMemcpyPeer(kbCUdeviceptr dst, kbCUcontext dstCtx, kbCUdeviceptr src, kbCUcontext srcCtx, size_t bytes);
KB_API kbCUresult kb_cuModuleLoadDataEx(kbCUmodule* mod, const void* image, unsigned int numOpts, int* opts, void** optVals);
KB_API kbCUresult kb_cuModuleUnload(kbCUmodule mod);
KB_API kbCUresult kb_cuModuleGetFunction(kbCUfunction* hfunc, kbCUmodule mod, const char* name);
KB_API kbCUresult kb_cuFuncSetAttribute(kbCUfunction hfunc, int attrib, int value);
KB_API kbCUresult kb_cuLaunchKernel(kbCUfunction f,
                                    unsigned int gx, unsigned int gy, unsigned int gz,
                                    unsigned int bx, unsigned int by, unsigned int bz,
                                    unsigned int sharedMemBytes, kbCUstream stream,
                                    void** kernelParams, void** extra);

// cuBLAS Shim (column-major cuBLAS semantics mapped cleanly to row-major KeplerBLAS!)
// cublasOperation_t: 0 = N, 1 = T
// cudaDataType_t:    0 = R_32F, 2 = R_16F, 14 = R_16BF
using kbCublasHandle = void*;
KB_API int kb_cublasCreate_v2(kbCublasHandle* handle);
KB_API int kb_cublasDestroy_v2(kbCublasHandle handle);
KB_API int kb_cublasSgemm_v2(kbCublasHandle handle, int transa, int transb,
                             int m, int n, int k,
                             const float* alpha,
                             const float* A, int lda,
                             const float* B, int ldb,
                             const float* beta,
                             float* C, int ldc);
KB_API int kb_cublasGemmEx(kbCublasHandle handle, int transa, int transb,
                            int m, int n, int k,
                            const void* alpha,
                            const void* A, int Atype, int lda,
                            const void* B, int Btype, int ldb,
                            const void* beta,
                            void* C, int Ctype, int ldc,
                            int computeType, int algo);

// High-level C API for TensorFlow 2.x / Keras 3 / Python ctypes direct GPU dispatch
KB_API int    kb_init(void);
KB_API int    kb_device_count(void);
KB_API int    kb_device_temp_c(int dev);
KB_API size_t kb_device_total_vram(int dev);
KB_API size_t kb_allocator_active_bytes(int dev);
KB_API uint64_t kb_alloc(int dev, size_t bytes);
KB_API void   kb_free(int dev, uint64_t ptr);
KB_API void   kb_htod(int dev, uint64_t dst, const void* src, size_t bytes);
KB_API void   kb_dtoh(int dev, void* dst, uint64_t src, size_t bytes);
KB_API void   kb_peer_copy(int dst_dev, uint64_t dst, int src_dev, uint64_t src, size_t bytes);
KB_API void   kb_sync(int dev);
KB_API void   kb_sgemm(int dev, int trans_a, int trans_b, int M, int N, int K,
                       float alpha, uint64_t A, int lda, uint64_t B, int ldb,
                       float beta, uint64_t C, int ldc, int variant, uint64_t bias, int act);
KB_API void   kb_sgemm_dual_host(int M, int N, int K, const float* hA, const float* hB, float* hC, int variant);
KB_API void   kb_softmax_row(int dev, uint64_t x, uint64_t out, int rows, int cols);
KB_API void   kb_layernorm_row(int dev, uint64_t x, uint64_t w, uint64_t b, uint64_t out, int rows, int cols, float eps);
KB_API void   kb_rmsnorm_row(int dev, uint64_t x, uint64_t w, uint64_t out, int rows, int cols, float eps);
KB_API void   kb_gelu(int dev, uint64_t x, uint64_t out, size_t n);
KB_API void   kb_relu(int dev, uint64_t x, uint64_t out, size_t n);
KB_API void   kb_silu(int dev, uint64_t x, uint64_t out, size_t n);
KB_API void   kb_add(int dev, uint64_t a, uint64_t b, uint64_t out, size_t n, float alpha);
KB_API void   kb_im2col(int dev, uint64_t im, int C, int H, int W, int kH, int kW, int padH, int padW, int sH, int sW, uint64_t col);
KB_API void   kb_unpack_f16(int dev, uint64_t src, uint64_t dst, size_t n);
KB_API void   kb_pack_f16(int dev, uint64_t src, uint64_t dst, size_t n);
KB_API void   kb_unpack_bf16(int dev, uint64_t src, uint64_t dst, size_t n);
KB_API void   kb_pack_bf16(int dev, uint64_t src, uint64_t dst, size_t n);
KB_API void   kb_adamw_step(int dev, uint64_t p, uint64_t g, uint64_t m, uint64_t v,
                            size_t n, float lr, float b1, float b2, float eps, float wd, int step);

} // extern "C"
