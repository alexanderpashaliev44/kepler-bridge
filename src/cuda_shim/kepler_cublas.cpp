#define KEPLER_SHIM_EXPORT
#include "kepler/cuda_shim.hpp"
#include "kepler/hal.hpp"
#include "kepler/blas.hpp"

#include <cstdint>

namespace {
struct CublasContext {
    int dev = 0;
};

constexpr int CUDA_R_32F  = 0;
constexpr int CUDA_R_16F  = 2;
constexpr int CUDA_R_16BF = 14;
} // namespace

extern "C" {

KB_API int kb_cublasCreate_v2(kbCublasHandle* handle) {
    if (!handle) return 1;
    auto& hal = kepler::KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    *handle = new CublasContext{0};
    return 0;
}

KB_API int kb_cublasDestroy_v2(kbCublasHandle handle) {
    delete static_cast<CublasContext*>(handle);
    return 0;
}

// Column-major C(m, n) = alpha * op(A) * op(B) + beta * C
// Identity: col-major(C) = row-major(C^T) = alpha * op(B)^T * op(A)^T + beta * C^T
KB_API int kb_cublasSgemm_v2(kbCublasHandle handle, int transa, int transb,
                             int m, int n, int k,
                             const float* alpha,
                             const float* A, int lda,
                             const float* B, int ldb,
                             const float* beta,
                             float* C, int ldc) {
    if (!handle || !alpha || !beta) return 1;
    int dev = static_cast<CublasContext*>(handle)->dev;
    kepler::KeplerBLAS::instance().sgemm(
        dev,
        transb != 0, transa != 0,
        n, m, k,
        *alpha,
        reinterpret_cast<kepler::CUdeviceptr>(B), ldb,
        reinterpret_cast<kepler::CUdeviceptr>(A), lda,
        *beta,
        reinterpret_cast<kepler::CUdeviceptr>(C), ldc,
        kepler::SgemmVariant::Smx64x64Vec);
    return 0;
}

// Transparent Tensor-Core / Mixed-Precision GemmEx Interception!
// Accepts FP16 (CUDA_R_16F), BF16 (CUDA_R_16BF), or FP32 (CUDA_R_32F),
// unpacks on-device to FP32, runs GK104 SMX64 SGEMM, and packs C back if needed!
KB_API int kb_cublasGemmEx(kbCublasHandle handle, int transa, int transb,
                            int m, int n, int k,
                            const void* alpha,
                            const void* A, int Atype, int lda,
                            const void* B, int Btype, int ldb,
                            const void* beta,
                            void* C, int Ctype, int ldc,
                            int, int) {
    if (!handle || !alpha || !beta) return 1;
    int dev = static_cast<CublasContext*>(handle)->dev;
    auto& hal = kepler::KeplerHAL::instance();
    auto& blas = kepler::KeplerBLAS::instance();

    float a_val = *static_cast<const float*>(alpha);
    float b_val = *static_cast<const float*>(beta);

    kepler::CUdeviceptr dA = reinterpret_cast<kepler::CUdeviceptr>(A);
    kepler::CUdeviceptr dB = reinterpret_cast<kepler::CUdeviceptr>(B);
    kepler::CUdeviceptr dC = reinterpret_cast<kepler::CUdeviceptr>(C);

    kepler::CUdeviceptr tmpA = 0, tmpB = 0, tmpC = 0;
    size_t nA = size_t(lda) * (transa ? m : k);
    size_t nB = size_t(ldb) * (transb ? k : n);
    size_t nC = size_t(ldc) * n;

    if (Atype == CUDA_R_16F || Atype == CUDA_R_16BF) {
        tmpA = hal.alloc(dev, nA * 4);
        if (Atype == CUDA_R_16F) blas.unpack_f16_to_f32(dev, dA, tmpA, nA);
        else blas.unpack_bf16_to_f32(dev, dA, tmpA, nA);
        dA = tmpA;
    }
    if (Btype == CUDA_R_16F || Btype == CUDA_R_16BF) {
        tmpB = hal.alloc(dev, nB * 4);
        if (Btype == CUDA_R_16F) blas.unpack_f16_to_f32(dev, dB, tmpB, nB);
        else blas.unpack_bf16_to_f32(dev, dB, tmpB, nB);
        dB = tmpB;
    }
    if (Ctype == CUDA_R_16F || Ctype == CUDA_R_16BF) {
        tmpC = hal.alloc(dev, nC * 4);
        if (b_val != 0.0f) {
            if (Ctype == CUDA_R_16F) blas.unpack_f16_to_f32(dev, dC, tmpC, nC);
            else blas.unpack_bf16_to_f32(dev, dC, tmpC, nC);
        }
        dC = tmpC;
    }

    blas.sgemm(dev, transb != 0, transa != 0, n, m, k,
               a_val, dB, ldb, dA, lda, b_val, dC, ldc,
               kepler::SgemmVariant::Smx64x64Vec);

    if (tmpC) {
        if (Ctype == CUDA_R_16F) blas.pack_f32_to_f16(dev, tmpC, reinterpret_cast<kepler::CUdeviceptr>(C), nC);
        else blas.pack_f32_to_bf16(dev, tmpC, reinterpret_cast<kepler::CUdeviceptr>(C), nC);
        hal.free(dev, tmpC);
    }
    if (tmpA) hal.free(dev, tmpA);
    if (tmpB) hal.free(dev, tmpB);
    return 0;
}

} // extern "C"
