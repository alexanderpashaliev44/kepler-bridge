#pragma once

#include "kepler/hal.hpp"
#include <cstdint>
#include <string>

namespace kepler {

enum class SgemmVariant : int {
    Naive       = 0,  // Unoptimized baseline (for Roofline comparison)
    Tiled16     = 1,  // 16x16 shared-memory tiled
    Smx64x64    = 2,  // Coalesced GK104 64x64x16 2D register-blocked (4x4/thread, <=49 regs)
    Smx64x64Vec = 3,  // Vectorized float4 + double-buffered SMEM-prefetch 64x64x16 (0 spills, 4 blks/SMX; ld.global.nc on sm_35/37!)
};

enum class Activation : int {
    None = 0,
    ReLU = 1,
    GELU = 2,
    SiLU = 3,
};

// High-performance universal Kepler (sm_30/sm_32/sm_35/sm_37) PTX BLAS & DL primitives
class KeplerBLAS {
public:
    static KeplerBLAS& instance();

    void ensure_compiled(int dev);

    // Row-major C[M,N] = alpha * op(A) @ op(B) + beta * C (+ optional fused bias & activation)
    void sgemm(int dev,
               bool trans_a, bool trans_b,
               int M, int N, int K,
               float alpha, CUdeviceptr A, int lda,
               CUdeviceptr B, int ldb,
               float beta, CUdeviceptr C, int ldc,
               SgemmVariant variant = SgemmVariant::Smx64x64Vec,
               CUdeviceptr bias = 0,
               Activation act = Activation::None,
               CUstream stream = nullptr);

    // Dual-GPU Split-M distributed SGEMM across 2 Kepler dies concurrently!
    void sgemm_dual_gpu_host(int M, int N, int K,
                             const float* hA, const float* hB, float* hC,
                             SgemmVariant variant = SgemmVariant::Smx64x64Vec);

    // Elementwise, Broadcast, Fill & Activation kernels (Forward & Backward)
    void fill_f32(int dev, CUdeviceptr out, size_t n, float val, CUstream stream = nullptr);
    void add_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, float alpha = 1.0f, CUstream stream = nullptr);
    void add_scalar_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, float s, CUstream stream = nullptr);
    void sub_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void mul_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void div_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void scale_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, float s, CUstream stream = nullptr);
    void square_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void add_bias_row_f32(int dev, CUdeviceptr x, CUdeviceptr bias, CUdeviceptr out, int rows, int cols, float alpha = 1.0f, CUstream stream = nullptr);
    void mul_bias_row_f32(int dev, CUdeviceptr x, CUdeviceptr vec, CUdeviceptr out, int rows, int cols, CUstream stream = nullptr);
    void add_bias_nchw_f32(int dev, CUdeviceptr x, CUdeviceptr bias, CUdeviceptr out, int N, int C, int HW, CUstream stream = nullptr);
    void binary_bcast_2d_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out,
                             int rows, int cols, int sa_r, int sa_c, int sb_r, int sb_c,
                             int op, CUstream stream = nullptr);
    void relu_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void relu_backward_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr grad_in, size_t n, CUstream stream = nullptr);
    void gelu_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void gelu_backward_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr grad_in, size_t n, CUstream stream = nullptr);
    void silu_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void silu_backward_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr grad_in, size_t n, CUstream stream = nullptr);
    void tanh_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void sigmoid_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void exp_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void log_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void sqrt_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void rsqrt_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void sin_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void cos_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void neg_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void abs_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream = nullptr);

    // Transformer / LLM Lookup, Masking & Greedy Decode kernels
    void embedding_i64_f32(int dev, CUdeviceptr weight, CUdeviceptr indices_i64, CUdeviceptr out,
                           int num_indices, int embed_dim, int vocab_size, CUstream stream = nullptr);
    void embedding_i32_f32(int dev, CUdeviceptr weight, CUdeviceptr indices_i32, CUdeviceptr out,
                           int num_indices, int embed_dim, int vocab_size, CUstream stream = nullptr);
    void masked_fill_u8_f32(int dev, CUdeviceptr inout, CUdeviceptr mask_u8, size_t n, float val, CUstream stream = nullptr);
    void where_u8_f32(int dev, CUdeviceptr cond_u8, CUdeviceptr x, CUdeviceptr y, CUdeviceptr out, size_t n, CUstream stream = nullptr);
    void argmax_row_f32(int dev, CUdeviceptr x, CUdeviceptr out_i64, int rows, int cols, CUstream stream = nullptr);

    // Reduction & Normalization kernels (Kepler warp-shuffle shfl.bfly accelerated, Forward + Backward!)
    void sum_all_f32(int dev, CUdeviceptr x, CUdeviceptr out_scalar, size_t n, float scale = 1.0f, CUstream stream = nullptr);
    void sum_dim0_f32(int dev, CUdeviceptr x, CUdeviceptr out_cols, int rows, int cols, CUstream stream = nullptr);
    void softmax_row_f32(int dev, CUdeviceptr x, CUdeviceptr out, int rows, int cols, CUstream stream = nullptr);
    void softmax_backward_row_f32(int dev, CUdeviceptr grad_out, CUdeviceptr y, CUdeviceptr grad_in, int rows, int cols, CUstream stream = nullptr);
    void layernorm_row_f32(int dev, CUdeviceptr x, CUdeviceptr weight, CUdeviceptr bias,
                           CUdeviceptr out, CUdeviceptr mean_out, CUdeviceptr rstd_out,
                           int rows, int cols, float eps = 1e-5f, CUstream stream = nullptr);
    void layernorm_backward_row_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr weight,
                                    CUdeviceptr mean, CUdeviceptr rstd,
                                    CUdeviceptr grad_x, CUdeviceptr grad_w, CUdeviceptr grad_b,
                                    int rows, int cols, CUstream stream = nullptr);
    void rmsnorm_row_f32(int dev, CUdeviceptr x, CUdeviceptr weight, CUdeviceptr out,
                         int rows, int cols, float eps = 1e-5f, CUstream stream = nullptr);

    // Tensor layout & Vision primitives
    void transpose_2d_f32(int dev, CUdeviceptr in, CUdeviceptr out, int rows, int cols, CUstream stream = nullptr);
    void im2col_2d_f32(int dev, CUdeviceptr data_im,
                       int C, int H, int W, int kH, int kW,
                       int padH, int padW, int strideH, int strideW,
                       CUdeviceptr data_col, CUstream stream = nullptr);
    void col2im_2d_f32(int dev, CUdeviceptr data_col,
                       int C, int H, int W, int kH, int kW,
                       int padH, int padW, int strideH, int strideW,
                       CUdeviceptr data_im, CUstream stream = nullptr);

    // FP16 / BF16 storage emulation (halves VRAM footprint on Kepler!)
    void unpack_f16_to_f32(int dev, CUdeviceptr src_u16, CUdeviceptr dst_f32, size_t n, CUstream stream = nullptr);
    void pack_f32_to_f16(int dev, CUdeviceptr src_f32, CUdeviceptr dst_u16, size_t n, CUstream stream = nullptr);
    void unpack_bf16_to_f32(int dev, CUdeviceptr src_u16, CUdeviceptr dst_f32, size_t n, CUstream stream = nullptr);
    void pack_f32_to_bf16(int dev, CUdeviceptr src_f32, CUdeviceptr dst_u16, size_t n, CUstream stream = nullptr);

    // Fused AdamW optimizer step on GPU
    void adamw_step_f32(int dev, CUdeviceptr param, CUdeviceptr grad,
                        CUdeviceptr exp_avg, CUdeviceptr exp_avg_sq,
                        size_t n, float lr, float beta1, float beta2,
                        float eps, float weight_decay, int step, CUstream stream = nullptr);

private:
    KeplerBLAS() = default;
    struct DeviceKernels {
        bool ready = false;
        CUmodule mod = nullptr;
        CUfunction sgemm_naive = nullptr;
        CUfunction sgemm_tiled16 = nullptr;
        CUfunction sgemm_smx64 = nullptr;
        CUfunction sgemm_smx64_vec = nullptr;
        CUfunction fill_f32 = nullptr;
        CUfunction add_f32 = nullptr;
        CUfunction add_scalar_f32 = nullptr;
        CUfunction sub_f32 = nullptr;
        CUfunction mul_f32 = nullptr;
        CUfunction div_f32 = nullptr;
        CUfunction scale_f32 = nullptr;
        CUfunction square_f32 = nullptr;
        CUfunction add_bias_row = nullptr;
        CUfunction mul_bias_row = nullptr;
        CUfunction add_bias_nchw = nullptr;
        CUfunction binary_bcast_2d = nullptr;
        CUfunction relu_f32 = nullptr;
        CUfunction relu_bwd = nullptr;
        CUfunction gelu_f32 = nullptr;
        CUfunction gelu_bwd = nullptr;
        CUfunction silu_f32 = nullptr;
        CUfunction silu_bwd = nullptr;
        CUfunction tanh_f32 = nullptr;
        CUfunction sigmoid_f32 = nullptr;
        CUfunction sum_all_f32 = nullptr;
        CUfunction sum_dim0_f32 = nullptr;
        CUfunction softmax_row = nullptr;
        CUfunction softmax_bwd_row = nullptr;
        CUfunction layernorm_row = nullptr;
        CUfunction layernorm_bwd_row = nullptr;
        CUfunction rmsnorm_row = nullptr;
        CUfunction transpose_2d = nullptr;
        CUfunction im2col_2d = nullptr;
        CUfunction col2im_2d = nullptr;
        CUfunction unpack_f16 = nullptr;
        CUfunction pack_f16 = nullptr;
        CUfunction unpack_bf16 = nullptr;
        CUfunction pack_bf16 = nullptr;
        CUfunction adamw_step = nullptr;
        CUfunction exp_f32 = nullptr;
        CUfunction log_f32 = nullptr;
        CUfunction sqrt_f32 = nullptr;
        CUfunction rsqrt_f32 = nullptr;
        CUfunction sin_f32 = nullptr;
        CUfunction cos_f32 = nullptr;
        CUfunction neg_f32 = nullptr;
        CUfunction abs_f32 = nullptr;
        CUfunction embedding_i64 = nullptr;
        CUfunction embedding_i32 = nullptr;
        CUfunction masked_fill_u8 = nullptr;
        CUfunction where_u8 = nullptr;
        CUfunction argmax_row = nullptr;
    };
    DeviceKernels dk_[16]{};
};

} // namespace kepler
