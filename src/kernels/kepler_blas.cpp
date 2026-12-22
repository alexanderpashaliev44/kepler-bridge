#include "kepler/blas.hpp"
#include "ptx_kernels.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace kepler {

namespace {
inline uint32_t div_up(size_t a, size_t b) {
    return static_cast<uint32_t>((a + b - 1) / b);
}
} // namespace

KeplerBLAS& KeplerBLAS::instance() {
    static KeplerBLAS inst;
    return inst;
}

void KeplerBLAS::ensure_compiled(int dev) {
    if (dev < 0 || dev >= 16) throw std::out_of_range("Invalid device index");
    auto& k = dk_[dev];
    if (k.ready) return;

    auto& hal = KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();

    std::string err;
    const auto& arch = hal.device_info(dev).arch;
    k.mod = hal.load_ptx(dev, get_kepler_core_ptx(arch), &err);

    k.sgemm_naive     = hal.get_function(k.mod, "sgemm_naive");
    k.sgemm_tiled16   = hal.get_function(k.mod, "sgemm_tiled16");
    k.sgemm_smx64     = hal.get_function(k.mod, "sgemm_smx64");
    k.sgemm_smx64_vec = hal.get_function(k.mod, "sgemm_smx64_vec");

    hal.set_prefer_shared(k.sgemm_tiled16);
    hal.set_prefer_shared(k.sgemm_smx64);
    hal.set_prefer_shared(k.sgemm_smx64_vec);

    k.fill_f32        = hal.get_function(k.mod, "fill_f32");
    k.add_f32         = hal.get_function(k.mod, "add_f32");
    k.add_scalar_f32  = hal.get_function(k.mod, "add_scalar_f32");
    k.sub_f32         = hal.get_function(k.mod, "sub_f32");
    k.mul_f32         = hal.get_function(k.mod, "mul_f32");
    k.div_f32         = hal.get_function(k.mod, "div_f32");
    k.scale_f32       = hal.get_function(k.mod, "scale_f32");
    k.square_f32      = hal.get_function(k.mod, "square_f32");
    k.add_bias_row    = hal.get_function(k.mod, "add_bias_row");
    k.mul_bias_row    = hal.get_function(k.mod, "mul_bias_row");
    k.add_bias_nchw   = hal.get_function(k.mod, "add_bias_nchw");
    k.binary_bcast_2d = hal.get_function(k.mod, "binary_bcast_2d");
    k.relu_f32        = hal.get_function(k.mod, "relu_f32");
    k.relu_bwd        = hal.get_function(k.mod, "relu_bwd");
    k.gelu_f32        = hal.get_function(k.mod, "gelu_f32");
    k.gelu_bwd        = hal.get_function(k.mod, "gelu_bwd");
    k.silu_f32        = hal.get_function(k.mod, "silu_f32");
    k.silu_bwd        = hal.get_function(k.mod, "silu_bwd");
    k.tanh_f32        = hal.get_function(k.mod, "tanh_f32");
    k.sigmoid_f32     = hal.get_function(k.mod, "sigmoid_f32");
    k.sum_all_f32     = hal.get_function(k.mod, "sum_all_f32");
    k.sum_dim0_f32    = hal.get_function(k.mod, "sum_dim0_f32");
    k.softmax_row     = hal.get_function(k.mod, "softmax_row");
    k.softmax_bwd_row = hal.get_function(k.mod, "softmax_bwd_row");
    k.layernorm_row   = hal.get_function(k.mod, "layernorm_row");
    k.layernorm_bwd_row = hal.get_function(k.mod, "layernorm_bwd_row");
    k.rmsnorm_row     = hal.get_function(k.mod, "rmsnorm_row");
    k.transpose_2d    = hal.get_function(k.mod, "transpose_2d");
    k.im2col_2d       = hal.get_function(k.mod, "im2col_2d");
    k.col2im_2d       = hal.get_function(k.mod, "col2im_2d");
    k.unpack_f16      = hal.get_function(k.mod, "unpack_f16");
    k.pack_f16        = hal.get_function(k.mod, "pack_f16");
    k.unpack_bf16     = hal.get_function(k.mod, "unpack_bf16");
    k.pack_bf16       = hal.get_function(k.mod, "pack_bf16");
    k.adamw_step      = hal.get_function(k.mod, "adamw_step");
    k.exp_f32         = hal.get_function(k.mod, "exp_f32");
    k.log_f32         = hal.get_function(k.mod, "log_f32");
    k.sqrt_f32        = hal.get_function(k.mod, "sqrt_f32");
    k.rsqrt_f32       = hal.get_function(k.mod, "rsqrt_f32");
    k.sin_f32         = hal.get_function(k.mod, "sin_f32");
    k.cos_f32         = hal.get_function(k.mod, "cos_f32");
    k.neg_f32         = hal.get_function(k.mod, "neg_f32");
    k.abs_f32         = hal.get_function(k.mod, "abs_f32");
    k.embedding_i64   = hal.get_function(k.mod, "embedding_i64");
    k.embedding_i32   = hal.get_function(k.mod, "embedding_i32");
    k.masked_fill_u8  = hal.get_function(k.mod, "masked_fill_u8");
    k.where_u8        = hal.get_function(k.mod, "where_u8");
    k.argmax_row      = hal.get_function(k.mod, "argmax_row");
    k.ready = true;
}

void KeplerBLAS::sgemm(int dev,
                       bool trans_a, bool trans_b,
                       int M, int N, int K,
                       float alpha, CUdeviceptr A, int lda,
                       CUdeviceptr B, int ldb,
                       float beta, CUdeviceptr C, int ldc,
                       SgemmVariant variant,
                       CUdeviceptr bias,
                       Activation act,
                       CUstream stream) {
    if (M <= 0 || N <= 0) return;
    ensure_compiled(dev);
    auto& hal = KeplerHAL::instance();
    auto& k = dk_[dev];

    uint32_t ta = trans_a ? 1u : 0u;
    uint32_t tb = trans_b ? 1u : 0u;
    uint32_t uM = static_cast<uint32_t>(M);
    uint32_t uN = static_cast<uint32_t>(N);
    uint32_t uK = static_cast<uint32_t>(K);
    uint32_t ulda = static_cast<uint32_t>(lda);
    uint32_t uldb = static_cast<uint32_t>(ldb);
    uint32_t uldc = static_cast<uint32_t>(ldc);
    uint32_t act_u = static_cast<uint32_t>(act);

    if (variant == SgemmVariant::Naive || variant == SgemmVariant::Tiled16) {
        void* params[] = { &ta, &tb, &uM, &uN, &uK, &alpha, &A, &ulda, &B, &uldb, &beta, &C, &uldc };
        CUfunction fn = (variant == SgemmVariant::Naive) ? k.sgemm_naive : k.sgemm_tiled16;
        hal.launch_kernel_on_stream(dev, fn, div_up(uN, 16), div_up(uM, 16), 1, 16, 16, 1, 0, stream, params);
        return;
    }

    void* params[] = { &ta, &tb, &uM, &uN, &uK, &alpha, &A, &ulda, &B, &uldb, &beta, &C, &uldc, &bias, &act_u };
    CUfunction fn = (variant == SgemmVariant::Smx64x64) ? k.sgemm_smx64 : k.sgemm_smx64_vec;
    // Both v2 and v3 (double-buffered vectorized float4) tile 64x64 per 256-thread block!
    hal.launch_kernel_on_stream(dev, fn, div_up(uN, 64), div_up(uM, 64), 1, 16, 16, 1, 0, stream, params);
}

void KeplerBLAS::sgemm_dual_gpu_host(int M, int N, int K,
                                     const float* hA, const float* hB, float* hC,
                                     SgemmVariant variant) {
    auto& hal = KeplerHAL::instance();
    if (!hal.is_initialized()) hal.initialize();
    const int ndev = hal.device_count();
    if (ndev < 2 || M < 128) {
        CUdeviceptr dA = hal.alloc(0, size_t(M) * K * 4);
        CUdeviceptr dB = hal.alloc(0, size_t(K) * N * 4);
        CUdeviceptr dC = hal.alloc(0, size_t(M) * N * 4);
        hal.memcpy_htod(0, dA, hA, size_t(M) * K * 4);
        hal.memcpy_htod(0, dB, hB, size_t(K) * N * 4);
        sgemm(0, false, false, M, N, K, 1.0f, dA, K, dB, N, 0.0f, dC, N, variant);
        hal.synchronize(0);
        hal.memcpy_dtoh(0, hC, dC, size_t(M) * N * 4);
        hal.free(0, dA); hal.free(0, dB); hal.free(0, dC);
        return;
    }

    int M0 = ((M / 2) + 63) & ~63;
    if (M0 >= M) M0 = M / 2;
    int M1 = M - M0;

    ensure_compiled(0);
    ensure_compiled(1);

    auto run_half = [&](int dev, int rows, const float* a_src, float* c_dst) {
        CUdeviceptr dA = hal.alloc(dev, size_t(rows) * K * 4);
        CUdeviceptr dB = hal.alloc(dev, size_t(K) * N * 4);
        CUdeviceptr dC = hal.alloc(dev, size_t(rows) * N * 4);
        hal.memcpy_htod(dev, dA, a_src, size_t(rows) * K * 4);
        hal.memcpy_htod(dev, dB, hB, size_t(K) * N * 4);
        sgemm(dev, false, false, rows, N, K, 1.0f, dA, K, dB, N, 0.0f, dC, N, variant);
        hal.synchronize(dev);
        hal.memcpy_dtoh(dev, c_dst, dC, size_t(rows) * N * 4);
        hal.free(dev, dA); hal.free(dev, dB); hal.free(dev, dC);
    };

    std::thread t0(run_half, 0, M0, hA, hC);
    std::thread t1(run_half, 1, M1, hA + size_t(M0) * K, hC + size_t(M0) * N);
    t0.join();
    t1.join();
}

void KeplerBLAS::fill_f32(int dev, CUdeviceptr out, size_t n, float val, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &out, &un, &val };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].fill_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::add_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, float alpha, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &a, &b, &out, &un, &alpha };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].add_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::add_scalar_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, float s, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un, &s };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].add_scalar_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::sub_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &a, &b, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].sub_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::mul_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &a, &b, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].mul_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::div_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &a, &b, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].div_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::scale_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, float s, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un, &s };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].scale_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::square_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].square_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::add_bias_row_f32(int dev, CUdeviceptr x, CUdeviceptr bias, CUdeviceptr out, int rows, int cols, float alpha, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols; void* p[] = { &x, &bias, &out, &r, &c, &alpha };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].add_bias_row, div_up(size_t(rows) * cols, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::mul_bias_row_f32(int dev, CUdeviceptr x, CUdeviceptr vec, CUdeviceptr out, int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols; void* p[] = { &x, &vec, &out, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].mul_bias_row, div_up(size_t(rows) * cols, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::add_bias_nchw_f32(int dev, CUdeviceptr x, CUdeviceptr bias, CUdeviceptr out, int N, int C, int HW, CUstream stream) {
    if (N <= 0 || C <= 0 || HW <= 0) return; ensure_compiled(dev);
    uint32_t uN = N, uC = C, uHW = HW; void* p[] = { &x, &bias, &out, &uN, &uC, &uHW };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].add_bias_nchw, div_up(size_t(N) * C * HW, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::binary_bcast_2d_f32(int dev, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out,
                                     int rows, int cols, int sa_r, int sa_c, int sb_r, int sb_c,
                                     int op, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t uR = rows, uC = cols, uSaR = sa_r, uSaC = sa_c, uSbR = sb_r, uSbC = sb_c, uOp = op;
    void* p[] = { &a, &b, &out, &uR, &uC, &uSaR, &uSaC, &uSbR, &uSbC, &uOp };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].binary_bcast_2d, div_up(size_t(rows) * cols, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::relu_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].relu_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::relu_backward_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr grad_in, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &grad_out, &x, &grad_in, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].relu_bwd, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::gelu_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].gelu_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::gelu_backward_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr grad_in, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &grad_out, &x, &grad_in, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].gelu_bwd, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::silu_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].silu_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::silu_backward_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr grad_in, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &grad_out, &x, &grad_in, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].silu_bwd, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::tanh_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].tanh_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::sigmoid_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].sigmoid_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::sum_all_f32(int dev, CUdeviceptr x, CUdeviceptr out_scalar, size_t n, float scale, CUstream stream) {
    ensure_compiled(dev);
    fill_f32(dev, out_scalar, 1, 0.0f, stream);
    if (!n) return;
    uint64_t un = n; void* p[] = { &x, &out_scalar, &un, &scale };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].sum_all_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::sum_dim0_f32(int dev, CUdeviceptr x, CUdeviceptr out_cols, int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols; void* p[] = { &x, &out_cols, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].sum_dim0_f32, div_up(cols, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::softmax_row_f32(int dev, CUdeviceptr x, CUdeviceptr out, int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols; void* p[] = { &x, &out, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].softmax_row, r, 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::softmax_backward_row_f32(int dev, CUdeviceptr grad_out, CUdeviceptr y, CUdeviceptr grad_in, int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols; void* p[] = { &grad_out, &y, &grad_in, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].softmax_bwd_row, r, 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::layernorm_row_f32(int dev, CUdeviceptr x, CUdeviceptr weight, CUdeviceptr bias,
                                   CUdeviceptr out, CUdeviceptr mean_out, CUdeviceptr rstd_out,
                                   int rows, int cols, float eps, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols;
    void* p[] = { &x, &weight, &bias, &out, &mean_out, &rstd_out, &r, &c, &eps };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].layernorm_row, r, 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::layernorm_backward_row_f32(int dev, CUdeviceptr grad_out, CUdeviceptr x, CUdeviceptr weight,
                                            CUdeviceptr mean, CUdeviceptr rstd,
                                            CUdeviceptr grad_x, CUdeviceptr grad_w, CUdeviceptr grad_b,
                                            int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    if (grad_w) fill_f32(dev, grad_w, cols, 0.0f, stream);
    if (grad_b) fill_f32(dev, grad_b, cols, 0.0f, stream);
    uint32_t r = rows, c = cols;
    void* p[] = { &grad_out, &x, &weight, &mean, &rstd, &grad_x, &grad_w, &grad_b, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].layernorm_bwd_row, r, 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::rmsnorm_row_f32(int dev, CUdeviceptr x, CUdeviceptr weight, CUdeviceptr out,
                                 int rows, int cols, float eps, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols;
    void* p[] = { &x, &weight, &out, &r, &c, &eps };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].rmsnorm_row, r, 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::transpose_2d_f32(int dev, CUdeviceptr in, CUdeviceptr out, int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = rows, c = cols; void* p[] = { &in, &out, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].transpose_2d, div_up(c, 16), div_up(r, 16), 1, 16, 16, 1, 0, stream, p);
}

void KeplerBLAS::im2col_2d_f32(int dev, CUdeviceptr data_im,
                               int C, int H, int W, int kH, int kW,
                               int padH, int padW, int strideH, int strideW,
                               CUdeviceptr data_col, CUstream stream) {
    ensure_compiled(dev);
    uint32_t outH = (H + 2 * padH - kH) / strideH + 1;
    uint32_t outW = (W + 2 * padW - kW) / strideW + 1;
    uint32_t uC = C, uH = H, uW = W, ukH = kH, ukW = kW, upH = padH, upW = padW, usH = strideH, usW = strideW;
    void* p[] = { &data_im, &uC, &uH, &uW, &ukH, &ukW, &upH, &upW, &usH, &usW, &outH, &outW, &data_col };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].im2col_2d, div_up(size_t(C) * outH * outW, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::col2im_2d_f32(int dev, CUdeviceptr data_col,
                               int C, int H, int W, int kH, int kW,
                               int padH, int padW, int strideH, int strideW,
                               CUdeviceptr data_im, CUstream stream) {
    ensure_compiled(dev);
    uint32_t outH = (H + 2 * padH - kH) / strideH + 1;
    uint32_t outW = (W + 2 * padW - kW) / strideW + 1;
    uint32_t uC = C, uH = H, uW = W, ukH = kH, ukW = kW, upH = padH, upW = padW, usH = strideH, usW = strideW;
    void* p[] = { &data_col, &uC, &uH, &uW, &ukH, &ukW, &upH, &upW, &usH, &usW, &outH, &outW, &data_im };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].col2im_2d, div_up(size_t(C) * H * W, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::unpack_f16_to_f32(int dev, CUdeviceptr src_u16, CUdeviceptr dst_f32, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &src_u16, &dst_f32, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].unpack_f16, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::pack_f32_to_f16(int dev, CUdeviceptr src_f32, CUdeviceptr dst_u16, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &src_f32, &dst_u16, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].pack_f16, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::unpack_bf16_to_f32(int dev, CUdeviceptr src_u16, CUdeviceptr dst_f32, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &src_u16, &dst_f32, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].unpack_bf16, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::pack_f32_to_bf16(int dev, CUdeviceptr src_f32, CUdeviceptr dst_u16, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &src_f32, &dst_u16, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].pack_bf16, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::adamw_step_f32(int dev, CUdeviceptr param, CUdeviceptr grad,
                                CUdeviceptr exp_avg, CUdeviceptr exp_avg_sq,
                                size_t n, float lr, float beta1, float beta2,
                                float eps, float weight_decay, int step, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n;
    float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(step)));
    float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step)));
    void* p[] = { &param, &grad, &exp_avg, &exp_avg_sq, &un, &lr, &beta1, &beta2, &eps, &weight_decay, &inv_bc1, &inv_bc2 };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].adamw_step, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::exp_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].exp_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::log_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].log_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::sqrt_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].sqrt_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::rsqrt_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].rsqrt_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::sin_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].sin_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::cos_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].cos_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::neg_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].neg_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::abs_f32(int dev, CUdeviceptr x, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &x, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].abs_f32, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::embedding_i64_f32(int dev, CUdeviceptr weight, CUdeviceptr indices_i64, CUdeviceptr out,
                                   int num_indices, int embed_dim, int vocab_size, CUstream stream) {
    if (num_indices <= 0 || embed_dim <= 0) return; ensure_compiled(dev);
    uint32_t tot = static_cast<uint32_t>(num_indices) * static_cast<uint32_t>(embed_dim);
    uint32_t ud = static_cast<uint32_t>(embed_dim), uv = static_cast<uint32_t>(vocab_size);
    void* p[] = { &weight, &indices_i64, &out, &tot, &ud, &uv };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].embedding_i64, div_up(tot, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::embedding_i32_f32(int dev, CUdeviceptr weight, CUdeviceptr indices_i32, CUdeviceptr out,
                                   int num_indices, int embed_dim, int vocab_size, CUstream stream) {
    if (num_indices <= 0 || embed_dim <= 0) return; ensure_compiled(dev);
    uint32_t tot = static_cast<uint32_t>(num_indices) * static_cast<uint32_t>(embed_dim);
    uint32_t ud = static_cast<uint32_t>(embed_dim), uv = static_cast<uint32_t>(vocab_size);
    void* p[] = { &weight, &indices_i32, &out, &tot, &ud, &uv };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].embedding_i32, div_up(tot, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::masked_fill_u8_f32(int dev, CUdeviceptr inout, CUdeviceptr mask_u8, size_t n, float val, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &inout, &mask_u8, &un, &val };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].masked_fill_u8, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::where_u8_f32(int dev, CUdeviceptr cond_u8, CUdeviceptr x, CUdeviceptr y, CUdeviceptr out, size_t n, CUstream stream) {
    if (!n) return; ensure_compiled(dev);
    uint64_t un = n; void* p[] = { &cond_u8, &x, &y, &out, &un };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].where_u8, div_up(n, 256), 1, 1, 256, 1, 1, 0, stream, p);
}

void KeplerBLAS::argmax_row_f32(int dev, CUdeviceptr x, CUdeviceptr out_i64, int rows, int cols, CUstream stream) {
    if (rows <= 0 || cols <= 0) return; ensure_compiled(dev);
    uint32_t r = static_cast<uint32_t>(rows), c = static_cast<uint32_t>(cols);
    void* p[] = { &x, &out_i64, &r, &c };
    KeplerHAL::instance().launch_kernel_on_stream(dev, dk_[dev].argmax_row, r, 1, 1, 256, 1, 1, 0, stream, p);
}

} // namespace kepler
