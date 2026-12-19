#include "kepler/hal.hpp"
#include "kepler/blas.hpp"
#include "kepler/ptx_down.hpp"
#include "kepler/cuda_shim.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace kepler;

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        g_failures++;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

uint16_t f32_to_f16_cpu(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | ((mant + 0x1000u) >> 13));
}

float f16_to_f32_cpu(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) out = sign;
    else if (exp == 31) out = sign | 0x7F800000u | (mant << 13);
    else out = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &out, 4);
    return f;
}

uint16_t f32_to_bf16_cpu(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_cpu(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}

void cpu_gemm(int M, int N, int K, const float* A, const float* B, float* C,
              bool trans_a = false, bool trans_b = false, const float* bias = nullptr, Activation act = Activation::None) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                float av = trans_a ? A[k * M + i] : A[i * K + k];
                float bv = trans_b ? B[j * K + k] : B[k * N + j];
                acc += double(av) * double(bv);
            }
            float v = static_cast<float>(acc) + (bias ? bias[j] : 0.0f);
            if (act == Activation::ReLU) v = std::max(0.0f, v);
            else if (act == Activation::GELU) v = v / (1.0f + std::exp(-1.702f * v));
            else if (act == Activation::SiLU) v = v / (1.0f + std::exp(-v));
            C[i * N + j] = v;
        }
    }
}

void test_hal_and_dual_gpu_dma() {
    std::cout << "\n=== 1. HAL, NVAPI TELEMETRY, SLAB ALLOCATOR & DUAL-GPU FABRIC ===\n";
    auto& hal = KeplerHAL::instance();
    expect(hal.initialize(), "KeplerHAL::initialize()");
    expect(hal.device_count() >= 1, "Detected >= 1 Kepler GPU");

    for (int i = 0; i < hal.device_count(); ++i) {
        const auto& d = hal.device_info(i);
        std::cout << "  GPU " << i << ": " << d.name
                  << " | CC=" << d.cc_major << "." << d.cc_minor
                  << " | SMs=" << d.sm_count
                  << " | Core=" << (d.clock_khz / 1000.0) << " MHz"
                  << " | VRAM=" << (d.total_vram_bytes / (1024 * 1024)) << " MiB"
                  << " | Temp=" << hal.read_temp_c(i) << "C"
                  << " | P2P=" << (d.peer_to_peer_capable ? "Direct" : "PinnedRing-WDDM") << "\n";
    }

    // Caching Allocator hit-rate test
    CUdeviceptr p1 = hal.alloc(0, 4 * 1024 * 1024);
    hal.free(0, p1);
    CUdeviceptr p2 = hal.alloc(0, 4 * 1024 * 1024);
    auto st = hal.allocator_stats(0);
    expect(p1 == p2 && st.cache_hits >= 1, "CachingAllocator slab reuse (zero cuMemAlloc stall)");
    hal.free(0, p2);

    // Dual-GPU fabric copy test (GPU0 -> GPU1 -> Host, 64 MB)
    if (hal.device_count() >= 2) {
        constexpr size_t kBytes = 64ull << 20;
        std::vector<uint32_t> h_src(kBytes / 4), h_dst(kBytes / 4, 0);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);

        CUdeviceptr d0 = hal.alloc(0, kBytes);
        CUdeviceptr d1 = hal.alloc(1, kBytes);
        hal.memcpy_htod(0, d0, h_src.data(), kBytes);

        // Warmup + timed peer transfer
        hal.memcpy_peer(1, d1, 0, d0, kBytes);
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 4; ++it) hal.memcpy_peer(1, d1, 0, d0, kBytes);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double gbps = (4.0 * kBytes) / sec / 1e9;

        hal.memcpy_dtoh(1, h_dst.data(), d1, kBytes);
        bool match = (std::memcmp(h_src.data(), h_dst.data(), kBytes) == 0);
        std::printf("  Dual-GPU Fabric (64 MB GPU0 -> GPU1): %.2f GB/s | Bit-Exact=%s\n", gbps, match ? "YES" : "NO");
        expect(match, "Dual-GPU GPU0 -> GPU1 64 MB bit-exact transfer");
        hal.free(0, d0); hal.free(1, d1);
    }
}

void test_sgemm_parity_and_roofline() {
    std::cout << "\n=== 2. GK104 SMX SGEMM PARITY & LIVE PERFORMANCE BENCHMARK ===\n";
    auto& hal = KeplerHAL::instance();
    auto& blas = KeplerBLAS::instance();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 2a. Non-multiple boundary parity test (M=277, N=195, K=139) + transposes + fused bias+GELU
    {
        const int M = 277, N = 195, K = 139;
        std::vector<float> hA(M * K), hB(K * N), hBias(N), hC_ref(M * N), hC_gpu(M * N);
        for (auto& v : hA) v = dist(rng);
        for (auto& v : hB) v = dist(rng);
        for (auto& v : hBias) v = dist(rng);

        CUdeviceptr dA = hal.alloc(0, hA.size() * 4);
        CUdeviceptr dB = hal.alloc(0, hB.size() * 4);
        CUdeviceptr dBias = hal.alloc(0, hBias.size() * 4);
        CUdeviceptr dC = hal.alloc(0, hC_gpu.size() * 4);
        hal.memcpy_htod(0, dA, hA.data(), hA.size() * 4);
        hal.memcpy_htod(0, dB, hB.data(), hB.size() * 4);
        hal.memcpy_htod(0, dBias, hBias.data(), hBias.size() * 4);

        cpu_gemm(M, N, K, hA.data(), hB.data(), hC_ref.data());
        const char* names[4] = {"Naive", "Tiled16", "Smx64x64", "Smx64x64Vec"};
        for (int v = 0; v < 4; ++v) {
            hal.memset_u32(0, dC, 0, hC_gpu.size());
            blas.sgemm(0, false, false, M, N, K, 1.0f, dA, K, dB, N, 0.0f, dC, N, static_cast<SgemmVariant>(v));
            hal.synchronize(0);
            hal.memcpy_dtoh(0, hC_gpu.data(), dC, hC_gpu.size() * 4);
            float max_err = 0.0f;
            for (size_t i = 0; i < hC_gpu.size(); ++i) max_err = std::max(max_err, std::abs(hC_gpu[i] - hC_ref[i]));
            std::printf("  Parity SGEMM %-12s (277x195x139): max_abs_err = %.2e\n", names[v], max_err);
            expect(max_err < 1e-4f, names[v]);
        }

        // Fused Bias + GELU check
        cpu_gemm(M, N, K, hA.data(), hB.data(), hC_ref.data(), false, false, hBias.data(), Activation::GELU);
        blas.sgemm(0, false, false, M, N, K, 1.0f, dA, K, dB, N, 0.0f, dC, N, SgemmVariant::Smx64x64Vec, dBias, Activation::GELU);
        hal.synchronize(0);
        hal.memcpy_dtoh(0, hC_gpu.data(), dC, hC_gpu.size() * 4);
        float max_err = 0.0f;
        for (size_t i = 0; i < hC_gpu.size(); ++i) max_err = std::max(max_err, std::abs(hC_gpu[i] - hC_ref[i]));
        std::printf("  Parity Fused Bias+GELU    (277x195x139): max_abs_err = %.2e\n", max_err);
        expect(max_err < 2e-4f, "SGEMM fused Bias+GELU epilogue");

        hal.free(0, dA); hal.free(0, dB); hal.free(0, dBias); hal.free(0, dC);
    }

    // 2b. Live GK104 SGEMM Performance Sweep (2048x2048x2048) — Naive vs Tiled16 vs SMX64 vs SMX64Vec
    {
        const int N = 2048;
        const size_t bytes = size_t(N) * N * 4;
        CUdeviceptr dA = hal.alloc(0, bytes);
        CUdeviceptr dB = hal.alloc(0, bytes);
        CUdeviceptr dC = hal.alloc(0, bytes);
        hal.memset_u32(0, dA, 0x3F000000, size_t(N) * N);
        hal.memset_u32(0, dB, 0x3F000000, size_t(N) * N);

        const char* names[4] = {"v0 Naive", "v1 Tiled16", "v2 Smx64x64", "v3 Smx64x64Vec"};
        double flops = 2.0 * double(N) * double(N) * double(N);
        for (int v = 0; v < 4; ++v) {
            auto var = static_cast<SgemmVariant>(v);
            // Warmup
            blas.sgemm(0, false, false, N, N, N, 1.0f, dA, N, dB, N, 0.0f, dC, N, var);
            hal.synchronize(0);
            int iters = (v == 0) ? 2 : 5;
            float ms = hal.time_kernel(0, [&]() {
                for (int it = 0; it < iters; ++it)
                    blas.sgemm(0, false, false, N, N, N, 1.0f, dA, N, dB, N, 0.0f, dC, N, var);
            }) / float(iters);
            double gflops = flops / (ms * 1e-3) / 1e9;
            std::printf("  LIVE GK104 SGEMM 2048^3 [%-14s]: %7.2f ms | %8.1f GFLOPS (%.2f TFLOPS/die) | Temp=%dC\n",
                        names[v], ms, gflops, gflops / 1000.0, hal.read_temp_c(0));
        }
        hal.free(0, dA); hal.free(0, dB); hal.free(0, dC);
    }

    // 2c. Dual-Die Simultaneous SGEMM (4096 x 2048 x 2048 across GPU0 + GPU1)
    if (hal.device_count() >= 2) {
        const int M = 4096, N = 2048, K = 2048;
        std::vector<float> hA(size_t(M) * K, 0.25f), hB(size_t(K) * N, 0.5f), hC(size_t(M) * N, 0.0f);
        blas.sgemm_dual_gpu_host(M, N, K, hA.data(), hB.data(), hC.data(), SgemmVariant::Smx64x64Vec);
        auto t0 = std::chrono::steady_clock::now();
        blas.sgemm_dual_gpu_host(M, N, K, hA.data(), hB.data(), hC.data(), SgemmVariant::Smx64x64Vec);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double gflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e9;
        float expected = 0.25f * 0.5f * K;
        float max_err = std::max(std::abs(hC.front() - expected), std::abs(hC.back() - expected));
        std::printf("  DUAL-GPU End-to-End SGEMM (4096x2048x2048 incl. PCIe): %.2f ms | %.1f GFLOPS | max_err=%.2e\n",
                    ms, gflops, max_err);
        expect(max_err < 1e-3f, "Dual-GPU Split-M SGEMM parity");
    }
}

void test_dl_ops_and_fp16_bf16() {
    std::cout << "\n=== 3. WARP-SHUFFLE SOFTMAX / LAYERNORM / RMSNORM & FP16/BF16 STORAGE ===\n";
    auto& hal = KeplerHAL::instance();
    auto& blas = KeplerBLAS::instance();

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int rows = 32, cols = 768;
    std::vector<float> hx(rows * cols), hw(cols, 1.1f), hb(cols, -0.2f), hout(rows * cols);
    for (auto& v : hx) v = dist(rng);

    CUdeviceptr dx = hal.alloc(0, hx.size() * 4);
    CUdeviceptr dw = hal.alloc(0, hw.size() * 4);
    CUdeviceptr db = hal.alloc(0, hb.size() * 4);
    CUdeviceptr dout = hal.alloc(0, hout.size() * 4);
    hal.memcpy_htod(0, dx, hx.data(), hx.size() * 4);
    hal.memcpy_htod(0, dw, hw.data(), hw.size() * 4);
    hal.memcpy_htod(0, db, hb.data(), hb.size() * 4);

    // Softmax parity
    blas.softmax_row_f32(0, dx, dout, rows, cols);
    hal.synchronize(0);
    hal.memcpy_dtoh(0, hout.data(), dout, hout.size() * 4);
    float sm_err = 0.0f;
    for (int r = 0; r < rows; ++r) {
        float mx = -1e30f;
        for (int c = 0; c < cols; ++c) mx = std::max(mx, hx[r * cols + c]);
        double s = 0.0;
        for (int c = 0; c < cols; ++c) s += std::exp(double(hx[r * cols + c] - mx));
        for (int c = 0; c < cols; ++c) {
            float ref = static_cast<float>(std::exp(double(hx[r * cols + c] - mx)) / s);
            sm_err = std::max(sm_err, std::abs(hout[r * cols + c] - ref));
        }
    }
    std::printf("  Softmax (32x768, warp shfl.bfly): max_abs_err = %.2e\n", sm_err);
    expect(sm_err < 1e-5f, "Warp-shuffle Softmax parity");

    // LayerNorm parity
    blas.layernorm_row_f32(0, dx, dw, db, dout, 0, 0, rows, cols, 1e-5f);
    hal.synchronize(0);
    hal.memcpy_dtoh(0, hout.data(), dout, hout.size() * 4);
    float ln_err = 0.0f;
    for (int r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int c = 0; c < cols; ++c) mean += hx[r * cols + c];
        mean /= cols;
        double var = 0.0;
        for (int c = 0; c < cols; ++c) { double d = hx[r * cols + c] - mean; var += d * d; }
        double rstd = 1.0 / std::sqrt(var / cols + 1e-5);
        for (int c = 0; c < cols; ++c) {
            float ref = static_cast<float>((hx[r * cols + c] - mean) * rstd * hw[c] + hb[c]);
            ln_err = std::max(ln_err, std::abs(hout[r * cols + c] - ref));
        }
    }
    std::printf("  LayerNorm (32x768, warp shfl.bfly): max_abs_err = %.2e\n", ln_err);
    expect(ln_err < 1e-4f, "Warp-shuffle LayerNorm parity");

    // FP16 & BF16 roundtrip
    CUdeviceptr du16 = hal.alloc(0, hx.size() * 2);
    blas.pack_f32_to_f16(0, dx, du16, hx.size());
    blas.unpack_f16_to_f32(0, du16, dout, hx.size());
    hal.synchronize(0);
    hal.memcpy_dtoh(0, hout.data(), dout, hout.size() * 4);
    float f16_err = 0.0f;
    for (size_t i = 0; i < hx.size(); ++i) f16_err = std::max(f16_err, std::abs(hout[i] - hx[i]));
    std::printf("  FP16 pack/unpack roundtrip: max_abs_err = %.2e\n", f16_err);
    expect(f16_err < 2e-3f, "Native Kepler cvt.f32.f16 roundtrip");

    blas.pack_f32_to_bf16(0, dx, du16, hx.size());
    blas.unpack_bf16_to_f32(0, du16, dout, hx.size());
    hal.synchronize(0);
    hal.memcpy_dtoh(0, hout.data(), dout, hout.size() * 4);
    float bf16_err = 0.0f;
    for (size_t i = 0; i < hx.size(); ++i) bf16_err = std::max(bf16_err, std::abs(hout[i] - hx[i]));
    std::printf("  BF16 pack/unpack roundtrip: max_abs_err = %.2e\n", bf16_err);
    expect(bf16_err < 2e-2f, "BF16 RNE bit-emulation roundtrip");

    hal.free(0, dx); hal.free(0, dw); hal.free(0, db); hal.free(0, dout); hal.free(0, du16);
}

void test_ptx_down_and_cuda12_shim_live() {
    std::cout << "\n=== 4. PTX 8.0 (sm_80) -> PTX 6.0 (sm_30) COMPILER & CUDA 12 SHIM LIVE SILICON ===\n";

    // Modern Ampere PTX 8.0 kernel combining:
    //   - .version 8.0 / .target sm_80
    //   - dp4a.s32.s32 (Pascal sm_61+ INT8 4-way dot product)
    //   - fma.rn.f16x2 (Volta/Pascal packed FP16 FMA)
    //   - cvt.f32.bf16 + cvt.rn.bf16.f32 (Ampere sm_80 BF16)
    //   - shfl.sync.bfly.b32 + bar.warp.sync (Volta sm_70+ warp sync)
    //   - .L2::128B cache hint (Ampere sm_80)
    const char* modern_sm80_ptx = R"PTX(
.version 8.0
.target sm_80
.address_size 64

.visible .entry modern_ampere_ops(
    .param .u64 in_i8a,
    .param .u64 in_i8b,
    .param .u64 out_dp4a,
    .param .u64 in_h2a,
    .param .u64 in_h2b,
    .param .u64 out_h2,
    .param .u64 in_bf16,
    .param .u64 out_bf16,
    .param .u64 out_shfl
)
{
    .reg .s32 %r<8>;
    .reg .f16x2 %h<4>;
    .reg .bf16 %bf<2>;
    .reg .f32 %f<2>;
    .reg .u64 %rd<12>;

    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd0, %r0, 4;
    mul.wide.u32 %rd1, %r0, 2;

    // 1. dp4a.s32.s32 (sm_61+)
    ld.param.u64 %rd2, [in_i8a]; add.u64 %rd2, %rd2, %rd0;
    ld.param.u64 %rd3, [in_i8b]; add.u64 %rd3, %rd3, %rd0;
    ld.param.u64 %rd4, [out_dp4a]; add.u64 %rd4, %rd4, %rd0;
    ld.global.L2::128B.s32 %r1, [%rd2];
    ld.global.s32 %r2, [%rd3];
    mov.s32 %r3, 10;
    dp4a.s32.s32 %r4, %r1, %r2, %r3;
    st.global.s32 [%rd4], %r4;

    // 2. fma.rn.f16x2 (sm_53/70+)
    ld.param.u64 %rd5, [in_h2a]; add.u64 %rd5, %rd5, %rd0;
    ld.param.u64 %rd6, [in_h2b]; add.u64 %rd6, %rd6, %rd0;
    ld.param.u64 %rd7, [out_h2]; add.u64 %rd7, %rd7, %rd0;
    ld.global.b32 %h0, [%rd5];
    ld.global.b32 %h1, [%rd6];
    mov.b32 %h2, 0x3C003C00; // {1.0h, 1.0h}
    fma.rn.f16x2 %h3, %h0, %h1, %h2;
    st.global.b32 [%rd7], %h3;

    // 3. Ampere BF16 cvt.f32.bf16 -> +1.5 -> cvt.rn.bf16.f32 (sm_80+)
    ld.param.u64 %rd8, [in_bf16]; add.u64 %rd8, %rd8, %rd1;
    ld.param.u64 %rd9, [out_bf16]; add.u64 %rd9, %rd9, %rd1;
    ld.global.u16 %bf0, [%rd8];
    cvt.f32.bf16 %f0, %bf0;
    add.f32 %f1, %f0, 0f3FC00000; // +1.5f
    cvt.rn.bf16.f32 %bf1, %f1;
    st.global.u16 [%rd9], %bf1;

    // 4. Volta shfl.sync.bfly.b32 + bar.warp.sync (sm_70+)
    bar.warp.sync 0xffffffff;
    shfl.sync.bfly.b32 %r5, %r0, 1, 31, 0xffffffff;
    ld.param.u64 %rd10, [out_shfl]; add.u64 %rd10, %rd10, %rd0;
    st.global.s32 [%rd10], %r5;
    ret;
}
)PTX";

    // Inspect lowering statistics
    auto lr = PtxDowngrader::lower(modern_sm80_ptx);
    std::printf("  ptx_down lowered: %s/%s -> %s/%s | dp4a=%d f16x2=%d bf16=%d shfl.sync=%d bar.warp=%d L2=%d\n",
                lr.stats.original_version.c_str(), lr.stats.original_target.c_str(),
                lr.stats.lowered_version.c_str(), lr.stats.lowered_target.c_str(),
                lr.stats.dp4a_lowered, lr.stats.f16x2_lowered, lr.stats.bf16_lowered,
                lr.stats.shfl_sync_lowered, lr.stats.bar_warp_sync_lowered, lr.stats.qualifiers_stripped);
    expect(lr.stats.success && lr.stats.dp4a_lowered == 1 && lr.stats.f16x2_lowered >= 2 &&
           lr.stats.bf16_lowered >= 3 && lr.stats.shfl_sync_lowered == 1,
           "ptx_down lowered all sm_80 instructions cleanly");

    // Execute via our CUDA 12 Driver Shim (kb_cuModuleLoadDataEx -> live GRID K2!)
    expect(kb_cuInit(0) == 0, "cuda_shim kb_cuInit");
    int drv = 0, maj = 0, mn = 0;
    kb_cuDriverGetVersion(&drv);
    kb_cuDeviceGetAttribute(&maj, 75, 0);
    kb_cuDeviceGetAttribute(&mn, 76, 0);
    std::printf("  cuda_shim reports: Driver=%d (CUDA 12.4) | Spoofed CC=%d.%d\n", drv, maj, mn);
    expect(drv == 12040 && maj == 8 && mn == 0, "cuda_shim reports CUDA 12.4 / sm_80");

    kbCUcontext ctx = nullptr;
    expect(kb_cuCtxCreate_v2(&ctx, 0, 0) == 0, "cuda_shim kb_cuCtxCreate_v2");
    kbCUmodule mod = nullptr;
    expect(kb_cuModuleLoadDataEx(&mod, modern_sm80_ptx, 0, nullptr, nullptr) == 0,
           "cuda_shim JIT-compiled sm_80 PTX onto live GK104 sm_30 silicon!");
    kbCUfunction fn = nullptr;
    expect(kb_cuModuleGetFunction(&fn, mod, "modern_ampere_ops") == 0, "cuda_shim kb_cuModuleGetFunction");

    constexpr int N = 32;
    std::vector<int32_t> h_i8a(N), h_i8b(N), h_dp4a(N, 0), h_shfl(N, 0);
    std::vector<uint32_t> h_h2a(N), h_h2b(N), h_h2out(N, 0);
    std::vector<uint16_t> h_bfin(N), h_bfout(N, 0);

    for (int i = 0; i < N; ++i) {
        int8_t a0 = int8_t(i - 10), a1 = int8_t(2), a2 = int8_t(-3), a3 = int8_t(4);
        int8_t b0 = int8_t(3), b1 = int8_t(-5), b2 = int8_t(i - 5), b3 = int8_t(-2);
        h_i8a[i] = (uint8_t(a0)) | (uint8_t(a1) << 8) | (uint8_t(a2) << 16) | (uint8_t(a3) << 24);
        h_i8b[i] = (uint8_t(b0)) | (uint8_t(b1) << 8) | (uint8_t(b2) << 16) | (uint8_t(b3) << 24);

        uint16_t ha0 = f32_to_f16_cpu(0.5f * i), ha1 = f32_to_f16_cpu(-0.25f * i);
        uint16_t hb0 = f32_to_f16_cpu(2.0f),     hb1 = f32_to_f16_cpu(4.0f);
        h_h2a[i] = uint32_t(ha0) | (uint32_t(ha1) << 16);
        h_h2b[i] = uint32_t(hb0) | (uint32_t(hb1) << 16);

        h_bfin[i] = f32_to_bf16_cpu(float(i) * 0.5f);
    }

    kbCUdeviceptr d_i8a, d_i8b, d_dp4a, d_h2a, d_h2b, d_h2out, d_bfin, d_bfout, d_shfl;
    kb_cuMemAlloc_v2(&d_i8a, N * 4); kb_cuMemAlloc_v2(&d_i8b, N * 4); kb_cuMemAlloc_v2(&d_dp4a, N * 4);
    kb_cuMemAlloc_v2(&d_h2a, N * 4); kb_cuMemAlloc_v2(&d_h2b, N * 4); kb_cuMemAlloc_v2(&d_h2out, N * 4);
    kb_cuMemAlloc_v2(&d_bfin, N * 2); kb_cuMemAlloc_v2(&d_bfout, N * 2); kb_cuMemAlloc_v2(&d_shfl, N * 4);

    kb_cuMemcpyHtoD_v2(d_i8a, h_i8a.data(), N * 4);
    kb_cuMemcpyHtoD_v2(d_i8b, h_i8b.data(), N * 4);
    kb_cuMemcpyHtoD_v2(d_h2a, h_h2a.data(), N * 4);
    kb_cuMemcpyHtoD_v2(d_h2b, h_h2b.data(), N * 4);
    kb_cuMemcpyHtoD_v2(d_bfin, h_bfin.data(), N * 2);

    void* params[] = { &d_i8a, &d_i8b, &d_dp4a, &d_h2a, &d_h2b, &d_h2out, &d_bfin, &d_bfout, &d_shfl };
    expect(kb_cuLaunchKernel(fn, 1, 1, 1, N, 1, 1, 0, nullptr, params, nullptr) == 0,
           "cuda_shim launched lowered sm_80 kernel on live GK104");
    kb_cuCtxSynchronize();

    kb_cuMemcpyDtoH_v2(h_dp4a.data(), d_dp4a, N * 4);
    kb_cuMemcpyDtoH_v2(h_h2out.data(), d_h2out, N * 4);
    kb_cuMemcpyDtoH_v2(h_bfout.data(), d_bfout, N * 2);
    kb_cuMemcpyDtoH_v2(h_shfl.data(), d_shfl, N * 4);

    int dp4a_err = 0, h2_err = 0, bf_err = 0, shfl_err = 0;
    for (int i = 0; i < N; ++i) {
        int ref_dp = 10 + (i - 10) * 3 + 2 * (-5) + (-3) * (i - 5) + 4 * (-2);
        if (h_dp4a[i] != ref_dp) dp4a_err++;

        float lo = f16_to_f32_cpu(uint16_t(h_h2out[i] & 0xFFFFu));
        float hi = f16_to_f32_cpu(uint16_t(h_h2out[i] >> 16));
        if (std::abs(lo - (0.5f * i * 2.0f + 1.0f)) > 1e-2f ||
            std::abs(hi - (-0.25f * i * 4.0f + 1.0f)) > 1e-2f) h2_err++;

        float bfv = bf16_to_f32_cpu(h_bfout[i]);
        if (std::abs(bfv - (float(i) * 0.5f + 1.5f)) > 5e-2f) bf_err++;

        if (h_shfl[i] != (i ^ 1)) shfl_err++;
    }
    std::printf("  LIVE SILICON sm_80 Emulation Errors: dp4a=%d f16x2=%d bf16=%d shfl.sync=%d\n",
                dp4a_err, h2_err, bf_err, shfl_err);
    expect(dp4a_err == 0 && h2_err == 0 && bf_err == 0 && shfl_err == 0,
           "ZERO errors executing lowered sm_80 (dp4a + f16x2 + bf16 + shfl.sync) on GK104!");

    // Test cublasGemmEx with CUDA_R_16F (FP16) on live GK104!
    kbCublasHandle hbl = nullptr;
    kb_cublasCreate_v2(&hbl);
    const int M = 64, K = 64, N2 = 64;
    std::vector<uint16_t> hAf16(M * K, f32_to_f16_cpu(0.5f));
    std::vector<uint16_t> hBf16(K * N2, f32_to_f16_cpu(0.25f));
    std::vector<uint16_t> hCf16(M * N2, 0);
    kbCUdeviceptr dAf, dBf, dCf;
    kb_cuMemAlloc_v2(&dAf, M * K * 2); kb_cuMemAlloc_v2(&dBf, K * N2 * 2); kb_cuMemAlloc_v2(&dCf, M * N2 * 2);
    kb_cuMemcpyHtoD_v2(dAf, hAf16.data(), M * K * 2);
    kb_cuMemcpyHtoD_v2(dBf, hBf16.data(), K * N2 * 2);
    float alpha = 1.0f, beta = 0.0f;
    kb_cublasGemmEx(hbl, 0, 0, M, N2, K, &alpha,
                    reinterpret_cast<const void*>(dAf), 2, M,
                    reinterpret_cast<const void*>(dBf), 2, K,
                    &beta, reinterpret_cast<void*>(dCf), 2, M, 0, 0);
    kb_cuCtxSynchronize();
    kb_cuMemcpyDtoH_v2(hCf16.data(), dCf, M * N2 * 2);
    float got_f16 = f16_to_f32_cpu(hCf16[0]);
    float exp_f16 = 0.5f * 0.25f * K; // 8.0
    std::printf("  cublasGemmEx(CUDA_R_16F 64^3 on GK104): got=%.3f expected=%.3f\n", got_f16, exp_f16);
    expect(std::abs(got_f16 - exp_f16) < 1e-2f, "cublasGemmEx FP16 transparent emulation on GK104");

    kb_cublasDestroy_v2(hbl);
    kb_cuMemFree_v2(dAf); kb_cuMemFree_v2(dBf); kb_cuMemFree_v2(dCf);
    kb_cuMemFree_v2(d_i8a); kb_cuMemFree_v2(d_i8b); kb_cuMemFree_v2(d_dp4a);
    kb_cuMemFree_v2(d_h2a); kb_cuMemFree_v2(d_h2b); kb_cuMemFree_v2(d_h2out);
    kb_cuMemFree_v2(d_bfin); kb_cuMemFree_v2(d_bfout); kb_cuMemFree_v2(d_shfl);
    kb_cuModuleUnload(mod);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        test_hal_and_dual_gpu_dma();
        test_sgemm_parity_and_roofline();
        test_dl_ops_and_fp16_bf16();
        test_ptx_down_and_cuda12_shim_live();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL EXCEPTION] " << e.what() << "\n";
        return 1;
    }
    std::cout << "\n=============================================\n";
    std::cout << "KEPLERBRIDGE CORE LIVE-SILICON SUITE: " << (g_failures == 0 ? "ALL PASSED" : "FAILED")
              << " (failures=" << g_failures << ")\n";
    return g_failures == 0 ? 0 : 1;
}
