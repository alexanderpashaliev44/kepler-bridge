"""
KeplerBridge Live GK104 Roofline & Framework Speedup Benchmark Suite
Measures:
  1. SGEMM v0 (Naive) -> v1 (Tiled16) -> v2 (SMX64x64x16) -> v3 (SMX128x64x16 8x4)
  2. Single-Die vs Dual-Die Split-M SGEMM (4096 x 2048 x 2048)
  3. PyTorch 2.16.0 CPU (Xeon E5-2698 v3) vs torch_kepler (GRID K2) Transformer/MLP speedup
  4. TensorFlow 2.22.0 CPU vs tf_kepler (GRID K2) MatMul speedup
  5. Generates results/kepler_benchmarks.json + results/gk104_roofline.png
"""
import ctypes
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

import torch
import torch_kepler
import tensorflow as tf
import tf_kepler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bench_sgemm_variants():
    lib = tf_kepler._load()
    N = 2048
    flops = 2.0 * N * N * N
    nbytes = N * N * 4
    dA = lib.kb_alloc(0, nbytes)
    dB = lib.kb_alloc(0, nbytes)
    dC = lib.kb_alloc(0, nbytes)
    h = np.full((N, N), 0.25, dtype=np.float32)
    lib.kb_htod(0, dA, h.ctypes.data, nbytes)
    lib.kb_htod(0, dB, h.ctypes.data, nbytes)

    variants = [(0, "v0 Naive"), (1, "v1 Tiled16"), (2, "v2 SMX 64x64x16"), (3, "v3 SMX 64x64x16 (vec4+dblbuf)")]
    out = {}
    for vid, name in variants:
        lib.kb_sgemm(0, 0, 0, N, N, N, 1.0, dA, N, dB, N, 0.0, dC, N, vid, 0, 0)
        lib.kb_sync(0)
        iters = 2 if vid == 0 else 6
        t0 = time.perf_counter()
        for _ in range(iters):
            lib.kb_sgemm(0, 0, 0, N, N, N, 1.0, dA, N, dB, N, 0.0, dC, N, vid, 0, 0)
        lib.kb_sync(0)
        dt = (time.perf_counter() - t0) / iters
        gflops = flops / dt / 1e9
        temp = lib.kb_device_temp_c(0)
        print(f"  SGEMM 2048^3 [{name:<24}]: {dt*1000:7.2f} ms | {gflops:7.1f} GFLOPS | Temp={temp}C")
        out[name] = {"ms": round(dt * 1000, 3), "gflops": round(gflops, 2), "temp_c": temp}

    lib.kb_free(0, dA); lib.kb_free(0, dB); lib.kb_free(0, dC)

    # Dual-die end-to-end 4096 x 2048 x 2048
    if lib.kb_device_count() >= 2:
        M, K, N2 = 4096, 2048, 2048
        A = np.full((M, K), 0.25, dtype=np.float32)
        B = np.full((K, N2), 0.5, dtype=np.float32)
        C = np.empty((M, N2), dtype=np.float32)
        lib.kb_sgemm_dual_host(M, N2, K, A.ctypes.data, B.ctypes.data, C.ctypes.data, 3)
        t0 = time.perf_counter()
        lib.kb_sgemm_dual_host(M, N2, K, A.ctypes.data, B.ctypes.data, C.ctypes.data, 3)
        dt = time.perf_counter() - t0
        gf = (2.0 * M * N2 * K) / dt / 1e9
        print(f"  Dual-Die Split-M 4096x2048x2048 (incl PCIe): {dt*1000:7.2f} ms | {gf:7.1f} GFLOPS")
        out["Dual-Die Split-M (incl PCIe)"] = {"ms": round(dt * 1000, 3), "gflops": round(gf, 2)}
    return out


def bench_pytorch_vs_cpu():
    print("\n=== PyTorch 2.16.0 Benchmark: Xeon E5-2698 v3 CPU vs GRID K2 (torch_kepler) ===")
    B, D, H = 512, 2048, 4096
    x_cpu = torch.randn(B, D)
    w1_cpu = torch.randn(H, D)
    b1_cpu = torch.randn(H)
    w2_cpu = torch.randn(D, H)
    b2_cpu = torch.randn(D)

    def run_mlp(x, w1, b1, w2, b2):
        h = torch.nn.functional.gelu(torch.addmm(b1, x, w1.t()), approximate="tanh")
        return torch.addmm(b2, h, w2.t())

    # CPU warmup + timed
    _ = run_mlp(x_cpu, w1_cpu, b1_cpu, w2_cpu, b2_cpu)
    t0 = time.perf_counter()
    for _ in range(5):
        y_cpu = run_mlp(x_cpu, w1_cpu, b1_cpu, w2_cpu, b2_cpu)
    dt_cpu = (time.perf_counter() - t0) / 5.0

    # GRID K2 warmup + timed
    dev = torch.device("kepler:0")
    x_k = x_cpu.to(dev); w1_k = w1_cpu.to(dev); b1_k = b1_cpu.to(dev)
    w2_k = w2_cpu.to(dev); b2_k = b2_cpu.to(dev)
    _ = run_mlp(x_k, w1_k, b1_k, w2_k, b2_k)
    torch_kepler.synchronize(0)
    t0 = time.perf_counter()
    for _ in range(5):
        y_k = run_mlp(x_k, w1_k, b1_k, w2_k, b2_k)
    torch_kepler.synchronize(0)
    dt_k = (time.perf_counter() - t0) / 5.0

    err = (y_k.cpu() - y_cpu).abs().max().item()
    speedup = dt_cpu / dt_k
    print(f"  MLP (512x2048->4096->2048): CPU={dt_cpu*1000:.2f} ms | GRID K2(1 die)={dt_k*1000:.2f} ms | Speedup={speedup:.2f}x | max_err={err:.2e}")
    return {"cpu_ms": round(dt_cpu * 1000, 2), "k2_1die_ms": round(dt_k * 1000, 2),
            "speedup": round(speedup, 2), "max_abs_err": err}


def bench_tf_vs_cpu():
    print("\n=== TensorFlow 2.22.0 Benchmark: Xeon E5-2698 v3 CPU vs Native /KEPLER:0 PluggableDevice ===")
    M, K, N = 2048, 2048, 2048
    with tf.device("/CPU:0"):
        A_cpu = tf.random.normal((M, K), dtype=tf.float32)
        B_cpu = tf.random.normal((K, N), dtype=tf.float32)
        _ = tf.matmul(A_cpu, B_cpu).numpy()
        t0 = time.perf_counter()
        for _ in range(3):
            y_cpu = tf.matmul(A_cpu, B_cpu)
        _ = y_cpu.numpy()
        dt_cpu = (time.perf_counter() - t0) / 3.0

    # Native zero-copy /KEPLER:0 PluggableDevice (tensors resident in GK104 VRAM!)
    with tf.device("/KEPLER:0"):
        A_k = tf.identity(A_cpu)
        B_k = tf.identity(B_cpu)
        _ = tf.matmul(A_k, B_k)
        tf.experimental.async_wait() if hasattr(tf.experimental, "async_wait") else None
        _ = tf.matmul(A_k, B_k).numpy()
        t0 = time.perf_counter()
        for _ in range(3):
            y_k = tf.matmul(A_k, B_k)
        y_k_host = y_k.numpy()
        dt_k_native = (time.perf_counter() - t0) / 3.0

    # Dual-Die Split-M (incl. full PCIe HtoD + DtoH)
    _ = tf_kepler.kepler_matmul(A_cpu, B_cpu)
    t0 = time.perf_counter()
    for _ in range(3):
        y_dual = tf_kepler.kepler_matmul(A_cpu, B_cpu)
    dt_dual = (time.perf_counter() - t0) / 3.0

    err_native = float(np.max(np.abs(y_k_host - y_cpu.numpy())))
    err_dual = float(np.max(np.abs(y_dual.numpy() - y_cpu.numpy())))
    sp_native = dt_cpu / dt_k_native
    sp_dual = dt_cpu / dt_dual
    print(f"  TF 2.22 MatMul 2048^3 [CPU 16C Xeon]      : {dt_cpu*1000:6.2f} ms")
    print(f"  TF 2.22 MatMul 2048^3 [Native /KEPLER:0]  : {dt_k_native*1000:6.2f} ms | Speedup={sp_native:.2f}x | max_err={err_native:.2e}")
    print(f"  TF 2.22 MatMul 2048^3 [Dual-Die incl PCIe]: {dt_dual*1000:6.2f} ms | Speedup={sp_dual:.2f}x | max_err={err_dual:.2e}")
    return {
        "cpu_ms": round(dt_cpu * 1000, 2),
        "k2_native_1die_ms": round(dt_k_native * 1000, 2),
        "k2_dual_incl_pcie_ms": round(dt_dual * 1000, 2),
        "speedup_native_1die": round(sp_native, 2),
        "speedup_dual_incl_pcie": round(sp_dual, 2),
        "max_abs_err": err_native,
    }


def plot_roofline(sgemm_data):
    peak_tflops_745 = 2.289  # 1536 cores * 2 * 0.745 GHz (per GK104 die)
    bw_gbs = 125.0           # Measured clpeak global float4 bandwidth (per die)

    oi = np.logspace(-1, 3, 400)
    roof = np.minimum(peak_tflops_745 * 1000.0, oi * bw_gbs)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    ax.loglog(oi, roof, color="#111111", linewidth=2.2, label=f"GK104 Die Roofline (745 MHz: {peak_tflops_745:.2f} TF, {bw_gbs:.0f} GB/s)")
    ax.axvline(peak_tflops_745 * 1000.0 / bw_gbs, color="#666666", linestyle="--", linewidth=1.0,
               label=f"Ridge Point ({peak_tflops_745*1000/bw_gbs:.1f} FLOP/B)")

    # Plot measured SGEMM evolution points (arithmetic intensity of each tiling strategy)
    pts = [
        ("v0 Naive", 0.5, "o"),
        ("v1 Tiled16", 4.0, "s"),
        ("v2 SMX 64x64x16", 16.0, "^"),
        ("v3 SMX 64x64x16 (vec4+dblbuf)", 16.0, "D"),
    ]
    for name, ai, marker in pts:
        if name in sgemm_data:
            gf = sgemm_data[name]["gflops"]
            ax.scatter([ai], [gf], color="#000000", s=65, marker=marker, zorder=5)
            ax.annotate(f"{name}\n({gf:.0f} GF)", (ai, gf), textcoords="offset points",
                        xytext=(8, -6 if ai < 10 else 6), fontsize=8.5, fontweight="bold")

    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)")
    ax.set_ylabel("Achieved FP32 Throughput (GFLOPS / GK104 Die)")
    ax.set_title("KeplerBridge — Measured GK104 (sm_30) Roofline Analysis (Stock 745 MHz)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)
    out_png = os.path.join(RESULTS_DIR, "gk104_roofline.png")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    print(f"  Saved Roofline chart -> {out_png}")


def main():
    print("=== KeplerBridge Live GK104 Roofline & Framework Benchmark ===")
    sgemm = bench_sgemm_variants()
    pt = bench_pytorch_vs_cpu()
    tf_res = bench_tf_vs_cpu()
    plot_roofline(sgemm)

    payload = {
        "hardware": "NVIDIA GRID K2 (2x GK104 sm_30, stock 745 MHz) + Xeon E5-2698 v3",
        "pytorch_version": torch.__version__,
        "tensorflow_version": tf.__version__,
        "sgemm_2048": sgemm,
        "pytorch_mlp": pt,
        "tensorflow_matmul": tf_res,
    }
    out_json = os.path.join(RESULTS_DIR, "kepler_benchmarks.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved benchmark JSON -> {out_json}")


if __name__ == "__main__":
    main()
