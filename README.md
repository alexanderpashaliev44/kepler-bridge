# KeplerBridge

**Universal Modern AI & Compute Stack for Legacy NVIDIA Kepler GPUs (`sm_30`, `sm_32`, `sm_35`, `sm_37`)**

KeplerBridge brings **PyTorch `2.16.0`**, **native TensorFlow `2.22.0` (`PluggableDevice`)**, **unmodified Keras `3.16.0`**, a **ZLUDA-style CUDA 12 / PTX `8.x` → Kepler lowering shim with LZ4 fatbin decompression**, and **`KeplerFG` (optical-flow frame generation)** to 2012–2015 NVIDIA Kepler GPUs — with **zero CUDA Toolkit installed** and **zero hidden fallbacks**.

---

## Architecture Overview

1. **Universal Kepler HAL (`src/hal/`)**: Dynamically loads host `nvcuda.dll` (Windows) / `libcuda.so.1` (Linux), filters out non-Kepler display adapters (e.g. Fermi `sm_21`), detects per-device `KeplerArchProfile` (`sm_30/32/35/37`, 63 vs. 255 register ceiling, 48 KB vs. 112 KB SMEM on `sm_37`, `ld.global.nc` read-only cache support on `sm_32+`, `N×N` P2P topology, NVAPI/NVML thermal telemetry), and provides a power-of-two VRAM slab allocator + double-buffered pinned-ring multi-GPU fabric.
2. **Zero-Spill Native PTX 5.0 Compute Library (`src/kernels/`)**: 32 hand-written PTX kernels (`0 bytes stack frame, 0 spill stores, 0 spill loads` on `sm_30`), including vectorized `float4` double-buffered register-pipelined `64×64×16` SGEMM (`52 regs`, `4 blocks/SMX`, auto-upgrading to `ld.global.nc.v4.f32` on `sm_32/35/37`), warp-shuffle `Softmax`/`LayerNorm`/`RMSNorm` (forward + backward), `im2col`/`col2im` `Conv2d` (forward + backward), `FP16`/`BF16` storage packing, and fused `AdamW`.
3. **PyTorch `2.16.0` `PrivateUse1` Backend (`python/torch_kepler/`)**: Native C++ extension (`_kepler_C.pyd`) registering `device="kepler:0"`, `KeplerHooksInterface` (full autograd), zero-copy views (`view`/`as_strided`/`_reshape_alias`), explicit `fallback_histogram()` telemetry, and `DualGpuPipeline` multi-GPU VRAM sharding.
4. **Native TensorFlow `2.22.0` `PluggableDevice` (`src/tf_plugin/tf_kepler_plugin.cpp`)**: Official StreamExecutor C API (`SE_InitPlugin`) + C Kernel API (`TF_InitKernel`) plugin registering `/physical_device:KEPLER:0..N` with zero-copy VRAM tensors, 16 native C-API ops, and native variable updates (`AssignVariableOp`/`AssignAddVariableOp`/`AssignSubVariableOp`).
5. **Unmodified Keras `3.16.0`**: Runs natively via official `KERAS_BACKEND=torch` + `KERAS_TORCH_DEVICE=kepler:0` or `KERAS_BACKEND=tensorflow` on `/device:KEPLER:0`.
6. **ZLUDA-Style CUDA 12 Shim & `kepler-ptx-down` CLI (`src/ptx_down/`, `src/cuda_shim/`)**: Drop-in `cu*`/`cublas*` exports (`cuFuncSetAttribute`, `cublasGemmEx`), Fatbin v2 (`0xBA55ED50`) parser with built-in LZ4 block decompressor, disk cache, and PTX `7.x/8.x` lowering (`dp4a`, `f16x2`, `bf16`, `shfl.sync`, `vote.sync`, `bar.warp.sync`, `activemask`).
7. **`KeplerFG` (`src/framegen/`)**: Scratch-built 4-level Lucas-Kanade PTX 5.0 optical-flow frame generator + live DXGI Desktop Duplication / D3D11 overlay for secondary-GPU frame synthesis.

---

## Verified Live-Silicon Results (Reference GK104 `sm_30` Testbed)

Measured on live dual-GK104 `sm_30` silicon (`2× 1536` CUDA cores, `2× 4 GB GDDR5`, Windows 10 22H2, Driver `369.49 WHQL`, Xeon E5-2698 v3 16C/32T host; zero CUDA Toolkit installed). All 5 test suites pass with **`RC=0`**.

| Workload / Suite | Measured Result (`745 MHz` / `954 MHz`) | Parity & Telemetry |
| :--- | :--- | :--- |
| **SGEMM `2048^3` `v3` (`vec4+dblbuf`, `52 regs, 0 spills`)** | `607.9 GFLOPS` (`28.26 ms`) / **`779.6 GFLOPS`** (`22.04 ms`) | `max_abs_err = 1.67e-06` (`13.2×` vs naive) |
| **Dual-GPU Split-M SGEMM `4096×2048×2048` (incl. PCIe)** | `770.4 GFLOPS` (`44.60 ms`) / **`917.5 GFLOPS`** (`37.45 ms`) | `max_abs_err = 0.00e+00` |
| **Dual-GPU WDDM Pinned-Ring Fabric (64 MB)** | `8.01 GB/s` / **`8.38 GB/s`** | Bit-exact transfer |
| **PyTorch `2.16.0` Core Ops (`addmm`/`bmm`/`FP16`/`Conv2d`)** | `MLP 512×2048→4096→2048`: `30.31 ms` / **`23.71 ms`** (**`1.96×`** Xeon) | `Conv2d: 7.15e-07`, **`cpu_fallback_ops = 0`** |
| **PyTorch `2.16.0` Autograd Transformer Training** | **`loss 1.4647 → 0.0596`** (12 steps, `KeplerAdamW`) | **`412` native GPU ops, `0` compute fallbacks** |
| **PyTorch `2.16.0` 4.50 GB Multi-GPU Sharding** | `kepler:0 (2.25 GB) + kepler:1 (2.25 GB) = 4.50 GB` (`275.2 ms`) | `mean = 1.0000`, `peer_xfers = 1` |
| **Native TensorFlow `2.22.0` `PluggableDevice`** | `/KEPLER:0` & `:1`; `MatMul 2048^3`: `31.22 ms` / **`25.55 ms`**; `GradientTape` **`loss 1.4284 → 0.0883`** | `max_abs_err = 2.38e-07`, **`1,340` native C-API launches** |
| **Unmodified Keras `3.16.0` (`KERAS_TORCH_DEVICE=kepler:0`)** | `Sequential([LayerNorm, 3× Dense])` training **`loss 1.3503 → 0.0352`** | **`585` native GPU ops** |
| **PTX `8.0` (`sm_80`) → `sm_30` Live Silicon Execution** | `dp4a`, `f16x2`, `bf16`, `shfl.sync`, `activemask`, `cublasGemmEx(FP16)` | **`0` errors**, `kepler-ptx-down --verify-jit` PASS |
| **`KeplerFG` Optical-Flow FrameGen (`1600×900` / `1080p`)** | `6.62` / **`5.19 ms` (`192.6 FPS`)** · `8.41` / **`6.64 ms` (`150.7 FPS`)** | `EPE = 0.072 / 0.293 px`, `PSNR = 41.33 / 36.34 dB` |

![GK104 Measured Roofline](results/gk104_roofline.png)

---

## Quick Start

```bash
# 1. Build all C++20 targets (zero CUDA Toolkit required!)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build

# 2. Inspect detected Kepler GPUs, arch profiles, and native framework plugins
python python/kepler_cli.py doctor

# 3. Run all live-silicon verification suites
./build/test_kepler_core.exe
./build/test_kepler_fg.exe
python -m pytest tests/test_torch_kepler.py tests/test_tf_kepler.py
python -m pytest tests/test_keras3_torch_kepler.py

# 4. Standalone PTX 8.x -> Kepler lowerer & live JIT verifier
./build/kepler-ptx-down.exe kernel_sm80.ptx -o kernel_sm30.ptx --target sm_30 --verify-jit
```

## Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Internal subsystem design & memory/execution model
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md) — Full Kepler family (`sm_30`, `sm_32`, `sm_35`, `sm_37`) compatibility matrix & honest live-test status
- [docs/ARCHITECTURE_VS_ZLUDA.md](docs/ARCHITECTURE_VS_ZLUDA.md) — Honest engineering teardown vs. ZLUDA, `PrivateUse1`, `PluggableDevice`/`PJRT`, and `NVK`, including remaining hardware & compiler limits
- [docs/ROADMAP.md](docs/ROADMAP.md) — Next-stage engineering upgrades (LLM FlashAttention/RoPE/INT4, SSA PTX compiler, TF Conv2D, Linux K80/780 Ti validation)
