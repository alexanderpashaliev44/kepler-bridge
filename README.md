<h1><img src="./assets/icon.png" alt="KeplerBridge icon" width="40" align="absmiddle" /> KeplerBridge</h1>

**Native PyTorch, TensorFlow & PTX Runtime for NVIDIA Kepler GPUs (`sm_30`, `sm_32`, `sm_35`, `sm_37`)**

KeplerBridge brings **PyTorch `2.16.0`**, **native TensorFlow `2.22.0` (`PluggableDevice`)**, **unmodified Keras `3.16.0`**, a **CUDA 12 / PTX `8.x` → Kepler lowering shim with LZ4 fatbin decompression**, and **`KeplerFG` (optical-flow frame generation)** to 2012–2015 NVIDIA Kepler GPUs — with **zero CUDA Toolkit installed** and **zero hidden CPU fallbacks**.

---

## Architecture Overview

1. **Universal Kepler HAL (`src/hal/`)**: Dynamically loads host `nvcuda.dll` (Windows) / `libcuda.so.1` (Linux), filters out non-Kepler display adapters (e.g. Fermi `sm_21`), detects per-device `KeplerArchProfile` (`sm_30/32/35/37`, 63 vs. 255 register ceiling, 48 KB vs. 112 KB SMEM on `sm_37`, `ld.global.nc` read-only cache support on `sm_32+`, `N×N` P2P topology, NVAPI/NVML thermal telemetry), and provides a power-of-two VRAM slab allocator + double-buffered pinned-ring multi-GPU fabric.
2. **Zero-Spill Native PTX 5.0 Kernel Library (`src/kernels/`)**: 45 hand-written PTX kernels (`0 bytes stack frame, 0 spill stores, 0 spill loads` on `sm_30`), covering tiled `float4` double-buffered matrix multiplication (`52 regs`, `4 blocks/SMX`, auto-upgrading to `ld.global.nc.v4.f32` on `sm_32/35/37`), warp-shuffle `Softmax`/`LayerNorm`/`RMSNorm` (forward + backward), `im2col`/`col2im` `Conv2d` (forward + backward), native `Embedding` (`int64`/`int32`), `MaskedFill`, `Where`, `ArgMax`, unary math (`exp`/`log`/`sqrt`/`rsqrt`/`sin`/`cos`/`neg`/`abs`), `FP16`/`BF16` storage packing, and fused `AdamW`.
3. **PyTorch `2.x` `PrivateUse1` Backend (`python/torch_kepler/`)**: Native C++ extension (`_kepler_C.pyd` / `_kepler_C.so`) registering `device="kepler:0"`, `KeplerHooksInterface` (full autograd), zero-copy views (`view`/`as_strided`/`_reshape_alias`), native `cat`/`embedding`/`masked_fill_`/`where`/`argmax`, explicit `fallback_histogram()` telemetry, and `1..N` GPU `KeplerPipeline` (`DualGpuPipeline` alias) VRAM sharding.
4. **Native TensorFlow `2.22.0` `PluggableDevice` (`src/tf_plugin/tf_kepler_plugin.cpp`)**: Official StreamExecutor C API (`SE_InitPlugin`) + C Kernel API (`TF_InitKernel`) plugin registering `/physical_device:KEPLER:0..N` with zero-copy VRAM tensors, 16 native C-API ops, and native variable updates (`AssignVariableOp`/`AssignAddVariableOp`/`AssignSubVariableOp`).
5. **Unmodified Keras `3.16.0`**: Runs natively via official `KERAS_BACKEND=torch` + `KERAS_TORCH_DEVICE=kepler:0` or `KERAS_BACKEND=tensorflow` on `/device:KEPLER:0`.
6. **ZLUDA-Style CUDA 12 Shim & `kepler-ptx-down` CLI (`src/ptx_down/`, `src/cuda_shim/`)**: Drop-in `cu*`/`cublas*` exports (`cuFuncSetAttribute`, `cublasGemmEx`), Fatbin v2 (`0xBA55ED50`) parser with built-in LZ4 block decompressor, disk cache, and PTX `7.x/8.x` lowering (`dp4a`, `f16x2`, `bf16`, `shfl.sync`, `vote.sync`, `bar.warp.sync`, `activemask`).
7. **`KeplerFG` (`src/framegen/`)**: Scratch-built 4-level Lucas-Kanade PTX 5.0 optical-flow frame generator + live DXGI Desktop Duplication / D3D11 overlay for secondary-GPU frame synthesis.

---

## Live-Silicon Functional & Parity Verification (`sm_30` Testbed)

Verified on dual-GK104 `sm_30` hardware (`2× 1536` CUDA cores, `2× 4 GB GDDR5`, Windows 10 22H2, Driver `369.49 WHQL`, zero CUDA Toolkit installed). All 5 test suites pass with **`RC=0`**:

| Verification Suite | Scope Verified on Silicon | Numerical Parity / Telemetry |
| :--- | :--- | :--- |
| **Core HAL, Allocator & Kernels (`test_kepler_core`)** | `sm_30` PTX 5.0 JIT (`0` register spills across all 32 kernels), non-multiple MatMul + fused Bias/GELU, Softmax/LayerNorm, FP16/BF16 roundtrip, 64 MB dual-GPU transfer | `MatMul: 1.67e-06`, `Softmax: 1.40e-09`, `LayerNorm: 4.77e-07`, Dual-GPU bit-exact |
| **PyTorch `2.16.0` (`test_torch_kepler.py`)** | `addmm`, `bmm`, `FP16 mm`, `Conv2d`, full autograd Transformer training (`KeplerAdamW`), and `4.50 GB` 72-layer dual-GPU sharding (`kepler:0 + kepler:1`) | `Conv2d: 7.15e-07`, **`0` compute CPU fallbacks**, `loss 1.4647 → 0.0596` |
| **Native TensorFlow `2.22.0` (`test_tf_kepler.py`)** | Native `/physical_device:KEPLER:0` & `:1` registration, forward `MatMul+BiasAdd+ReLU+Softmax`, `tf.GradientTape` + `tf.keras.optimizers.Adam` | `max_abs_err = 2.38e-07`, `1,340` native C-API launches, `loss 1.4284 → 0.0883` |
| **Unmodified Keras `3.16.0` (`test_keras3_torch_kepler.py`)** | Unmodified `keras.Sequential([LayerNormalization, 3× Dense])` via `KERAS_TORCH_DEVICE=kepler:0` | `585` native GPU ops, `loss 1.3503 → 0.0352` |
| **PTX `8.0` (`sm_80`) → `sm_30` Lowerer (`kepler-ptx-down`)** | Live execution of lowered `dp4a`, `f16x2`, `bf16`, `shfl.sync`, `activemask`, `bar.warp.sync`, and `cublasGemmEx(FP16)` | **`0` errors**, `--verify-jit` PASS |
| **`KeplerFG` (`test_kepler_fg`)** | 4-level Lucas-Kanade optical flow + bidirectional warp on secondary GK104 die (`1600×900` & `1920×1080`) | `EPE = 0.072 / 0.293 px`, `PSNR = 41.33 / 36.34 dB` |

---

## Quick Start

```bash
# Option A: One-command install (auto-discovers Python, PyTorch, and TensorFlow via CMake; zero CUDA Toolkit needed)
pip install --no-build-isolation .

# Option B: Direct CMake build (Windows MSVC or Linux GCC/Clang)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel

# 1. Inspect host CUDA driver, Kepler GPUs, compiled C++ shims, and framework plugins
kepler doctor

# 2. Run portable build/PTX lowerer checks + live Kepler silicon verification (when sm_3x GPU present)
kepler verify

# 3. Standalone PTX 8.x -> Kepler lowerer & live JIT verifier
kepler ptx-down kernel_sm80.ptx -o kernel_sm30.ptx --target sm_30 --verify-jit

# 4. Run official HuggingFace LLM benchmarks (1..N Kepler GPUs)
kepler bench --model gemma2
```

## Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Internal subsystem design & memory/execution model
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md) — Full Kepler family (`sm_30`, `sm_32`, `sm_35`, `sm_37`) compatibility matrix & honest live-test status
- [docs/ARCHITECTURE_VS_ZLUDA.md](docs/ARCHITECTURE_VS_ZLUDA.md) — Engineering teardown vs. ZLUDA, `PrivateUse1`, `PluggableDevice`/`PJRT`, and `NVK`, including remaining hardware & compiler limits
- [docs/ROADMAP.md](docs/ROADMAP.md) — Next-stage engineering upgrades (LLM FlashAttention/RoPE/INT4, SSA PTX compiler, TF Conv2D, Linux K80/780 Ti validation)
