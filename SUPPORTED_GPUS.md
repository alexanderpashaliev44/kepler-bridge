# Supported NVIDIA Kepler GPUs (`sm_30`, `sm_32`, `sm_35`, `sm_37`)

KeplerBridge dynamically probes every NVIDIA Compute Capability `3.x` device via the host CUDA Driver API (`nvcuda.dll` on Windows / `libcuda.so.1` on Linux), selects its hardware `KeplerArchProfile`, compiles PTX `5.0` kernels targeting the exact SM (`sm_30`, `sm_32`, `sm_35`, `sm_37`), and enables `ld.global.nc` read-only cache acceleration on `sm_32/35/37`.

> **Verification Honesty Standard:** GPUs are explicitly labeled either **Live-Verified (Silicon)** or **Architecturally Targeted (Community Verification Welcome)** — never conflated.

| Architecture | SM Target | Max Regs/Thread | Read-Only `ld.global.nc` | Max SMEM/SMX | Representative GPUs | Last Official NVIDIA Driver | Status |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **GK104** | `sm_30` | 63 | No | 48 KB | **NVIDIA GRID K2 (2× GK104, 8 GB)** | R367 (`369.49` unified w/ Fermi) / R470 (`475.14`) | **Live-Verified (Silicon)** |
| **GK104 / GK106 / GK107** | `sm_30` | 63 | No | 48 KB | GTX 650 / 650 Ti / 660 / 660 Ti / 670 / 680 / **690**, GTX 760 / 770, Quadro K600 / K2000 / K4000 / K5000, GRID K1, Tesla K10 | R470 (`475.14` Win / `470.256` Linux) | Architecturally Targeted (`sm_30` ISA-identical to GRID K2) |
| **GK20A** | `sm_32` | 255 | **Yes** | 48 KB | Tegra K1 (Jetson TK1) | L4T R21.8 | Architecturally Targeted |
| **GK110 / GK208** | `sm_35` | 255 | **Yes** | 48 KB | GTX 780 / 780 Ti, GTX Titan / Titan Black / Titan Z, GT 710 / 730 (GK208), Quadro K5200 / K6000, Tesla K20 / K20X / K40 | R470 (`475.14` Win / `470.256` Linux) | Architecturally Targeted (`ld.global.nc.v4.f32` path enabled) |
| **GK210** | `sm_37` | 255 | **Yes** | **112 KB** | **Tesla K80 (2× GK210, 24 GB VRAM)** | R470 (`475.14` Win / `470.256` Linux) | Architecturally Targeted (`ld.global.nc.v4.f32` + multi-GPU `DualGpuPipeline` 24 GB sharding) |

## Why Legacy Kepler GPUs Can Run PyTorch 2.16+, TensorFlow 2.22+, and Keras 3.16+

NVIDIA dropped `sm_30` in CUDA 11.0 (2020) and `sm_35/sm_37` in CUDA 12.0 (2023) purely in `nvcc` and prebuilt wheel binaries. The underlying Kepler hardware retains:
- Full IEEE-754 **FP32 & FP64** ALUs (`fma.rn.f32`), **INT32** ALUs, hardware **FP16 ↔ FP32 conversion (`cvt.f32.f16` / `cvt.rn.f16.f32`)**, hardware **warp shuffles (`shfl.bfly/down/up/idx`)**, hardware **FP32 atomics (`atom.global.add.f32`)**, and **48–112 KB/SMX** shared memory.
- Host driver PTX JIT (`cuModuleLoadDataEx`) supporting PTX `5.0` (R367 `369.49`), PTX `6.1` (R390), and PTX `6.5` (R470 `475.14`).

KeplerBridge builds directly on top of the host driver's PTX JIT with zero CUDA Toolkit dependency and plugs natively into modern framework C++ extension points (`PrivateUse1` for PyTorch 2.x, `PluggableDevice` StreamExecutor + Kernel C API for TensorFlow 2.x, `KERAS_TORCH_DEVICE` for Keras 3.x).
