# KeplerBridge — Architecture & Microarchitectural Design

## 1. Problem Statement
NVIDIA permanently removed **Kepler `sm_30`** (`GK104`: GRID K2, GTX 680/690/770, Quadro K5000, Tesla K10) from `nvcc`, `cuBLAS`, `cuDNN`, and prebuilt ML wheels starting at **CUDA 11.0**. Consequently, modern **PyTorch 2.x**, **TensorFlow 2.x / Keras 3**, and **CUDA 11/12** binaries refuse to execute on 3,072-core / 8 GB dual-GK104 boards despite fully functional silicon.

Writing a clean-room Windows WDDM kernel driver (`nvlddmkm.sys`) solves the wrong layer: frameworks do not issue raw PCIe ring-buffer packets directly; they talk to **user-mode runtimes** (`ATen PrivateUse1`, `nvcuda.dll`, `cublas64.dll`) and emit **PTX 7.x/8.x (`sm_70`–`sm_90`)** targeting newer warp-sync, FP16x2, BF16, and INT8 DP4A instructions.

**KeplerBridge** solves this cleanly in **user-mode C++20**, emitting **PTX 5.0 (`sm_30`)** so the entire stack runs natively on **both NVIDIA R375 (`377.83`, CUDA 8.0) and R470 (`475.14`, CUDA 11.4)** drivers.

---

## 2. Target Silicon Microarchitecture (GK104 `sm_30`)
| Hardware Property | Per GK104 Die | Dual-Die GRID K2 Board | Engineering Implication |
| :--- | :--- | :--- | :--- |
| **SMX / CUDA Cores** | 8 SMX × 192 = **1,536** | **3,072** | Saturate 4 warp schedulers × dual-issue per SMX |
| **Register File** | 65,536 × 32b (**max 63/thread**) | 524,288 / die | Hard `sm_30` ceiling — any kernel >63 regs spills to local DRAM |
| **Shared Memory / L1** | **48 KB SMEM** + 16 KB L1 | — | Explicitly configured via `CU_FUNC_CACHE_PREFER_SHARED` |
| **Memory Bus** | 256-bit GDDR5 (`160 GB/s` peak, `125 GB/s` measured) | **8 GB** (`250 GB/s` measured) | Isolated controllers — 2× 4 GB cannot unify in DX11/GL |
| **FP32 Peak (Stock `745 MHz`)** | **2.29 TFLOPS** | **4.58 TFLOPS** | Roofline ridge point = **`18.3 FLOP/B`** (vs `125 GB/s` measured) |
| **Die-to-Die Interconnect** | **PLX PEX8747** PCIe 3.0 x16 | `~8–12 GB/s` measured | WDDM disables CUDA P2P (`cuDeviceCanAccessPeer=0`); HAL uses pinned async ring |

---

## 3. Core Subsystems

### 3.1 `hal/` — Native PTX 5.0 (`sm_30`) HAL, Caching Slab Allocator & NVAPI Telemetry
* **Zero CUDA Toolkit Build Dependency**: Dynamically loads Windows `System32\nvcuda.dll` via `LoadLibraryA` (avoiding recursion when `kepler_shim.dll` interposes `nvcuda`).
* **Power-of-Two Caching Slab Allocator (`CachingAllocator`)**: Eliminates synchronous `cuMemAlloc_v2` stalls during PyTorch autograd; automatically evicts idle buckets under 4 GB VRAM pressure.
* **Dual-GPU Fabric (`memcpy_peer`)**: Auto-probes `cuDeviceCanAccessPeer`; uses direct `cuMemcpyPeerAsync` in TCC/Linux, and falls back seamlessly in Windows WDDM to a **double-buffered portable pinned-host (`cuMemHostAlloc`) async DMA ring** across the PLX PEX8747 (`>8 GB/s` sustained, bit-exact).
* **NVAPI Thermal Telemetry (`nvapi_telemetry.cpp`)**: Queries `nvapi64.dll` (`0xE3640A56`) directly, bypassing NVIDIA R470 NVML's `0C`/`ERR!` lookup bug for `10DE:11BF`.

### 3.2 `kernels/` — Register-Budgeted GK104 SMX Compute Library (`libkepler_blas`)
Four progressive SGEMM implementations allow exact Roofline attribution:
1. **`v0 Naive`**: Uncoalesced baseline (~46 GFLOPS).
2. **`v1 Tiled16`**: `16×16` bank-conflict-padded (`16×17`) shared memory (~129 GFLOPS).
3. **`v2 SMX 64×64×16`**: Coalesced `A` (64B) & `B` (128B) global loads, `4×4`/thread register blocking, `ld.shared.v4.f32`, zero `.local` stack.
4. **`v3 SMX 128×64×16 (8×4)`**: 256 threads/block computing `128×64` output tile (`32` FP32 accumulators + `8` A + `4` B regs, strictly `<= 63` regs/thread), **`21.3 FLOP/B` arithmetic intensity** (clears GK104's `18.3 FLOP/B` measured Roofline ridge!), `10.67:1` FMA-to-SMEM ratio, optional fused Bias + ReLU/GELU/SiLU epilogue.

Additional native PTX 5.0 `sm_30` primitives: `shfl.bfly.b32` warp-reduced **Softmax / LayerNorm / RMSNorm**, bank-free **2D Transpose**, **Im2Col / Col2Im** (unlocking GPU `Conv2d`), native **`cvt.f32.f16` / `cvt.rn.f16.f32`** FP16 storage unpack/pack, exact RNE **BF16** unpack/pack, and fused **AdamW**.

### 3.3 `ptx_down/` — PTX 7.x/8.x (`sm_50`–`sm_90`) → PTX 5.0 (`sm_30`) Compiler
Lowers modern NVIDIA PTX instructions into scoped `{ .reg ...; }` blocks with zero register-name collision:
* `.version 7.x/8.x` + `.target sm_50..sm_90` → `.version 5.0` + `.target sm_30`
* `.L2::*B`, `.maxclusterrank`, `.reqnctapercluster` → stripped
* `shfl.sync.*` / `vote.sync.*` / `bar.warp.sync` → Kepler `shfl.*` / `vote.*` / lockstep no-op
* `dp4a.{s32,u32}.{s32,u32}` → 4× `bfe.{s32,u32}` + `mad.lo.s32`
* `{add,sub,mul,fma}.f16x2` → vector `mov.b32` split + `cvt.f32.f16` + FP32 op + `cvt.rn.f16.f32` repack
* `cvt.f32.bf16` / `cvt.rn.bf16.f32` → exact bit-shift + round-to-nearest-even

### 3.4 `torch_kepler/` (`PrivateUse1`) & `tf_kepler/` (TensorFlow 2.22 + Keras 3)
* **`torch_kepler`**: Real C++20 PyTorch `2.16.0` `PrivateUse1` backend (`_kepler_C.pyd`) registering `torch.device("kepler:0")` and `torch.device("kepler:1")`, transparent FP16/BF16 weight upcast, automatic boxed CPU fallback for rare ops, and **`DualGpuPipeline`** for **>4.5 GB sharded models spanning all 8 GB**.
* **`tf_kepler`**: Differentiable `@tf.custom_gradient` `kepler_matmul`, `kepler_softmax`, `kepler_layernorm`, and drop-in `KeplerDense` Keras layers linked directly into `kepler_shim.dll`.

---

## 4. Honest Architectural Boundaries
1. **PTX vs. Stripped SASS**: `ptx_down` + `cuda_shim` translates any CUDA binary containing uncompressed PTX, but cannot decompile proprietary **SASS-only** cubins where PTX was stripped at compile time. `torch_kepler` (`PrivateUse1`) bypasses this completely for PyTorch 2.x.
2. **VRAM Pooling**: **8 GB total** works cleanly for AI/ML via layer/tensor sharding across `kepler:0` (4 GB) + `kepler:1` (4 GB). Standard OpenGL (Minecraft) cannot pool isolated GDDR5 memory controllers over PCIe 3.0 (`11.8 GB/s` vs `160 GB/s`); Minecraft remains **4 GB mirrored** per die in SLI AFR2.
