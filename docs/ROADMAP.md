# KeplerBridge — Future Upgrades Roadmap

## 1. Native LLM Inference Engine (Llama-3 / Gemma-2 / Qwen-2.5)
- Native PTX 5.0 kernels for **RoPE**, **tiled online-softmax FlashAttention-1**, **weight-only INT4/INT8 dequant-in-register GEMV**, and **static KV-cache** scatter/gather.
- Target: zero-CPU-fallback multi-GPU autoregressive decode across 8 GB (`GRID K2`, dual `GTX 680/770`) and 24 GB (`Tesla K80`) Kepler systems with reproducible `tok/s` benchmarks.

## 2. SSA / CFG PTX Compiler (`ptx_down` v2)
- Upgrade `src/ptx_down/ptx_down.cpp` from pattern/line-based lowering to a proper tokenizer + AST + register-liveness pass (ZLUDA-style IR) so arbitrary `nvcc`-emitted CUDA 12 PTX lowers cleanly without virtual-register collisions.
- Expand `kepler_shim.dll` exports (`cuMemAllocAsync`, `cuGraph*`, `cublasLtMatmul`).

## 3. TensorFlow `PluggableDevice` Op Expansion + Linux `sm_35/37` Silicon Validation
- Add native C-API kernels for `Conv2D` (+ backprop), `FusedBatchNormV3`, `MaxPool`, `GatherV2` / `ResourceGather`, and arbitrary-axis reductions.
- Verify Linux `libcuda.so.1` / `libnvidia-ml.so.1` builds on physical `sm_35` (`GTX 780 Ti` / `Tesla K40`) and `sm_37` (`Tesla K80`) hardware.

## 4. Architecture-Specific Kernel Tuning (`sm_35` / `sm_37`)
- `sm_35/37` `128×128` 2D register-blocked matrix multiplication leveraging `255 regs/thread`, `112 KB SMEM` (GK210/K80), and `ld.global.nc.v4.f32`.
- Validate throughput strictly via canonical community workloads (HuggingFace `transformers` `tok/s`, official **MLPerf** / **MLPerf Tiny** models, and standard vision training benchmarks).

## 5. Distribution & Ergonomics
- `pip`-installable wheels with automatic TensorFlow plugin discovery (`tensorflow-plugins/`).
- End-to-end training & sharded inference examples (CIFAR-10 ResNet, multi-GPU GPT-2/Gemma-2, unmodified Keras 3).
