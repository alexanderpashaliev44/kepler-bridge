"""
KeplerBridge PyTorch 2.16.0 PrivateUse1 Live-Silicon Verification Suite
Tests native GK104 execution, numerical parity, autograd training, FP16/BF16 storage,
and 8 GB dual-die sharding (kepler:0 + kepler:1) on NVIDIA GRID K2!
"""
import os
import sys
import time
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
import torch_kepler  # noqa: E402


def test_device_discovery_and_telemetry():
    assert torch_kepler.is_available(), "GRID K2 / Kepler GPU not available"
    n = torch_kepler.device_count()
    assert n >= 1
    for i in range(n):
        t = torch_kepler.temperature_c(i)
        vram = torch_kepler.total_vram_mb(i)
        print(f"  [kepler:{i}] {torch_kepler.get_device_name(i)} | VRAM={vram:.0f} MiB | Temp={t}C")
        assert vram >= 3500.0


def test_core_ops_parity():
    torch.manual_seed(42)
    torch_kepler.reset_op_counters()
    dev = torch.device("kepler:0")

    # 1. MatMul (including transposed B like nn.Linear!)
    a_cpu = torch.randn(197, 259)
    b_cpu = torch.randn(311, 259)
    bias_cpu = torch.randn(311)
    ref = torch.addmm(bias_cpu, a_cpu, b_cpu.t())
    out = torch.addmm(bias_cpu.to(dev), a_cpu.to(dev), b_cpu.to(dev).t()).cpu()
    err = (out - ref).abs().max().item()
    print(f"  PyTorch 2.x addmm (197x259 @ 259x311 + bias): max_abs_err={err:.2e}")
    assert err < 2e-4

    # 2. Batched MatMul (Attention QK^T)
    q_cpu = torch.randn(8, 64, 128)
    k_cpu = torch.randn(8, 128, 64)
    ref_bmm = torch.bmm(q_cpu, k_cpu)
    out_bmm = torch.bmm(q_cpu.to(dev), k_cpu.to(dev)).cpu()
    err_bmm = (out_bmm - ref_bmm).abs().max().item()
    print(f"  PyTorch 2.x bmm (8x64x128 @ 8x128x64): max_abs_err={err_bmm:.2e}")
    assert err_bmm < 2e-4

    # 3. Activations + Softmax + LayerNorm + RMSNorm
    x_cpu = torch.randn(16, 512)
    x_kb = x_cpu.to(dev)
    assert (torch.relu(x_kb).cpu() - torch.relu(x_cpu)).abs().max().item() < 1e-6
    assert (torch.nn.functional.gelu(x_kb, approximate="tanh").cpu() -
            torch.nn.functional.gelu(x_cpu, approximate="tanh")).abs().max().item() < 2e-4
    assert (torch.nn.functional.silu(x_kb).cpu() - torch.nn.functional.silu(x_cpu)).abs().max().item() < 2e-4
    assert (torch.softmax(x_kb, dim=-1).cpu() - torch.softmax(x_cpu, dim=-1)).abs().max().item() < 1e-5

    ln_w, ln_b = torch.randn(512), torch.randn(512)
    ref_ln = torch.nn.functional.layer_norm(x_cpu, (512,), ln_w, ln_b, 1e-5)
    out_ln = torch.nn.functional.layer_norm(x_kb, (512,), ln_w.to(dev), ln_b.to(dev), 1e-5).cpu()
    assert (out_ln - ref_ln).abs().max().item() < 2e-4

    # 4. FP16 & BF16 storage -> FP32 GK104 SMX compute!
    a16 = torch.randn(128, 128, dtype=torch.float16)
    b16 = torch.randn(128, 128, dtype=torch.float16)
    out16 = torch.mm(a16.to(dev), b16.to(dev)).cpu()
    ref16 = torch.mm(a16.float(), b16.float()).half()
    err16 = (out16.float() - ref16.float()).abs().max().item()
    print(f"  PyTorch 2.x FP16-storage mm on sm_30: max_abs_err={err16:.2e}")
    assert err16 < 5e-2

    # 5. Conv2d on GK104 (GPU im2col + SMX128x64 SGEMM)
    conv_cpu = nn.Conv2d(3, 16, kernel_size=3, padding=1)
    img_cpu = torch.randn(2, 3, 32, 32)
    ref_c = conv_cpu(img_cpu)
    conv_kb = nn.Conv2d(3, 16, kernel_size=3, padding=1).to(dev)
    conv_kb.load_state_dict({k: v.to(dev) for k, v in conv_cpu.state_dict().items()})
    out_c = conv_kb(img_cpu.to(dev)).cpu()
    err_c = (out_c - ref_c).abs().max().item()
    print(f"  PyTorch 2.x Conv2d (2x3x32x32 -> 16ch): max_abs_err={err_c:.2e}")
    assert err_c < 2e-4

    cnt = torch_kepler.op_counters()
    fb = torch_kepler.fallback_histogram()
    print(f"  Op telemetry: {cnt} | fallbacks={fb}")
    assert cnt["native_gpu_ops"] >= 9
    assert cnt["cpu_fallback_ops"] == 0, f"Unexpected CPU fallback in core ops: {fb}"


def test_autograd_transformer_training_on_k2():
    torch.manual_seed(7)
    dev = torch.device("kepler:0")
    torch_kepler.reset_op_counters()

    class TinyBlock(nn.Module):
        def __init__(self, d=256):
            super().__init__()
            self.ln = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, d * 2)
            self.fc2 = nn.Linear(d * 2, d)
            self.head = nn.Linear(d, 16)

        def forward(self, x):
            h = self.ln(x)
            h = torch.nn.functional.gelu(self.fc1(h), approximate="tanh")
            h = self.fc2(h) + x
            return self.head(h)

    model = TinyBlock(256).to(dev)
    opt = torch_kepler.KeplerAdamW(model.parameters(), lr=3e-3)
    x = torch.randn(64, 256, device=dev)
    y = torch.randn(64, 16, device=dev)

    losses = []
    for _ in range(12):
        opt.zero_grad()
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    torch_kepler.synchronize(0)
    cnt = torch_kepler.op_counters()
    fb = torch_kepler.fallback_histogram()
    print(f"  PyTorch 2.x Training Loss: start={losses[0]:.4f} -> end={losses[-1]:.4f} | Ops={cnt} | Fallbacks={fb}")
    assert losses[-1] < losses[0] * 0.5, f"Training loss did not converge: {losses}"
    # Verify ZERO compute ops fell back to CPU (only RNG init + scalar .item() readout allowed)
    compute_fallbacks = {k: v for k, v in fb.items() if k not in ("aten::normal_", "aten::_local_scalar_dense")}
    assert len(compute_fallbacks) == 0, f"Compute ops fell back to CPU: {compute_fallbacks}"


def test_dual_gpu_8gb_sharding_proof():
    if torch_kepler.device_count() < 2:
        pytest.skip("Requires 2 GK104 dies")

    torch_kepler.empty_cache()
    torch_kepler.reset_op_counters()

    # Build a 16-layer MLP (~5.0 GB total weights in FP32 -> IMPOSSIBLE on a single 4 GB GK104 die!)
    # Each Linear(8192, 8192) weight = 256 MB. 18 layers = 4,608 MB (4.5 GB) -> 2.25 GB on Die 0 + 2.25 GB on Die 1!
    dim = 4096  # 64 MB per layer -> 72 layers = 4.6 GB total across 2x 4 GB dies!
    layers = [nn.Linear(dim, dim, bias=False) for _ in range(72)]
    # Initialize lightly to avoid slow CPU RNG for 1.2B params
    with torch.no_grad():
        for l in layers:
            l.weight.fill_(1.0 / dim)

    pipe = torch_kepler.DualGpuPipeline(layers, split_idx=36)
    m0 = torch_kepler.memory_allocated(0) / (1024**3)
    m1 = torch_kepler.memory_allocated(1) / (1024**3)
    print(f"  8 GB Sharded Model Live VRAM: kepler:0={m0:.2f} GB + kepler:1={m1:.2f} GB = {m0+m1:.2f} GB TOTAL!")
    assert (m0 + m1) > 4.2, "Combined allocation should exceed single-die 4 GB limit!"

    x = torch.ones(64, dim, device="kepler:0")
    t0 = time.perf_counter()
    with torch.no_grad():
        out = pipe(x)
    torch_kepler.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    val = out.cpu().mean().item()
    cnt = torch_kepler.op_counters()
    print(f"  Sharded 4.5 GB Forward Pass (72 layers across BOTH GK104 dies): {dt:.1f} ms | mean={val:.4f} (expect 1.0) | peer_xfers={cnt['peer_transfers']}")
    assert abs(val - 1.0) < 1e-2
    assert cnt["peer_transfers"] >= 1

    del pipe, layers, x, out
    torch_kepler.empty_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", __file__]))
