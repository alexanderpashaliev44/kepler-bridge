"""
torch_kepler — Universal PyTorch 2.x PrivateUse1 Backend for ALL NVIDIA Kepler GPUs
(sm_30 GK104/106/107 | sm_32 GK20A | sm_35 GK110/GK208 | sm_37 GK210 Tesla K80)

Usage:
    import torch, torch_kepler
    x = torch.randn(1024, 1024, device="kepler:0")
"""
from __future__ import annotations

import os
import sys
import torch

_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.isdir(_torch_lib) and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_torch_lib)

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_DIRS = [
    os.path.abspath(os.path.join(_HERE, "..", "kepler_bins")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "build", "bin")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "build", "Release")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "build")),
]
for _d in _CANDIDATE_DIRS:
    if os.path.isdir(_d):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_d)
        if _d not in sys.path:
            sys.path.insert(0, _d)

import _kepler_C  # noqa: E402

# Register custom "kepler" device module cleanly inside PyTorch 2.x PrivateUse1!
torch.utils.rename_privateuse1_backend("kepler")
torch._register_device_module("kepler", sys.modules[__name__])


def _is_in_bad_fork() -> bool:
    return False


def manual_seed(seed: int) -> None:
    torch.default_generator.manual_seed(int(seed))


def manual_seed_all(seed: int) -> None:
    torch.default_generator.manual_seed(int(seed))


def is_available() -> bool:
    try:
        return bool(_kepler_C.init()) and _kepler_C.device_count() > 0
    except Exception:
        return False


def device_count() -> int:
    try:
        return int(_kepler_C.device_count())
    except Exception:
        return 0


def current_device() -> int:
    return int(_kepler_C.current_device())


def set_device(device: int | torch.device) -> None:
    idx = device.index if isinstance(device, torch.device) else int(device)
    _kepler_C.set_device(int(idx or 0))


def get_device_name(device: int = 0) -> str:
    return _kepler_C.device_name(device)


def get_device_properties(device: int = 0) -> dict:
    return _kepler_C.device_arch_info(device)


def temperature_c(device: int = 0) -> int:
    return _kepler_C.temp_c(device)


def total_vram_mb(device: int = 0) -> float:
    return _kepler_C.total_vram(device) / (1024.0 * 1024.0)


def memory_allocated(device: int = 0) -> int:
    return _kepler_C.allocated_bytes(device)


def memory_reserved(device: int = 0) -> int:
    return _kepler_C.reserved_bytes(device)


def max_memory_allocated(device: int = 0) -> int:
    return _kepler_C.peak_bytes(device)


def empty_cache(device: int = -1) -> None:
    if device < 0:
        for d in range(device_count()):
            _kepler_C.empty_cache(d)
    else:
        _kepler_C.empty_cache(device)


def synchronize(device: int = -1) -> None:
    if device < 0:
        _kepler_C.synchronize_all()
    else:
        _kepler_C.synchronize(device)


def op_counters() -> dict:
    return _kepler_C.op_counters()


def fallback_histogram() -> dict:
    return _kepler_C.fallback_histogram()


def reset_op_counters() -> None:
    _kepler_C.reset_op_counters()


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _kepler_C.rmsnorm(x, weight, eps)


def dual_sgemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _kepler_C.dual_sgemm(a, b)


class KeplerAdamW:
    """On-GPU fused AdamW optimizer backed by native PTX 5.0 adamw_step kernel."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.step_count = 0
        self.m = [torch.zeros_like(p, memory_format=torch.contiguous_format) for p in self.params]
        self.v = [torch.zeros_like(p, memory_format=torch.contiguous_format) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            if p.device.type == "kepler" and p.dtype == torch.float32:
                g_contig = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                if p.is_contiguous():
                    _kepler_C.adamw_step(p, g_contig, m, v, self.lr, self.beta1, self.beta2,
                                         self.eps, self.wd, self.step_count)
                else:
                    p_tmp = p.contiguous()
                    _kepler_C.adamw_step(p_tmp, g_contig, m, v, self.lr, self.beta1, self.beta2,
                                         self.eps, self.wd, self.step_count)
                    p.copy_(p_tmp)
            else:
                # Non-Kepler / non-FP32 fallback still runs full AdamW math (never silent SGD!)
                m.mul_(self.beta1).add_(p.grad, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(p.grad, p.grad, value=1.0 - self.beta2)
                bc1 = 1.0 - (self.beta1 ** self.step_count)
                bc2 = 1.0 - (self.beta2 ** self.step_count)
                if self.wd != 0.0:
                    p.mul_(1.0 - self.lr * self.wd)
                denom = (v.sqrt() / (bc2 ** 0.5)).add_(self.eps)
                p.addcdiv_(m, denom, value=-self.lr / bc1)


class KeplerPipeline(torch.nn.Module):
    """
    1..N GPU Model Pipeline Sharder (supports single GTX 680/780 Ti/Titan/K40 AND
    multi-die 2x 4 GB GRID K2 -> 8 GB, 2x 12 GB Tesla K80 -> 24 GB, or N-GPU nodes).
    Partitions sequential nn.Module blocks evenly across `num_devices` Kepler GPUs.
    """
    def __init__(self, modules: list[torch.nn.Module], split_idx: int | None = None, num_devices: int | None = None):
        super().__init__()
        assert len(modules) >= 1, "KeplerPipeline requires at least 1 module"
        avail = max(1, device_count())
        self.num_devices = min(avail, num_devices) if num_devices is not None else avail
        self.stages = torch.nn.ModuleList()
        self.stage_devices: list[torch.device] = []

        if self.num_devices == 1 or len(modules) == 1:
            dev = torch.device("kepler:0")
            self.stages.append(torch.nn.Sequential(*modules).to(dev))
            self.stage_devices.append(dev)
        elif self.num_devices == 2 and split_idx is not None:
            d0, d1 = torch.device("kepler:0"), torch.device("kepler:1")
            self.stages.append(torch.nn.Sequential(*modules[:split_idx]).to(d0))
            self.stages.append(torch.nn.Sequential(*modules[split_idx:]).to(d1))
            self.stage_devices.extend([d0, d1])
        else:
            n_mod = len(modules)
            for i in range(self.num_devices):
                lo = (i * n_mod) // self.num_devices
                hi = ((i + 1) * n_mod) // self.num_devices
                if lo >= hi:
                    continue
                dev = torch.device(f"kepler:{i}")
                self.stages.append(torch.nn.Sequential(*modules[lo:hi]).to(dev))
                self.stage_devices.append(dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for stage, dev in zip(self.stages, self.stage_devices):
            if h.device != dev:
                h = h.to(dev)
            h = stage(h)
        return h


# Backwards-compatible alias
DualGpuPipeline = KeplerPipeline


__all__ = [
    "_is_in_bad_fork", "manual_seed", "manual_seed_all",
    "is_available", "device_count", "current_device", "set_device",
    "get_device_name", "get_device_properties", "temperature_c", "total_vram_mb",
    "memory_allocated", "memory_reserved", "max_memory_allocated",
    "empty_cache", "synchronize", "op_counters", "fallback_histogram",
    "reset_op_counters", "rmsnorm", "dual_sgemm", "KeplerAdamW",
    "KeplerPipeline", "DualGpuPipeline",
]
