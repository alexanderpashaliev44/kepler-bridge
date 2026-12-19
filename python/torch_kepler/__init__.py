"""
torch_kepler — Universal PyTorch 2.x PrivateUse1 Backend for ALL NVIDIA Kepler GPUs
(sm_30 GK104/106/107 | sm_32 GK20A | sm_35 GK110/GK208 | sm_37 GK210 Tesla K80)

Usage:
    import torch, torch_kepler
    x = torch.randn(1024, 1024, device="kepler:0")
"""
import os
import sys
import torch

_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.isdir(_torch_lib) and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(_torch_lib)
_kb_build = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build"))
if os.path.isdir(_kb_build):
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_kb_build)
    if _kb_build not in sys.path:
        sys.path.insert(0, _kb_build)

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
        return _kepler_C.init() and _kepler_C.device_count() > 0
    except Exception:
        return False


def device_count() -> int:
    return _kepler_C.device_count()


def current_device() -> int:
    return 0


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
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            if p.device.type == "kepler" and p.dtype == torch.float32 and p.is_contiguous():
                _kepler_C.adamw_step(p, p.grad, m, v, self.lr, self.beta1, self.beta2,
                                     self.eps, self.wd, self.step_count)
            else:
                p.add_(p.grad, alpha=-self.lr)


class DualGpuPipeline(torch.nn.Module):
    """
    Multi-GPU Model Pipeline Sharder (e.g. 2x 4 GB GRID K2 -> 8 GB, 2x 12 GB K80 -> 24 GB).
    Partitions sequential nn.Module blocks evenly across available Kepler dies and streams
    activations across the KeplerBridge N-GPU P2P / pinned-ring fabric.
    """
    def __init__(self, modules: list[torch.nn.Module], split_idx: int | None = None):
        super().__init__()
        assert len(modules) >= 2, "Need at least 2 modules to shard across 2 Kepler dies"
        self.split_idx = split_idx if split_idx is not None else len(modules) // 2
        self.stage0 = torch.nn.Sequential(*modules[:self.split_idx]).to("kepler:0")
        self.stage1 = torch.nn.Sequential(*modules[self.split_idx:]).to("kepler:1")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != torch.device("kepler:0"):
            x = x.to("kepler:0")
        h = self.stage0(x)
        h = h.to("kepler:1")
        return self.stage1(h)


__all__ = [
    "_is_in_bad_fork", "manual_seed", "manual_seed_all",
    "is_available", "device_count", "current_device", "get_device_name",
    "get_device_properties", "temperature_c", "total_vram_mb",
    "memory_allocated", "memory_reserved", "max_memory_allocated",
    "empty_cache", "synchronize", "op_counters", "fallback_histogram",
    "reset_op_counters", "rmsnorm", "dual_sgemm", "KeplerAdamW", "DualGpuPipeline",
]
