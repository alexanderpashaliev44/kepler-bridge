"""
KeplerBridge CLI (`kepler doctor` | `kepler ptx-down` | `kepler verify` | `kepler bench`)
Hardware diagnostics, standalone PTX 8.x -> Kepler lowering, and live verification
across all NVIDIA Kepler GPUs (sm_30, sm_32, sm_35, sm_37).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

BIN_CANDIDATES = [
    os.path.join(HERE, "kepler_bins"),
    os.path.join(ROOT, "build", "bin"),
    os.path.join(ROOT, "build", "Release"),
    os.path.join(ROOT, "build"),
]


def _find_bin(names: list[str]) -> str | None:
    for d in BIN_CANDIDATES:
        for nm in names:
            p = os.path.join(d, nm)
            if os.path.isfile(p):
                return p
    return None


def _probe_host_cuda_driver() -> str:
    dll_names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    for nm in dll_names:
        try:
            c = ctypes.WinDLL(nm) if sys.platform == "win32" else ctypes.CDLL(nm)
            if c.cuInit(0) != 0:
                continue
            ver = ctypes.c_int(0)
            c.cuDriverGetVersion(ctypes.byref(ver))
            cnt = ctypes.c_int(0)
            c.cuDeviceGetCount(ctypes.byref(cnt))
            gpus = []
            for i in range(cnt.value):
                dev = ctypes.c_int(0)
                c.cuDeviceGet(ctypes.byref(dev), i)
                buf = ctypes.create_string_buffer(128)
                c.cuDeviceGetName(buf, 128, dev.value)
                maj, mn = ctypes.c_int(0), ctypes.c_int(0)
                c.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev.value)
                c.cuDeviceGetAttribute(ctypes.byref(mn), 76, dev.value)
                gpus.append(f"{buf.value.decode('utf-8', 'ignore')} (sm_{maj.value}{mn.value})")
            vstr = f"{ver.value // 1000}.{(ver.value % 1000) // 10}"
            return f"CUDA Driver API {vstr} ({nm}) | Host GPUs: {', '.join(gpus) if gpus else 'none'}"
        except Exception:
            continue
    return "No NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1) detected on host"


def cmd_doctor(_args) -> int:
    print("=== KeplerBridge System Doctor ===")
    print(f"OS             : {platform.platform()}")
    print(f"Python         : {platform.python_version()}")
    print(f"Host Driver    : {_probe_host_cuda_driver()}")

    shim_names = ["kepler_shim.dll"] if sys.platform == "win32" else ["libkepler_shim.so", "kepler_shim.so"]
    shim_path = _find_bin(shim_names)
    ptx_names = ["kepler-ptx-down.exe"] if sys.platform == "win32" else ["kepler-ptx-down"]
    ptx_path = _find_bin(ptx_names)
    print(f"C++ CUDA Shim  : {shim_path if shim_path else 'not built (run `pip install .` or `cmake --build build`)'}")
    print(f"PTX Lower CLI  : {ptx_path if ptx_path else 'not built'}")

    try:
        import torch
        import torch_kepler
        avail = torch_kepler.is_available()
        ndev = torch_kepler.device_count()
        print(f"PyTorch        : {torch.__version__} (PrivateUse1 -> 'kepler') | Kepler Ready={avail} ({ndev} sm_3x device(s))")
        for i in range(ndev):
            p = torch_kepler.get_device_properties(i)
            print(
                f"  [kepler:{i}] {p['name']} | {p['arch_codename']} | PCI={p['pci_bus_str']} | "
                f"SMs={p['sm_count']} | Core={p['clock_mhz']:.0f} MHz | Mem={p['mem_clock_mhz']:.0f} MHz | "
                f"VRAM={p['total_vram_mb']:.0f} MiB | MaxRegs={p['max_regs_per_thread']} | "
                f"ldg.nc={p['has_ldg_ro_cache']} | PTX={p['max_ptx_version']} | Temp={p['temp_c']}C"
            )
    except Exception as e:
        print(f"PyTorch        : unavailable ({e})")

    try:
        import tensorflow as tf
        import tf_kepler
        devs = tf.config.list_physical_devices("KEPLER")
        print(f"TensorFlow     : {tf.__version__} | Native PluggableDevice={tf_kepler.native_plugin_loaded()} | Devices={[d.name for d in devs]}")
    except Exception as e:
        print(f"TensorFlow     : unavailable ({e})")

    try:
        import keras
        print(f"Keras          : {keras.__version__} (supports KERAS_BACKEND=torch + KERAS_TORCH_DEVICE=kepler:0)")
    except Exception as e:
        print(f"Keras          : unavailable ({e})")
    return 0


def cmd_ptx_down(args) -> int:
    ptx_names = ["kepler-ptx-down.exe"] if sys.platform == "win32" else ["kepler-ptx-down"]
    exe = _find_bin(ptx_names)
    if not exe:
        print("Error: kepler-ptx-down binary not found. Run `pip install .` or `cmake --build build` first.", file=sys.stderr)
        return 1
    cmd = [exe, args.input]
    if args.output:
        cmd.extend(["-o", args.output])
    if args.target:
        cmd.extend(["--target", args.target])
    if args.verify_jit:
        cmd.append("--verify-jit")
    return subprocess.run(cmd).returncode


def cmd_verify(_args) -> int:
    portable_test = os.path.join(ROOT, "tests", "test_portable_build_and_ptx.py")
    tests = [portable_test] if os.path.isfile(portable_test) else []
    try:
        import torch_kepler
        if torch_kepler.is_available():
            for nm in ("test_torch_kepler.py", "test_tf_kepler.py", "test_keras3_torch_kepler.py"):
                p = os.path.join(ROOT, "tests", nm)
                if os.path.isfile(p):
                    tests.append(p)
    except Exception:
        pass

    if not tests:
        print("No test files located under repo root.", file=sys.stderr)
        return 1

    rc = 0
    for t in tests:
        print(f"\n>>> Running {os.path.basename(t)}")
        p = subprocess.run([sys.executable, t])
        rc |= p.returncode
    return rc


def cmd_bench(args) -> int:
    script_map = {
        "gemma2": os.path.join(ROOT, "benchmarks", "run_official_gemma2_2b_8gb.py"),
        "gpt2xl": os.path.join(ROOT, "benchmarks", "run_official_gpt2xl_8gb.py"),
    }
    script = script_map[args.model]
    if not os.path.isfile(script):
        print(f"Benchmark script not found: {script}", file=sys.stderr)
        return 1
    return subprocess.run([sys.executable, script]).returncode


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="kepler", description="KeplerBridge Universal Kepler GPU CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Inspect host CUDA driver, Kepler GPUs, C++ shims, and framework plugins")
    sub.add_parser("verify", help="Run portable build/PTX lowerer checks + live Kepler silicon tests (when present)")

    pp = sub.add_parser("ptx-down", help="Lower CUDA 11/12 PTX 7.x/8.x or LZ4 fatbins to Kepler PTX 5.0/6.5")
    pp.add_argument("input", help="Input .ptx or .cubin/.fatbin file")
    pp.add_argument("-o", "--output", default=None, help="Output .ptx path")
    pp.add_argument("--target", default="sm_35", help="Target Kepler SM (sm_30, sm_32, sm_35, sm_37)")
    pp.add_argument("--verify-jit", action="store_true", help="Verify lowered PTX compiles via host CUDA driver")

    bp = sub.add_parser("bench", help="Run official HuggingFace LLM benchmark on 1..N Kepler GPUs")
    bp.add_argument("--model", choices=["gemma2", "gpt2xl"], default="gemma2")

    args = ap.parse_args(argv)
    if args.cmd == "doctor":
        raise SystemExit(cmd_doctor(args))
    if args.cmd == "ptx-down":
        raise SystemExit(cmd_ptx_down(args))
    if args.cmd == "verify":
        raise SystemExit(cmd_verify(args))
    if args.cmd == "bench":
        raise SystemExit(cmd_bench(args))


if __name__ == "__main__":
    main()
