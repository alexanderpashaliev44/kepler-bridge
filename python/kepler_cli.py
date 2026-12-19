"""
KeplerBridge CLI (`kepler doctor` | `kepler bench` | `kepler verify`)
Hardware diagnostics, driver capability inspection, and live verification across
all NVIDIA Kepler GPUs (sm_30, sm_32, sm_35, sm_37).
"""
import argparse
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))


def cmd_doctor(_args):
    import torch
    import torch_kepler

    print("=== KeplerBridge System Doctor ===")
    print(f"OS             : {platform.platform()}")
    print(f"Python         : {platform.python_version()}")
    print(f"PyTorch        : {torch.__version__} (PrivateUse1 -> 'kepler')")
    print(f"Kepler Ready   : {torch_kepler.is_available()} ({torch_kepler.device_count()} device(s))")

    for i in range(torch_kepler.device_count()):
        p = torch_kepler.get_device_properties(i)
        print(
            f"  [kepler:{i}] {p['name']} | {p['arch_codename']} | PCI={p['pci_bus_str']} | "
            f"SMs={p['sm_count']} | Core={p['clock_mhz']:.0f} MHz | Mem={p['mem_clock_mhz']:.0f} MHz | "
            f"VRAM={p['total_vram_mb']:.0f} MiB | MaxRegs={p['max_regs_per_thread']} | "
            f"ldg.nc={p['has_ldg_ro_cache']} | PTX={p['max_ptx_version']} | "
            f"CUDA_Drv={p['driver_version']} | Temp={p['temp_c']}C | P2P={p['p2p_capable']}"
        )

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


def cmd_verify(_args):
    tests = [
        os.path.join(ROOT, "tests", "test_torch_kepler.py"),
        os.path.join(ROOT, "tests", "test_tf_kepler.py"),
        os.path.join(ROOT, "tests", "test_keras3_torch_kepler.py"),
    ]
    rc = 0
    for t in tests:
        print(f"\n>>> Running {os.path.basename(t)}")
        p = subprocess.run([sys.executable, "-m", "pytest", "-s", t])
        rc |= p.returncode
    return rc


def cmd_bench(args):
    script = os.path.join(ROOT, "benchmarks", "run_roofline.py" if args.suite == "roofline" else "run_official_suite.py")
    cmd = [sys.executable, script]
    if args.suite == "official" and args.tag:
        cmd.append(args.tag)
    return subprocess.run(cmd).returncode


def main():
    ap = argparse.ArgumentParser(prog="kepler", description="KeplerBridge Universal Kepler GPU CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Inspect detected Kepler GPUs, arch profiles, and framework plugins")
    sub.add_parser("verify", help="Run full PyTorch 2.x + Native TF 2.x PluggableDevice + Keras 3 live tests")
    bp = sub.add_parser("bench", help="Run roofline or official third-party benchmark suite")
    bp.add_argument("--suite", choices=["roofline", "official"], default="roofline")
    bp.add_argument("--tag", default="stock_745mhz")
    args = ap.parse_args()

    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "verify":
        raise SystemExit(cmd_verify(args))
    if args.cmd == "bench":
        raise SystemExit(cmd_bench(args))


if __name__ == "__main__":
    main()
