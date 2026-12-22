"""
CMake build hook for `pip install .` / `pip install --no-build-isolation -e .`
Compiles kepler_shim, kepler-ptx-down, and optional _kepler_C (PyTorch) /
tf_kepler_plugin (TensorFlow) via CMake and bundles them inside `kepler_bins/`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str):
        super().__init__(name, sources=[])


class CMakeBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        root_dir = Path(__file__).resolve().parent
        build_temp = Path(self.build_temp).resolve()
        build_temp.mkdir(parents=True, exist_ok=True)

        pkg_bins_src = root_dir / "python" / "kepler_bins"
        pkg_bins_src.mkdir(parents=True, exist_ok=True)
        init_py = pkg_bins_src / "__init__.py"
        if not init_py.exists():
            init_py.write_text('"""Bundled KeplerBridge native C++20 runtime binaries."""\n', encoding="utf-8")

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        target_bins_dir = ext_fullpath.parent
        target_bins_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(init_py, target_bins_dir / "__init__.py")

        cfg = "Release"
        cmake_args = [
            "cmake",
            "-S", str(root_dir),
            "-B", str(build_temp),
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DKEPLER_BIN_OUT_DIR={target_bins_dir}",
        ]
        subprocess.check_call(cmake_args)
        subprocess.check_call(["cmake", "--build", str(build_temp), "--config", cfg, "--parallel"])

        # Mirror compiled binaries into python/kepler_bins for editable (-e) installs
        for item in target_bins_dir.iterdir():
            if item.is_file() and item.suffix.lower() in {".dll", ".pyd", ".so", ".exe", ""}:
                shutil.copy2(item, pkg_bins_src / item.name)


setup(
    ext_modules=[CMakeExtension("kepler_bins._native")],
    cmdclass={"build_ext": CMakeBuildExt},
)
