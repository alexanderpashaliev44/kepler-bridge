"""
tf_kepler — Native TensorFlow 2.22+ PluggableDevice & Keras 3 GPU Stack for NVIDIA Kepler
(sm_30 GK104/106/107 | sm_32 GK20A | sm_35 GK110/GK208 | sm_37 GK210 Tesla K80)

Provides TWO real execution paths (zero fakes):
  1. Native TensorFlow PluggableDevice C++ Plugin (`tf_kepler_plugin.dll` / `libtf_kepler_plugin.so`):
     Implements the official TensorFlow StreamExecutor C API (`SE_InitPlugin`) and
     C Kernel API (`TF_InitKernel`) — registering `/device:KEPLER:0..N`!
  2. Cross-platform `kepler_shim` helpers (`kepler_matmul`, `KeplerDense`, `kepler_softmax`,
     `kepler_layernorm`) supporting both Windows and Linux.
"""
from __future__ import annotations

import ctypes
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.python.framework import load_library as _tf_load_lib

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_DIRS = [
    os.path.abspath(os.path.join(_HERE, "..", "kepler_bins")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "build", "bin")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "build", "Release")),
    os.path.abspath(os.path.join(_HERE, "..", "..", "build")),
]

_SHIM_NAMES = ["kepler_shim.dll"] if sys.platform == "win32" else ["libkepler_shim.so", "kepler_shim.so"]
_TF_PLUGIN_NAMES = ["tf_kepler_plugin.dll"] if sys.platform == "win32" else ["libtf_kepler_plugin.so", "tf_kepler_plugin.so"]


def _find_binary(names: list[str]) -> str | None:
    for d in _CANDIDATE_DIRS:
        for nm in names:
            cand = os.path.join(d, nm)
            if os.path.isfile(cand):
                return cand
    return None


_lib = None
_plugin_lib = None
_plugin_loaded = False
_plugin_error = ""


def load_native_plugin() -> bool:
    """Load the native C++ TensorFlow PluggableDevice shared library (registers /device:KEPLER:*)."""
    global _plugin_loaded, _plugin_lib, _plugin_error
    if _plugin_loaded:
        return True
    plugin_path = _find_binary(_TF_PLUGIN_NAMES)
    if not plugin_path:
        _plugin_error = f"{_TF_PLUGIN_NAMES[0]} not found in {_CANDIDATE_DIRS}"
        return False
    try:
        pdir = os.path.dirname(plugin_path)
        if hasattr(os, "add_dll_directory") and os.path.isdir(pdir):
            os.add_dll_directory(pdir)
        _tf_load_lib.load_pluggable_device_library(plugin_path)
        _plugin_lib = ctypes.CDLL(plugin_path)
        _plugin_lib.kb_tf_plugin_kernel_calls.restype = ctypes.c_uint64
        _plugin_lib.kb_tf_plugin_reset_calls.restype = None
        _plugin_loaded = True
        return True
    except Exception as e:
        _plugin_error = str(e)
        return False


load_native_plugin()


def native_plugin_loaded() -> bool:
    return _plugin_loaded


def native_plugin_error() -> str:
    return _plugin_error


def native_kernel_calls() -> int:
    if _plugin_lib is None:
        return 0
    return int(_plugin_lib.kb_tf_plugin_kernel_calls())


def reset_native_kernel_calls() -> None:
    if _plugin_lib is not None:
        _plugin_lib.kb_tf_plugin_reset_calls()


def _load():
    global _lib
    if _lib is not None:
        return _lib
    dll_path = _find_binary(_SHIM_NAMES)
    if not dll_path:
        raise FileNotFoundError(f"{_SHIM_NAMES[0]} not found in {_CANDIDATE_DIRS}")
    pdir = os.path.dirname(dll_path)
    if hasattr(os, "add_dll_directory") and os.path.isdir(pdir):
        os.add_dll_directory(pdir)
    _lib = ctypes.CDLL(dll_path)

    _lib.kb_init.restype = ctypes.c_int
    _lib.kb_device_count.restype = ctypes.c_int
    _lib.kb_device_temp_c.argtypes = [ctypes.c_int]
    _lib.kb_device_temp_c.restype = ctypes.c_int
    _lib.kb_alloc.argtypes = [ctypes.c_int, ctypes.c_size_t]
    _lib.kb_alloc.restype = ctypes.c_uint64
    _lib.kb_free.argtypes = [ctypes.c_int, ctypes.c_uint64]
    _lib.kb_htod.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    _lib.kb_dtoh.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    _lib.kb_sync.argtypes = [ctypes.c_int]
    _lib.kb_sgemm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
    ]
    _lib.kb_sgemm_dual_host.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    _lib.kb_softmax_row.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    _lib.kb_layernorm_row.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    _lib.kb_gelu.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
    _lib.kb_relu.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]

    if _lib.kb_init() != 1:
        raise RuntimeError("KeplerBridge HAL failed to initialize (no Kepler sm_3x GPU active)")
    return _lib


def is_available() -> bool:
    try:
        return _load().kb_device_count() > 0
    except Exception:
        return False


def device_count() -> int:
    try:
        return int(_load().kb_device_count())
    except Exception:
        return 0


def temperature_c(dev: int = 0) -> int:
    return _load().kb_device_temp_c(dev)


def _gpu_sgemm_np(A: np.ndarray, B: np.ndarray, bias: np.ndarray | None = None,
                  act: int = 0, dev: int = 0, dual: bool = False) -> np.ndarray:
    lib = _load()
    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, f"Shape mismatch: {A.shape} @ {B.shape}"
    C = np.empty((M, N), dtype=np.float32)

    if dual and bias is None and act == 0 and lib.kb_device_count() >= 2:
        lib.kb_sgemm_dual_host(M, N, K, A.ctypes.data, B.ctypes.data, C.ctypes.data, 3)
        return C

    dA = lib.kb_alloc(dev, A.nbytes)
    dB = lib.kb_alloc(dev, B.nbytes)
    dC = lib.kb_alloc(dev, C.nbytes)
    dBias = 0
    try:
        lib.kb_htod(dev, dA, A.ctypes.data, A.nbytes)
        lib.kb_htod(dev, dB, B.ctypes.data, B.nbytes)
        if bias is not None:
            b = np.ascontiguousarray(bias, dtype=np.float32)
            dBias = lib.kb_alloc(dev, b.nbytes)
            lib.kb_htod(dev, dBias, b.ctypes.data, b.nbytes)
        lib.kb_sgemm(dev, 0, 0, M, N, K, 1.0, dA, K, dB, N, 0.0, dC, N, 3, dBias, act)
        lib.kb_sync(dev)
        lib.kb_dtoh(dev, C.ctypes.data, dC, C.nbytes)
    finally:
        lib.kb_free(dev, dA)
        lib.kb_free(dev, dB)
        lib.kb_free(dev, dC)
        if dBias:
            lib.kb_free(dev, dBias)
    return C


@tf.custom_gradient
def kepler_matmul(A: tf.Tensor, B: tf.Tensor):
    """Differentiable MatMul: uses native /device:KEPLER:0 when plugin loaded, or dual-GPU split-M."""
    use_dual = (A.shape[0] is not None and A.shape[0] >= 1024 and device_count() >= 2)
    if _plugin_loaded and not use_dual:
        with tf.device("/KEPLER:0"):
            y = tf.matmul(A, B)

        def grad_native(dy):
            with tf.device("/KEPLER:0"):
                dA = tf.matmul(dy, B, transpose_b=True)
                dB = tf.matmul(A, dy, transpose_a=True)
            return dA, dB

        return y, grad_native

    out_np = _gpu_sgemm_np(A.numpy(), B.numpy(), dev=0, dual=use_dual)
    y = tf.convert_to_tensor(out_np, dtype=tf.float32)

    def grad(dy):
        dy_np = dy.numpy()
        dA = _gpu_sgemm_np(dy_np, B.numpy().T, dev=0)
        dB = _gpu_sgemm_np(A.numpy().T, dy_np, dev=0)
        return tf.convert_to_tensor(dA, dtype=tf.float32), tf.convert_to_tensor(dB, dtype=tf.float32)

    return y, grad


def kepler_softmax(x: tf.Tensor, dev: int = 0) -> tf.Tensor:
    if _plugin_loaded:
        with tf.device(f"/KEPLER:{dev}"):
            return tf.nn.softmax(x, axis=-1)
    lib = _load()
    arr = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    orig_shape = arr.shape
    cols = orig_shape[-1]
    rows = arr.size // cols
    out = np.empty_like(arr)
    dx = lib.kb_alloc(dev, arr.nbytes)
    do = lib.kb_alloc(dev, out.nbytes)
    try:
        lib.kb_htod(dev, dx, arr.ctypes.data, arr.nbytes)
        lib.kb_softmax_row(dev, dx, do, rows, cols)
        lib.kb_sync(dev)
        lib.kb_dtoh(dev, out.ctypes.data, do, out.nbytes)
    finally:
        lib.kb_free(dev, dx)
        lib.kb_free(dev, do)
    return tf.convert_to_tensor(out.reshape(orig_shape), dtype=tf.float32)


def kepler_layernorm(x: tf.Tensor, gamma: tf.Tensor, beta: tf.Tensor, eps: float = 1e-5, dev: int = 0) -> tf.Tensor:
    lib = _load()
    arr = np.ascontiguousarray(x.numpy(), dtype=np.float32)
    g = np.ascontiguousarray(gamma.numpy(), dtype=np.float32)
    b = np.ascontiguousarray(beta.numpy(), dtype=np.float32)
    cols = arr.shape[-1]
    rows = arr.size // cols
    out = np.empty_like(arr)
    dx = lib.kb_alloc(dev, arr.nbytes)
    dg = lib.kb_alloc(dev, g.nbytes)
    db = lib.kb_alloc(dev, b.nbytes)
    do = lib.kb_alloc(dev, out.nbytes)
    try:
        lib.kb_htod(dev, dx, arr.ctypes.data, arr.nbytes)
        lib.kb_htod(dev, dg, g.ctypes.data, g.nbytes)
        lib.kb_htod(dev, db, b.ctypes.data, b.nbytes)
        lib.kb_layernorm_row(dev, dx, dg, db, do, rows, cols, float(eps))
        lib.kb_sync(dev)
        lib.kb_dtoh(dev, out.ctypes.data, do, out.nbytes)
    finally:
        lib.kb_free(dev, dx); lib.kb_free(dev, dg); lib.kb_free(dev, db); lib.kb_free(dev, do)
    return tf.convert_to_tensor(out, dtype=tf.float32)


class KeplerDense(tf.keras.layers.Layer):
    """Drop-in Keras 3 / TF 2.x Dense layer running on native /device:KEPLER:* silicon."""
    def __init__(self, units: int, activation: str | None = None, device: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.act_name = activation
        self.device = device

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.w = self.add_weight(shape=(in_dim, self.units), initializer="glorot_uniform", trainable=True, name="kernel")
        self.b = self.add_weight(shape=(self.units,), initializer="zeros", trainable=True, name="bias")

    def compute_output_shape(self, input_shape):
        return tuple(input_shape[:-1]) + (self.units,)

    def call(self, inputs):
        if _plugin_loaded:
            with tf.device(f"/KEPLER:{self.device}"):
                y = tf.nn.bias_add(tf.matmul(inputs, self.w), self.b)
                if self.act_name == "relu":
                    return tf.nn.relu(y)
                if self.act_name == "sigmoid":
                    return tf.nn.sigmoid(y)
                if self.act_name == "tanh":
                    return tf.nn.tanh(y)
            if self.act_name == "gelu":
                return tf.nn.gelu(y, approximate=True)
            if self.act_name == "silu":
                return tf.nn.silu(y)
            return y

        if not tf.executing_eagerly():
            y = tf.matmul(inputs, self.w) + self.b
        else:
            y = kepler_matmul(inputs, self.w) + self.b
        if self.act_name == "relu":
            return tf.nn.relu(y)
        if self.act_name == "gelu":
            return tf.nn.gelu(y, approximate=True)
        if self.act_name == "silu":
            return tf.nn.silu(y)
        return y


__all__ = [
    "load_native_plugin", "native_plugin_loaded", "native_plugin_error",
    "native_kernel_calls", "reset_native_kernel_calls",
    "is_available", "device_count", "temperature_c",
    "kepler_matmul", "kepler_softmax", "kepler_layernorm", "KeplerDense",
]
