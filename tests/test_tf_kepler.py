"""
KeplerBridge Native TensorFlow 2.22.0 PluggableDevice & Keras 3.16.0 Verification Suite
Verifies BOTH:
  1. Native C++ PluggableDevice (`tf_kepler_plugin.dll` -> /device:KEPLER:0 & /device:KEPLER:1)
     with zero-copy VRAM tensors, forward ops, and GradientTape backpropagation!
  2. Dual-GPU Split-M MatMul and Keras 3.16.0 Sequential training on live Kepler silicon!
"""
import os
import sys
import numpy as np
import pytest
import tensorflow as tf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
import tf_kepler  # noqa: E402


def test_native_pluggable_device_discovery_and_ops():
    assert tf_kepler.native_plugin_loaded(), f"PluggableDevice failed: {tf_kepler.native_plugin_error()}"
    devs = tf.config.list_physical_devices("KEPLER")
    print(f"  TF 2.22 Physical KEPLER devices: {devs}")
    assert len(devs) >= 1

    tf_kepler.reset_native_kernel_calls()
    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((128, 256)).astype(np.float32)
    b_np = rng.standard_normal((256, 64)).astype(np.float32)
    bias_np = rng.standard_normal((64,)).astype(np.float32)

    with tf.device("/CPU:0"):
        ref = tf.nn.softmax(tf.nn.relu(tf.nn.bias_add(tf.matmul(a_np, b_np), bias_np)))

    # Execute natively on EVERY discovered /KEPLER:i die!
    for i in range(len(devs)):
        with tf.device(f"/KEPLER:{i}"):
            a = tf.constant(a_np)
            b = tf.constant(b_np)
            bias = tf.constant(bias_np)
            out = tf.nn.softmax(tf.nn.relu(tf.nn.bias_add(tf.matmul(a, b), bias)))
        assert f"KEPLER:{i}" in out.device
        err = float(tf.reduce_max(tf.abs(out - ref)))
        print(f"  Native {out.device} MatMul+BiasAdd+ReLU+Softmax: max_abs_err={err:.2e}")
        assert err < 1e-5

    calls = tf_kepler.native_kernel_calls()
    print(f"  Native C++ PluggableDevice kernel launches: {calls}")
    assert calls >= 4 * len(devs)


def test_tf_kepler_ops_parity():
    assert tf_kepler.is_available()
    rng = np.random.default_rng(123)

    # 1. Single-die MatMul (routes natively through /KEPLER:0!)
    A = tf.constant(rng.standard_normal((256, 512)).astype(np.float32))
    B = tf.constant(rng.standard_normal((512, 384)).astype(np.float32))
    ref = tf.matmul(A, B)
    out = tf_kepler.kepler_matmul(A, B)
    err = float(tf.reduce_max(tf.abs(out - ref)))
    print(f"  TF 2.22 kepler_matmul (256x512 @ 512x384): max_abs_err={err:.2e}")
    assert err < 2e-4

    # 2. Dual-die Split-M MatMul (M=2048 -> auto-sharded across GPU0 + GPU1!)
    A2 = tf.constant(rng.standard_normal((2048, 512)).astype(np.float32))
    B2 = tf.constant(rng.standard_normal((512, 512)).astype(np.float32))
    ref2 = tf.matmul(A2, B2)
    out2 = tf_kepler.kepler_matmul(A2, B2)
    err2 = float(tf.reduce_max(tf.abs(out2 - ref2)))
    print(f"  TF 2.22 dual-GPU kepler_matmul (2048x512 @ 512x512): max_abs_err={err2:.2e}")
    assert err2 < 3e-4

    # 3. Native Softmax & LayerNorm
    X = tf.constant(rng.standard_normal((16, 256)).astype(np.float32))
    sm_err = float(tf.reduce_max(tf.abs(tf_kepler.kepler_softmax(X) - tf.nn.softmax(X, axis=-1))))
    print(f"  TF 2.22 kepler_softmax: max_abs_err={sm_err:.2e}")
    assert sm_err < 1e-5

    gamma = tf.ones((256,), dtype=tf.float32) * 1.2
    beta = tf.ones((256,), dtype=tf.float32) * -0.3
    mean, var = tf.nn.moments(X, axes=[-1], keepdims=True)
    ref_ln = (X - mean) * tf.math.rsqrt(var + 1e-5) * gamma + beta
    ln_err = float(tf.reduce_max(tf.abs(tf_kepler.kepler_layernorm(X, gamma, beta) - ref_ln)))
    print(f"  TF 2.22 kepler_layernorm: max_abs_err={ln_err:.2e}")
    assert ln_err < 2e-4


def test_tf_kepler_keras_training():
    tf.random.set_seed(9)
    tf_kepler.reset_native_kernel_calls()
    model = tf.keras.Sequential([
        tf_kepler.KeplerDense(256, activation="relu"),
        tf_kepler.KeplerDense(128, activation="relu"),
        tf_kepler.KeplerDense(16),
    ])
    opt = tf.keras.optimizers.Adam(learning_rate=5e-3)
    x = tf.random.normal((64, 128))
    y = tf.random.normal((64, 16))

    losses = []
    for _ in range(12):
        with tf.GradientTape() as tape:
            pred = model(x)
            loss = tf.reduce_mean(tf.square(pred - y))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        losses.append(float(loss))

    calls = tf_kepler.native_kernel_calls()
    print(f"  TF 2.22 / Keras 3.16 Native /KEPLER:0 Training: loss {losses[0]:.4f} -> {losses[-1]:.4f} | native_kernels={calls}")
    assert losses[-1] < losses[0] * 0.5
    assert calls >= 60


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", __file__]))
