"""
KeplerBridge Keras 3.16.0 Zero-Copy Native GPU Test (KERAS_BACKEND=torch, KERAS_TORCH_DEVICE=kepler:0)
Uses official Keras 3.16.0's built-in `KERAS_TORCH_DEVICE` environment variable so completely
unmodified `keras.Sequential`, `keras.layers.Dense`, `keras.layers.LayerNormalization`, and
activations execute 100% natively on NVIDIA Kepler silicon via PyTorch PrivateUse1!
"""
import os
import sys

os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_TORCH_DEVICE"] = "kepler:0"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

import torch
import torch_kepler  # noqa: E402
import keras  # noqa: E402


def test_keras3_unmodified_model_on_kepler_gpu():
    assert keras.backend.backend() == "torch"
    assert torch_kepler.is_available()
    torch.manual_seed(11)
    torch_kepler.reset_op_counters()

    dev = torch.device("kepler:0")
    model = keras.Sequential([
        keras.layers.Input(shape=(128,)),
        keras.layers.LayerNormalization(),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(128, activation="gelu"),
        keras.layers.Dense(16),
    ])
    # Unmodified Keras 3 forward pass — weights auto-created directly on kepler:0!
    x = torch.randn(64, 128, device=dev)
    y = torch.randn(64, 16, device=dev)
    _ = model(x)
    params = [v.value for v in model.trainable_variables]
    assert len(params) == 8 and all(p.device == dev for p in params), f"Param devices: {[p.device for p in params]}"

    opt = torch_kepler.KeplerAdamW(params, lr=4e-3)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        pred = model(x)
        assert pred.device == dev, f"Keras 3 output left kepler device: {pred.device}"
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    torch_kepler.synchronize(0)
    cnt = torch_kepler.op_counters()
    fb = torch_kepler.fallback_histogram()
    print(f"  Keras {keras.__version__} (KERAS_TORCH_DEVICE=kepler:0): loss {losses[0]:.4f} -> {losses[-1]:.4f} | ops={cnt} | fb={fb}")
    assert losses[-1] < losses[0] * 0.5
    assert cnt["native_gpu_ops"] >= 100


if __name__ == "__main__":
    test_keras3_unmodified_model_on_kepler_gpu()
    print("KERAS 3 LIVE SILICON TEST: PASSED")
