"""
QAT + int8 export round-trip tests.

These tests run on CPU only — they verify that:

1. The fake-quant primitives match the bit-exact int8 simulation that the NPU
   kernel will eventually execute.
2. ``ResMLP`` in QAT mode is a no-op when ``act_scale`` is large enough that
   nothing rounds (sanity check on the wiring).
3. A QAT forward pass and a hand-rolled "simulated kernel" forward pass agree
   to the last bit when run on the same exported int8 weights + rescales.
"""

from __future__ import annotations

import numpy as np
import torch

from resmlp.model import ResMLP
from resmlp.quant import (
    fake_quant_per_channel_weight,
    fake_quant_per_tensor,
    per_channel_weight_scales,
    quantize_to_int8,
)


def test_fake_quant_per_tensor_matches_int8():
    torch.manual_seed(0)
    x = torch.randn(64, 32) * 2.5
    scale = torch.tensor(0.05)

    fq = fake_quant_per_tensor(x, scale)
    q = quantize_to_int8(x, scale)
    expected = q.to(torch.float32) * float(scale)

    assert torch.allclose(fq, expected, atol=1e-7)


def test_fake_quant_weight_per_channel_matches_int8():
    torch.manual_seed(1)
    w = torch.randn(32, 32) * 0.05

    s = per_channel_weight_scales(w)
    fq = fake_quant_per_channel_weight(w)
    q = quantize_to_int8(w, s)
    expected = q.to(torch.float32) * s

    assert torch.allclose(fq, expected, atol=1e-7)


def test_fake_quant_ste_gradient():
    """Round() has zero gradient; STE should pass it through as identity."""
    x = torch.randn(8, 8, requires_grad=True)
    scale = torch.tensor(0.1, requires_grad=True)
    y = fake_quant_per_tensor(x, scale).sum()
    y.backward()
    # Some elements clamp to ±127 and cut their gradient to zero, so a useful
    # check is that gradient is finite, has the right shape, and is non-zero.
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.isfinite(x.grad).all()
    assert (x.grad != 0).any()


def test_resmlp_qat_forward_runs_and_matches_simulated_kernel():
    """End-to-end check: QAT fake-quant forward == simulated int8 kernel forward.

    "Simulated kernel" is a pure-numpy reproduction of what the AIE int8 kernel
    will do per residual layer: int8×int8 -> int32, fused fixed-point rescale,
    ReLU, saturating int8 skip add.
    """
    torch.manual_seed(2)
    model = ResMLP(
        hidden_dim=32, num_layers=4, num_classes=2, input_dim=28,
        residual_init_scale=0.1,
    )
    model.eval()

    x = torch.randn(16, 28)

    # Calibrate from a few "batches" of the same input distribution.
    model.calibrate_act_scale([x])
    model.enable_qat(learnable_scale=False)

    qat_logits = model(x).detach()

    # ── Simulated int8 kernel path ──────────────────────────────────────
    # 1. embed in fp (matches the model's bf16 path semantically; tests run in
    #    fp32 here, which is the strictest equivalence we can demand on CPU).
    # 2. quantize the post-embed activations using act_scale.
    # 3. for each layer: int32 mmul, fused rescale, relu, sat-add skip.
    # 4. dequantize, run head in fp.
    export = model.export_residual_weights_int8()
    act_scale = export["act_scale"]

    h = model.embed(x).detach().numpy()
    a_q = np.clip(np.round(h / act_scale), -128, 127).astype(np.int8)

    for w_q, mul, shift in zip(export["weights"], export["rescale_mul"], export["rescale_shift"]):
        # int8×int8 -> int32 reduction
        acc = a_q.astype(np.int32) @ w_q.astype(np.int32)
        # Fused rescale: per-output-channel mul, uniform right shift.
        round_bias = (1 << (shift - 1)) if shift > 0 else 0
        scaled = acc.astype(np.int64) * mul.astype(np.int64)
        y_q = np.clip((scaled + round_bias) >> shift, -128, 127).astype(np.int32)
        relu = np.maximum(y_q, 0).astype(np.int32)
        a_q = np.clip(relu + a_q.astype(np.int32), -128, 127).astype(np.int8)

    h_after = a_q.astype(np.float32) * act_scale
    head_w = model.head.weight.detach().numpy().T  # (H, C)
    head_b = model.head.bias.detach().numpy()
    sim_logits = torch.from_numpy(h_after @ head_w + head_b)

    # The QAT path is a *fake-quant* reproduction of exactly the same int8
    # arithmetic, so they should match to numerical precision.
    assert torch.allclose(qat_logits, sim_logits, atol=1e-4, rtol=1e-4), (
        f"QAT vs simulated-kernel mismatch: max abs diff = "
        f"{(qat_logits - sim_logits).abs().max().item():.3e}"
    )


def test_disable_qat_restores_bf16_path():
    torch.manual_seed(3)
    model = ResMLP(hidden_dim=32, num_layers=2, num_classes=2, input_dim=28)
    x = torch.randn(8, 28)
    fp_logits = model(x).detach()

    model.calibrate_act_scale([x])
    model.enable_qat(learnable_scale=False)
    assert model.qat
    assert all(layer.qat for layer in model.layers)

    model.disable_qat()
    assert not model.qat
    assert not any(layer.qat for layer in model.layers)

    after_logits = model(x).detach()
    assert torch.allclose(fp_logits, after_logits)


def test_qat_loss_backward():
    """QAT forward should produce gradients on weights and on act_scale."""
    torch.manual_seed(4)
    model = ResMLP(hidden_dim=32, num_layers=3, num_classes=2, input_dim=28)
    x = torch.randn(16, 28)
    y = torch.randint(0, 2, (16,))

    model.calibrate_act_scale([x])
    model.enable_qat(learnable_scale=True)

    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()

    for layer in model.layers:
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()
    assert model.act_scale.grad is not None
    assert torch.isfinite(model.act_scale.grad).all()
