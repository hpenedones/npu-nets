"""
Symmetric int8 fake-quant utilities for QAT.

Two primitives:

- ``fake_quant_per_tensor`` — symmetric int8 quantize/dequantize for activations,
  with one scale shared across the whole tensor. Used for the residual stream,
  where every tile shares one ``act_scale`` (so ``s_in == s_out`` per tile and
  the skip add is well-defined at int8).

- ``fake_quant_per_channel_weight`` — symmetric int8 quantize/dequantize for
  weights, with one scale per output channel. Per-channel scales are easy on
  the NPU because the rescale is fused into the post-mmul step (one int16
  multiplier + shift per output column).

Both use straight-through estimators on the rounding step so QAT trains end to
end with no custom autograd. The activation scale is itself a learnable scalar
(LSQ-style) so the model can refine it after calibration.
"""

import torch


def _round_ste(x):
    """Round with straight-through gradient (identity)."""
    return (torch.round(x) - x).detach() + x


def fake_quant_per_tensor(x, scale, qmin=-128, qmax=127):
    """Symmetric int8 fake-quant with a shared scalar scale.

    Forward: ``q = clamp(round(x / scale), qmin, qmax) * scale``.
    Backward: STE through the round, gradient flows to both ``x`` and ``scale``.
    """
    s = scale.clamp_min(1e-8) if torch.is_tensor(scale) else max(scale, 1e-8)
    q = torch.clamp(_round_ste(x / s), qmin, qmax)
    return q * s


def fake_quant_per_channel_weight(w, qmax=127):
    """Symmetric per-output-channel int8 fake-quant for a 2D weight matrix.

    Convention matches ``ResidualLinear``: ``y = x @ W`` where ``W`` has shape
    ``(in_dim, out_dim)``, so the output channel axis is dim 1. Returns a tensor
    of the same shape.
    """
    s = w.detach().abs().amax(dim=0, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(_round_ste(w / s), -qmax, qmax)
    return q * s


def per_channel_weight_scales(w, qmax=127):
    """Return the per-output-channel scales used by ``fake_quant_per_channel_weight``.

    Shape ``(1, out_dim)``. Useful at export time so the runtime can fold these
    into the post-mmul rescale.
    """
    return w.detach().abs().amax(dim=0, keepdim=True).clamp_min(1e-8) / qmax


def quantize_to_int8(x, scale, qmin=-128, qmax=127):
    """Concrete int8 quantize (no STE) — returns an ``int8`` tensor.

    Used by export and by the simulated-int8 reference path in tests.
    """
    s = scale if torch.is_tensor(scale) else torch.tensor(scale, dtype=x.dtype)
    q = torch.clamp(torch.round(x / s.clamp_min(1e-8)), qmin, qmax)
    return q.to(torch.int8)
