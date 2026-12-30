"""
PyTorch model for the residual MLP.

Architecture:
    D (flattened image input) → Linear → H
    [y = relu(x @ W_i) + x]  × N layers   (NPU)
    H → Linear → C classes

    The number of residual layers is configurable; the full-NPU pipeline uses
    30 residual layers so embed and head each get one of the 32 NPU tiles.
"""

import numpy as np
import torch
import torch.nn as nn

from .quant import fake_quant_per_channel_weight, fake_quant_per_tensor


class ResidualLinear(nn.Module):
    """One residual layer:  y = relu(x @ W) + x

    QAT mode (``qat=True``) inserts symmetric int8 fake-quant on weights
    (per-output-channel) and on the residual stream (per-tensor, scale supplied
    by the parent ``ResMLP``). The skip add stays at int8 because input and
    output share one ``act_scale``.
    """

    def __init__(self, dim, *, bias=False, init_scale=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        if bias:
            self.bias = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_normal_(self.weight, nonlinearity='relu')
        # Scale down to prevent activation explosion across 32 layers
        with torch.no_grad():
            self.weight.mul_(init_scale)
        self.qat = False
        self._act_scale_ref = None  # set by parent ResMLP when QAT is enabled

    def forward(self, x):
        if self.qat:
            scale = self._act_scale_ref()
            x = fake_quant_per_tensor(x, scale)
            w = fake_quant_per_channel_weight(self.weight)
            y = x @ w
            if self.bias is not None:
                y = y + self.bias
            y = fake_quant_per_tensor(y, scale)
            return torch.relu(y) + x
        y = x @ self.weight
        if self.bias is not None:
            y = y + self.bias
        return torch.relu(y) + x


class ResMLP(nn.Module):
    """Residual MLP for dense tabular classification (e.g. HIGGS).

    Args:
        hidden_dim: Width of all hidden layers (must match NPU tile dimension).
        num_layers: Number of residual layers (must match number of NPU tiles).
        num_classes: Number of output classes.
        input_dim: Input feature dimension (e.g. 28 for native HIGGS features).
    """

    def __init__(
        self,
        hidden_dim=160,
        num_layers=32,
        num_classes=10,
        input_dim=784,
        residual_bias=False,
        residual_init_scale=0.1,
    ):
        super().__init__()
        self.residual_bias = residual_bias
        self.residual_init_scale = residual_init_scale
        self.embed = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                ResidualLinear(
                    hidden_dim,
                    bias=residual_bias,
                    init_scale=residual_init_scale,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, num_classes)
        # One shared activation scale for the residual stream (LSQ-style learnable).
        # Inactive until enable_qat() is called; default value chosen so a fresh
        # call to enable_qat() without calibration still produces a sensible
        # quantization grid.
        self.act_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.qat = False

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.embed(x)
        if self.qat:
            x = fake_quant_per_tensor(x, self.act_scale)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)

    def enable_qat(self, learnable_scale=True):
        """Switch the residual body into QAT mode.

        Each ``ResidualLinear`` gets a closure over ``self.act_scale`` so all
        layers share one quantization grid for the streamed activations. Embed
        and head stay in fp/bf16.
        """
        self.qat = True
        self.act_scale.requires_grad_(bool(learnable_scale))
        for layer in self.layers:
            layer.qat = True
            layer._act_scale_ref = lambda: self.act_scale

    def disable_qat(self):
        self.qat = False
        for layer in self.layers:
            layer.qat = False
            layer._act_scale_ref = None

    @torch.no_grad()
    def calibrate_act_scale(self, sample_inputs, percentile=99.9):
        """Initialise ``act_scale`` from observed embed-output activations.

        ``sample_inputs`` is an iterable of input batches. We gather the abs
        values of the post-embed activations, take the ``percentile`` quantile,
        and divide by 127 to get a symmetric int8 scale.
        """
        was_training = self.training
        self.eval()
        flat = []
        for batch in sample_inputs:
            x = batch.view(batch.size(0), -1)
            x = self.embed(x)
            flat.append(x.abs().flatten().cpu())
        if not flat:
            raise ValueError("calibrate_act_scale received no samples")
        all_abs = torch.cat(flat)
        q = torch.quantile(all_abs, percentile / 100.0).item()
        self.act_scale.data.fill_(max(q / 127.0, 1e-6))
        if was_training:
            self.train()
        return self.act_scale.item()

    def zero_linear_biases(self):
        with torch.no_grad():
            self.embed.bias.zero_()
            self.head.bias.zero_()

    def export_residual_weights(self):
        """Export residual-layer weights as numpy bfloat16 arrays.

        Returns a list of `(H, H)` arrays, one per residual layer.
        """
        from ml_dtypes import bfloat16

        weights = []
        for layer in self.layers:
            W = layer.weight.detach().cpu().float().numpy()
            weights.append(W.astype(bfloat16))
        return weights

    def export_residual_weights_int8(self):
        """Export residual-layer weights for the int8 NPU kernel.

        Returns a dict with:
            ``weights``      list of ``(H, H) int8`` arrays (per-output-channel
                             symmetric quantization).
            ``rescale_mul``  list of ``(H,) int16`` arrays — fused weight scale,
                             applied as ``out_i8 = sat((acc_i32 * mul) >> shift)``.
            ``rescale_shift``list of ``int`` — uniform right-shift per layer.
            ``act_scale``    float — the shared residual-stream scale.

        With ``s_in == s_out == act_scale`` per residual tile, the only rescale
        factor needed in the post-mmul step is ``s_w[j]`` (the activation scales
        cancel). We pack that into an int16 multiplier + per-layer right-shift
        so the kernel can do a saturating fixed-point round.
        """
        from .quant import per_channel_weight_scales, quantize_to_int8

        weights = []
        rescale_mul = []
        rescale_shift = []
        for layer in self.layers:
            w = layer.weight.detach().cpu().float()
            s_w = per_channel_weight_scales(w).squeeze(0)  # (H,)
            w_q = quantize_to_int8(w, s_w.unsqueeze(0)).numpy()
            # Fold s_w[j] into a (mul[j] >> shift) fixed-point pair. Pick shift
            # so the largest s_w fills int16 range without overflow.
            s_max = float(s_w.max().item())
            # 2^shift * s_max <= 32767  =>  shift <= log2(32767 / s_max)
            shift = max(0, min(30, int(np.floor(np.log2(32767.0 / max(s_max, 1e-12))))))
            mul = np.round(s_w.numpy() * (1 << shift)).astype(np.int32)
            mul = np.clip(mul, -32768, 32767).astype(np.int16)
            weights.append(w_q)
            rescale_mul.append(mul)
            rescale_shift.append(shift)
        return {
            "weights": weights,
            "rescale_mul": rescale_mul,
            "rescale_shift": rescale_shift,
            "act_scale": float(self.act_scale.item()),
        }

    def export_npu_weights(self):
        """Backward-compatible alias for residual-layer export."""
        return self.export_residual_weights()

    def export_embed_weight(self, padded_input_dim=None):
        """Export embed weights in NPU layout: `[input_dim, hidden_dim]`.

        When `padded_input_dim` is provided, zero-pad the input dimension so the
        matrix can target an 8x8-tiled NPU kernel directly.
        """
        from ml_dtypes import bfloat16

        weight = self.embed.weight.detach().cpu().float().numpy().T
        if padded_input_dim is not None:
            if padded_input_dim < weight.shape[0]:
                raise ValueError(
                    f"padded_input_dim={padded_input_dim} is smaller than "
                    f"input_dim={weight.shape[0]}"
                )
            padded = np.zeros((padded_input_dim, weight.shape[1]), dtype=np.float32)
            padded[: weight.shape[0], :] = weight
            weight = padded
        return weight.astype(bfloat16)

    def export_embed_bias(self):
        """Export embed bias as a bf16 vector of shape `[hidden_dim]`."""
        from ml_dtypes import bfloat16

        return self.embed.bias.detach().cpu().float().numpy().astype(bfloat16)

    def export_head_weight(self, padded_classes=None):
        """Export head weights in NPU layout: `[hidden_dim, num_classes]`.

        When `padded_classes` is provided, zero-pad the class dimension to match
        the NPU head kernel's 8-wide tiling requirement.
        """
        from ml_dtypes import bfloat16

        weight = self.head.weight.detach().cpu().float().numpy().T
        if padded_classes is not None:
            if padded_classes < weight.shape[1]:
                raise ValueError(
                    f"padded_classes={padded_classes} is smaller than "
                    f"num_classes={weight.shape[1]}"
                )
            padded = np.zeros((weight.shape[0], padded_classes), dtype=np.float32)
            padded[:, : weight.shape[1]] = weight
            weight = padded
        return weight.astype(bfloat16)

    def export_head_bias(self, padded_classes=None):
        """Export head bias as a bf16 vector, optionally zero-padded."""
        from ml_dtypes import bfloat16

        bias = self.head.bias.detach().cpu().float().numpy()
        if padded_classes is not None:
            if padded_classes < bias.shape[0]:
                raise ValueError(
                    f"padded_classes={padded_classes} is smaller than "
                    f"num_classes={bias.shape[0]}"
                )
            padded = np.zeros((padded_classes,), dtype=np.float32)
            padded[: bias.shape[0]] = bias
            bias = padded
        return bias.astype(bfloat16)

    def load_residual_weights(self, weights):
        """Load residual-layer weights from numpy arrays in `[H, H]` layout."""
        if len(weights) != len(self.layers):
            raise ValueError(
                f"Expected {len(self.layers)} residual weights, got {len(weights)}"
            )

        with torch.no_grad():
            for layer, weight in zip(self.layers, weights):
                array = np.asarray(weight, dtype=np.float32)
                if array.shape != tuple(layer.weight.shape):
                    raise ValueError(
                        f"Residual weight has shape {array.shape}, expected "
                        f"{tuple(layer.weight.shape)}"
                    )
                layer.weight.copy_(torch.from_numpy(array))

    def load_embed_weight(self, weight):
        """Load embed weights from NPU layout `[input_dim_or_padded, hidden_dim]`."""
        array = np.asarray(weight, dtype=np.float32)
        expected_hidden = self.embed.out_features
        if array.shape[1] != expected_hidden or array.shape[0] < self.embed.in_features:
            raise ValueError(
                f"Embed weight has shape {array.shape}, expected (* >= {self.embed.in_features}, "
                f"{expected_hidden})"
            )

        trimmed = array[: self.embed.in_features, :]
        with torch.no_grad():
            self.embed.weight.copy_(torch.from_numpy(trimmed.T))

    def load_head_weight(self, weight):
        """Load head weights from NPU layout `[hidden_dim, padded_classes]`."""
        array = np.asarray(weight, dtype=np.float32)
        if array.shape[0] != self.head.in_features:
            raise ValueError(
                f"Head weight has hidden dim {array.shape[0]}, expected "
                f"{self.head.in_features}"
            )

        trimmed = array[:, : self.head.out_features]
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(trimmed.T))
