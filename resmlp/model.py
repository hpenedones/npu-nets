"""
PyTorch model for the residual MLP.

Architecture:
    28 HIGGS features → Linear → 32
    [y = relu(x @ W_i) + x]  × 30 layers   (NPU)
    32 → Linear → 2 classes

    The full-NPU pipeline assigns the embed, 30 residual layers, and head to
    the 32 compute tiles.
"""

import numpy as np
import torch
import torch.nn as nn


class ResidualLinear(nn.Module):
    """One residual layer:  y = relu(x @ W) + x"""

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

    def forward(self, x):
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
        hidden_dim=32,
        num_layers=30,
        num_classes=2,
        input_dim=28,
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

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)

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

    def export_embed_weight(
        self,
        padded_input_dim=None,
        *,
        input_mean=None,
        input_std=None,
    ):
        """Export embed weights in NPU layout: `[input_dim, hidden_dim]`.

        When `padded_input_dim` is provided, zero-pad the input dimension so the
        matrix can target an 8x8-tiled NPU kernel directly. Optional training
        statistics fold input standardization into this linear projection.
        """
        from ml_dtypes import bfloat16

        weight = self.embed.weight.detach().cpu().float().numpy().T
        if (input_mean is None) != (input_std is None):
            raise ValueError("input_mean and input_std must be provided together")
        if input_mean is not None:
            mean = np.asarray(input_mean, dtype=np.float32)
            std = np.asarray(input_std, dtype=np.float32)
            expected_shape = (self.embed.in_features,)
            if mean.shape != expected_shape or std.shape != expected_shape:
                raise ValueError(
                    f"Input normalization must have shape {expected_shape}, "
                    f"got mean={mean.shape}, std={std.shape}"
                )
            weight = weight / np.maximum(std, 1e-6)[:, None]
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

    def export_embed_bias(self, *, input_mean=None, input_std=None):
        """Export embed bias, optionally folding input standardization into it."""
        from ml_dtypes import bfloat16

        bias = self.embed.bias.detach().cpu().float().numpy()
        if (input_mean is None) != (input_std is None):
            raise ValueError("input_mean and input_std must be provided together")
        if input_mean is not None:
            mean = np.asarray(input_mean, dtype=np.float32)
            std = np.asarray(input_std, dtype=np.float32)
            expected_shape = (self.embed.in_features,)
            if mean.shape != expected_shape or std.shape != expected_shape:
                raise ValueError(
                    f"Input normalization must have shape {expected_shape}, "
                    f"got mean={mean.shape}, std={std.shape}"
                )
            weight = self.embed.weight.detach().cpu().float().numpy().T
            bias = bias - (mean / np.maximum(std, 1e-6)) @ weight
        return bias.astype(bfloat16)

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
