import numpy as np
import torch

from resmlp.model import ResMLP


def test_embed_export_folds_input_standardization():
    torch.manual_seed(7)
    model = ResMLP(hidden_dim=8, num_layers=0, input_dim=28, num_classes=2)
    features = torch.randn(6, 28)
    mean = torch.randn(28)
    std = torch.rand(28) + 0.25

    expected = model.embed((features - mean) / std).detach().numpy()
    weight = np.asarray(
        model.export_embed_weight(
            padded_input_dim=32,
            input_mean=mean,
            input_std=std,
        ),
        dtype=np.float32,
    )
    bias = np.asarray(
        model.export_embed_bias(input_mean=mean, input_std=std),
        dtype=np.float32,
    )
    padded_features = np.zeros((len(features), 32), dtype=np.float32)
    padded_features[:, :28] = features.numpy()
    actual = padded_features @ weight + bias

    np.testing.assert_allclose(actual, expected, rtol=0.02, atol=0.03)
