"""Check NPU block fusion against the PyTorch model using random weights.

Usage: python -m resmlp.verify_fusion --fuse 4 [--batch-size 64]
"""

import argparse

import numpy as np
import torch

from resmlp.model import ResMLP
from resmlp.streaming_infer import HiggsStreamingInferenceService


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fuse", type=int, default=1)
    p.add_argument("--tiles", type=int, default=30, help="residual tiles")
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--stream-depth", type=int, default=4)
    p.add_argument("--init-scale", type=float, default=0.1)
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--ckpt", default="build/rand_f{fuse}.pt")
    args = p.parse_args()

    layers = args.tiles * args.fuse
    torch.manual_seed(0)
    model = ResMLP(
        hidden_dim=args.hidden_dim, num_layers=layers, num_classes=2,
        input_dim=28, residual_init_scale=args.init_scale,
    ).eval()
    if args.sparse:
        # Identity layers (W=0) except every 7th: checks each fused slot's weights land in the right order.
        with torch.no_grad():
            for i, layer in enumerate(model.layers):
                if i % 7 != 3:
                    layer.weight.zero_()
    path = args.ckpt.format(fuse=args.fuse)
    torch.save(
        {"epoch": 0, "model": model.state_dict(), "dataset": "higgs",
         "hidden_dim": args.hidden_dim, "num_layers": layers, "input_dim": 28,
         "num_classes": 2, "residual_bias": False},
        path,
    )
    svc = HiggsStreamingInferenceService(
        path, batch_size=args.batch_size, stream_depth=args.stream_depth, fuse=args.fuse
    )
    x = torch.randn(args.stream_depth, args.batch_size, 28)
    outs, _ = svc.process_features_stacked(x.numpy())
    npu = np.stack(outs)
    with torch.no_grad():
        ref = model(x.view(-1, 28)).view(args.stream_depth, args.batch_size, 2).numpy()
    # bf16 emulation: weights and every inter-layer activation rounded to bf16.
    bf = lambda t: t.to(torch.bfloat16).float()
    with torch.no_grad():
        h = bf(model.embed(x.view(-1, 28)))
        for layer in model.layers:
            h = bf(torch.relu(h @ bf(layer.weight)) + h)
        emu = model.head(h).view(args.stream_depth, args.batch_size, 2).numpy()
    print(f"bf16-emulated ref vs fp32 ref: max|err|={np.abs(emu - ref).max():.4f}")
    ref = emu
    err = np.abs(npu - ref)
    agree = (npu.argmax(-1) == ref.argmax(-1)).mean()
    print(f"fuse={args.fuse} layers={layers}: max|err|={err.max():.4f} "
          f"mean|err|={err.mean():.4f} ref_std={ref.std():.4f} argmax_agree={agree:.4f}")


if __name__ == "__main__":
    main()
