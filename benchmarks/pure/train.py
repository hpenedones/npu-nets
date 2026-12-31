r"""Quantization-aware HIGGS training of `Net`.

HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m benchmarks.pure.train \
    --out build/pure/student --teacher build/pure/teacher/logits.pt --epochs 30
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from benchmarks.pure.model import Net, integer_forward, quantize_inputs


@torch.no_grad()
def orthogonalize(g, steps=5):
    """Muon's Newton-Schulz iteration, batched over layers."""
    x = g / (g.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        a = x @ x.mT
        ax = a @ x
        x = 3.4445 * x - 4.7750 * ax + 2.0315 * (a @ ax)
    return x


@torch.no_grad()
def scores(net, x):
    return torch.cat([net(b) for b in x.split(16384)]).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=float, default=8)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--muon-lr", type=float, default=0.002)
    p.add_argument("--adam-lr", type=float, default=2e-3)
    p.add_argument("--decay", type=float, default=1.0, help="weight decay on the body, excluding the skip")
    p.add_argument("--layers", type=int, default=30)
    p.add_argument("--seed", type=int, default=1234, help="initialization and batch order, not the split")
    p.add_argument("--teacher", type=Path, help="logits from benchmarks.pure.teacher, used instead of the labels")
    p.add_argument("--test", action="store_true", help="score the test set at the end; for final runs only")
    p.add_argument("--max-steps", type=int, default=0, help="stop early without touching the test set")
    p.add_argument("--data", default="data/higgs_full/HIGGS.pt")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    data = torch.load(a.data, weights_only=True, mmap=True)
    raw, labels = data["train_features"], data["train_labels"].float().reshape(-1)
    # Same 100k validation rows as resmlp.train.
    order = torch.randperm(len(raw), generator=torch.Generator().manual_seed(1234))
    train, val = order[:-100_000], order[-100_000:]
    sample = raw[train[:1_000_000]]
    lo = torch.from_numpy(np.quantile(sample.numpy(), 0.0005, axis=0)).float()
    hi = torch.from_numpy(np.quantile(sample.numpy(), 0.9995, axis=0)).float()
    x = torch.cat([quantize_inputs(r, lo, hi) for r in raw.split(500_000)])
    xt, yt = x[train].to(dev), labels[train].to(dev)
    if a.teacher:
        yt = torch.load(a.teacher, weights_only=True)[train].float().sigmoid().to(dev)
    xv, yv = x[val].to(dev), labels[val]
    del x, raw, sample

    net = Net(a.layers).to(dev)
    momentum = torch.zeros_like(net.body)
    adam = torch.optim.Adam([net.embed, net.head, net.log_scale], lr=a.adam_lr, betas=(0.9, 0.99))
    per_epoch = len(xt) // a.batch
    total = int(a.epochs * per_epoch)
    ema = [q.detach().clone() for q in net.parameters()]
    print(f"{sum(q.numel() for q in net.parameters()):,} parameters, {total} steps on {dev}", flush=True)
    best = (0.0, "", None, 0.0)

    @torch.no_grad()
    def checkpoint(step):
        """Validate the raw and averaged weights; save whichever is best so far."""
        nonlocal best
        raw_params, found = [q.detach().clone() for q in net.parameters()], []
        for name, params in (("raw", raw_params), ("ema", ema)):
            for q, v in zip(net.parameters(), params):
                q.copy_(v)
            s = scores(net, xv)
            acc, auc = ((s > 0) == yv).float().mean().item(), roc_auc_score(yv, s)
            ce = F.binary_cross_entropy_with_logits(s, yv).item()
            found.append(f"{name}: acc={acc:.4f} auc={auc:.4f} ce={ce:.4f}")
            if auc > best[0]:  # AUC is less noisy than accuracy on 100k events
                best = (auc, f"{name} at step {step}", net.export(), acc)
                np.savez(a.out / "weights.npz", lo=lo.numpy(), hi=hi.numpy(), **best[2])
        for q, v in zip(net.parameters(), raw_params):
            q.copy_(v)
        return "  ".join(found)

    start, running = time.time(), 0.0
    for step in range(total):
        if step % per_epoch == 0:
            perm = torch.randperm(len(xt), device=dev)
        i = step % per_epoch * a.batch
        ids = perm[i:i + a.batch]
        loss = F.binary_cross_entropy_with_logits(net(xt[ids]), yt[ids])
        for q in net.parameters():
            q.grad = None
        loss.backward()
        lr = min(1, (step + 1) / 200) * (0.01 + 0.99 * (1 + math.cos(math.pi * step / total)) / 2)
        adam.param_groups[0]["lr"] = a.adam_lr * lr
        adam.step()
        with torch.no_grad():
            momentum.mul_(0.95).add_(net.body.grad)
            net.body.mul_(1 - a.muon_lr * lr * a.decay)
            net.body.sub_(orthogonalize(net.body.grad + 0.95 * momentum), alpha=a.muon_lr * lr)
            torch._foreach_lerp_(ema, list(net.parameters()), 1 - min(0.999, (step + 1) / (step + 10)))
        running += loss.detach()
        if (step + 1) % 1000 == 0 or step + 1 in (a.max_steps, total):
            print(f"step {step+1} loss={running.item()/(step % 1000 + 1):.4f} {checkpoint(step + 1)} "
                  f"{(step+1)*a.batch/(time.time()-start):.0f} ev/s", flush=True)
            print("  alive channels per layer:", net.alive(xv[:8192]), flush=True)
            running = 0.0
        if step + 1 == a.max_steps:
            return
    auc, name, weights, acc = best
    report = dict(selected=name, val_accuracy=acc, val_auc=auc, epochs=a.epochs)
    if not a.test:
        print(report, flush=True)
        return
    test = quantize_inputs(data["test_features"], lo, hi).numpy()
    truth = data["test_labels"].numpy().reshape(-1)
    s = np.concatenate([integer_forward(b, weights)[:, 0] for b in np.array_split(test, 64)])
    report |= dict(test_accuracy=float(((s > 0) == truth).mean()),
                   test_auc=float(roc_auc_score(truth, s)), n_test=len(truth))
    (a.out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
