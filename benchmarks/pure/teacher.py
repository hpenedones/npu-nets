"""Float teacher for distillation: a wide residual MLP with no hardware limits.

HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m benchmarks.pure.teacher --out build/pure/teacher

Writes one logit per training event (validation rows included but never trained
on), in dataset order. It never reads the test set.
"""
import argparse
import math
import time
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 2 * hidden)
        self.down = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, -1)
        return x + self.scale * self.down(self.dropout(F.silu(a) * b))


class Teacher(nn.Module):
    def __init__(self, width, hidden, blocks, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(56, width), *(Block(width, hidden, dropout) for _ in range(blocks)),
                                 nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def prepare(raw, mean, std):
    """Standardized features plus a compressed copy that tames the long tails."""
    z = (raw - mean) / std
    return torch.cat([z.clamp(-10, 10), torch.asinh(3 * z)], -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--hidden", type=int, default=768)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--data", default="data/higgs_full/HIGGS.pt")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    data = torch.load(a.data, weights_only=True, mmap=True)
    raw, labels = data["train_features"], data["train_labels"].float().reshape(-1)
    order = torch.randperm(len(raw), generator=torch.Generator().manual_seed(1234))
    train, val = order[:-100_000], order[-100_000:]
    mean, std = (s.cuda() for s in (raw[train].mean(0), raw[train].std(0)))
    x, y, train, val = raw.cuda(), labels.cuda(), train.cuda(), val.cuda()

    net = Teacher(a.width, a.hidden, a.blocks, a.dropout).cuda()
    ema = [q.detach().clone() for q in net.parameters()]
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda")
    per_epoch = len(train) // a.batch
    total = a.epochs * per_epoch
    print(f"{sum(q.numel() for q in net.parameters()):,} parameters, {total} steps", flush=True)

    def logits(ids):
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            out = torch.cat([net(prepare(x[i], mean, std)).float() for i in ids.split(16384)])
        net.train()
        return out

    start, running, best = time.time(), 0.0, 0.0
    for step in range(total):
        if step % per_epoch == 0:
            perm = train[torch.randperm(len(train), device="cuda")]
        ids = perm[step % per_epoch * a.batch:][:a.batch]
        opt.param_groups[0]["lr"] = a.lr * min(1, (step + 1) / 1000) * (1 + math.cos(math.pi * step / total)) / 2
        with torch.autocast("cuda", torch.float16):
            out = net(prepare(x[ids], mean, std))
        loss = F.binary_cross_entropy_with_logits(out.float(), y[ids])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(ema, list(net.parameters()), 1 - min(0.9995, (step + 1) / (step + 10)))
        running += loss.detach()
        if (step + 1) % per_epoch == 0 or step + 1 == a.max_steps:
            kept = [q.detach().clone() for q in net.parameters()]
            with torch.no_grad():
                for q, v in zip(net.parameters(), ema):
                    q.copy_(v)
            s = logits(val)
            auc = roc_auc_score(y[val].cpu(), s.cpu())
            print(f"step {step+1} loss={running.item()/(step % per_epoch + 1):.4f} "
                  f"val acc={((s > 0) == y[val]).float().mean().item():.4f} "
                  f"auc={auc:.4f} "
                  f"ce={F.binary_cross_entropy_with_logits(s, y[val]).item():.4f} "
                  f"{(step+1)*a.batch/(time.time()-start):.0f} ev/s", flush=True)
            running = 0.0
            if step + 1 == a.max_steps:
                return
            if auc > best:
                best = auc
                torch.save(net.state_dict(), a.out / "teacher.pt")
            with torch.no_grad():
                for q, v in zip(net.parameters(), kept):
                    q.copy_(v)
    net.load_state_dict(torch.load(a.out / "teacher.pt", weights_only=True))
    print(f"kept val auc={best:.4f}", flush=True)
    torch.save(logits(torch.arange(len(x), device="cuda")).half().cpu(), a.out / "logits.pt")


if __name__ == "__main__":
    main()
