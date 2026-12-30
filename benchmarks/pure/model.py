"""A classifier whose every layer is one uint8 x int8 matrix product.

    y = clip(floor((x @ W + 2**(SHIFT-1)) / 2**SHIFT), 0, 255)

* ReLU is the lower clip of the uint8 store.
* The skip connection is a diagonal of 127 in W (127/128, almost identity).
* Biases are the row of W read by channel 0, which always holds ONE.

`Net` trains exactly this arithmetic with straight-through gradients.
`integer_forward` is the reference the NPU must match bit for bit.
"""
import numpy as np
import torch
from torch import nn

SHIFT, HEAD_SHIFT, ONE = 7, 6, 64
WIDTH, INPUTS, FEATURES = 128, 32, 28


def quantize_inputs(raw, lo, hi):
    """Float features -> uint8, plus four constant channels for the embed bias."""
    x = ((raw - lo) * (255 / (hi - lo))).round_().clamp_(0, 255).to(torch.uint8)
    const = torch.tensor([ONE, 255, 255, 255], dtype=torch.uint8, device=raw.device)
    return torch.cat([x, const.expand(len(x), 4)], 1)


def ste(value, real):
    return real + (value - real).detach()


def integer_weight(w):
    return (w * 2**SHIFT).round().clamp(-128, 127)


class Net(nn.Module):
    def __init__(self, layers=30):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(INPUTS, WIDTH) * 0.15)
        self.body = nn.Parameter(torch.randn(layers, WIDTH, WIDTH) * 0.01)
        self.head = nn.Parameter(torch.zeros(WIDTH, 1))
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        with torch.no_grad():  # center: cancel the mean of mid-range inputs
            self.embed[29:] = -self.embed[:FEATURES].sum(0) * 128 / 765
            self.embed[29:] += 0.05
        mask = torch.ones(WIDTH)
        mask[0] = 0  # nothing may write to the constant channel
        self.register_buffer("mask", mask)
        self.register_buffer("skip", torch.eye(WIDTH) * 127 / 128)
        route = torch.zeros(INPUTS, WIDTH)
        route[FEATURES, 0] = 127 / 128
        self.register_buffer("route", route)

    def real_weights(self):
        return (self.embed * self.mask + self.route, self.body * self.mask + self.skip, self.head)

    def forward(self, x):
        """x: uint8 inputs. State is carried in units of ONE."""
        embed, body, head = (
            ste(integer_weight(w) / 2**SHIFT, w.clamp(-1, 127 / 128)) for w in self.real_weights())
        h = x.float() / ONE
        for w in (embed, *body.unbind(0)):
            real = (h @ w).clamp(0, 255 / ONE)
            h = ste((real.detach() * ONE + 0.5).floor().clamp(max=255) / ONE, real)
        return (h @ head).squeeze(1) * self.log_scale.exp()

    @torch.no_grad()
    def alive(self, x):
        """Channels per layer that still vary across the batch."""
        embed, body, _ = (integer_weight(w) for w in self.real_weights())
        h, counts = x.float(), []
        for w in (embed, *body.unbind(0)):
            h = ((h @ w + 2**(SHIFT - 1)) / 2**SHIFT).floor().clamp(0, 255)
            counts.append(int((h.std(0) > 0.5).sum()))
        return counts

    @torch.no_grad()
    def export(self):
        e, b, h = (integer_weight(w).to(torch.int8).cpu().numpy() for w in self.real_weights())
        return dict(embed=e, body=b, head=np.pad(h, ((0, 0), (0, 7))))


def integer_forward(x, weights):
    """NumPy oracle. float32 products are exact: |sum| <= 128*255*128 < 2**24."""
    h = x.astype(np.float32)
    for w in (weights["embed"], *weights["body"]):
        acc = (h @ w.astype(np.float32)).astype(np.int32)
        h = ((acc + 2**(SHIFT - 1)) >> SHIFT).clip(0, 255).astype(np.float32)
    acc = (h @ weights["head"].astype(np.float32)).astype(np.int32)
    return ((acc + 2**(HEAD_SHIFT - 1)) >> HEAD_SHIFT).clip(-32768, 32767).astype(np.int16)
