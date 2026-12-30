"""Same trained network on this machine's CPU and integrated GPU.

HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m benchmarks.pure.baseline build/pure/trained/weights.npz

Every path starts from uint8 rows in host memory and ends with scores there.
Accuracy is printed because each backend rounds slightly differently.
"""
import sys
import time

import numpy as np
import torch

from benchmarks.pure.model import quantize_inputs


def float_net(weights, device, dtype):
    # Scaled so that activations stay in [0, 255/128] and fit half precision.
    ws = [torch.from_numpy(w.copy()).to(device, dtype) / 128
          for w in (weights["embed"], *weights["body"], weights["head"][:, :1])]

    def run(x):
        h = x.to(device).to(dtype) / 128
        for w in ws[:-1]:
            h = ((h @ w) * 128).round_().clamp_(0, 255) / 128
        return (h @ ws[-1]).squeeze(1).float().cpu()
    return run


def int8_net(weights):
    """PyTorch quantized kernels: uint8 x int8 with the ReLU fused."""
    q = torch.ops.quantized
    packed = [q.linear_prepack(torch._make_per_tensor_quantized_tensor(
        torch.from_numpy(w.T.copy()), 1 / 128, 0), None)
        for w in (weights["embed"], *weights["body"], weights["head"][:, :1])]

    def run(x):
        h = torch._make_per_tensor_quantized_tensor(x, 1.0, 0)
        for p in packed[:-1]:
            h = q.linear_relu(h, p, 1.0, 0)
        return q.linear_dynamic(h.dequantize(), packed[-1]).squeeze(1)
    return run


@torch.no_grad()
def measure(name, run, x, truth, batch, seconds=6):
    run(x[:batch])
    scores = torch.cat([run(b) for b in x.split(batch)])
    acc = ((scores > 0) == truth).float().mean().item()
    rates, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end or len(rates) < 3:
        t0 = time.perf_counter()
        n = 0
        for b in x.split(batch):
            run(b)
            n += len(b)
            if time.perf_counter() - t0 > 2:
                break
        rates.append(n / (time.perf_counter() - t0) / 1e6)
    print(f"{name:14s} batch={batch:6d} {np.median(rates):7.3f} M events/s  accuracy={acc:.4f}", flush=True)


if __name__ == "__main__":
    f = np.load(sys.argv[1])
    data = torch.load("data/higgs_full/HIGGS.pt", weights_only=True, mmap=True)
    x = quantize_inputs(data["test_features"], torch.from_numpy(f["lo"]), torch.from_numpy(f["hi"]))
    truth = data["test_labels"].reshape(-1) > 0.5
    torch.set_num_threads(12)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, INT8 engine {torch.backends.quantized.engine}")
    for batch in (256, 1024, 4096, 16384, 65536):
        measure("cpu float32", float_net(f, "cpu", torch.float32), x, truth, batch)
        measure("cpu int8", int8_net(f), x, truth, batch)
    if torch.cuda.is_available():
        for batch in (4096, 16384, 65536, 262144):
            for dtype in (torch.float32, torch.float16):
                measure(f"gpu {str(dtype)[6:]}", float_net(f, "cuda", dtype), x, truth, batch)
