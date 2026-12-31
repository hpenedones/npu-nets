"""Build or measure the matrix-only network on all 32 tiles.

resident N: every tile applies its own layer N times to its own batch (ceiling).
pipe N:     28 -> 128 -> 30 distinct 128x128 layers -> score, N batches of 64.
higgs N:    the same pipeline with trained weights ($WEIGHTS) on the HIGGS test set.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

SHIFT, HEAD_SHIFT, B, H, INPUTS = 7, 6, 64, 128, 32


def blocks(a):
    """Row-major [..., m, n] -> 8x8 blocks, row blocks first."""
    *lead, m, n = a.shape
    return a.reshape(*lead, m // 8, 8, n // 8, 8).swapaxes(-3, -2).reshape(*lead, -1)


def panels(w):
    """Weights in the order the kernel reads them: panels of four column blocks."""
    k, n = w.shape
    return np.concatenate([blocks(w[:, j:j + 32]) for j in range(0, n, 32)])


def apply(x, w):
    # |acc| <= 128*255*128 < 2**24, so float32 is exact.
    acc = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.int32)
    return ((acc + (1 << SHIFT - 1)) >> SHIFT).clip(0, 255).astype(np.uint8)


def random_layer(seed):
    """Near-identity permutation plus dense signed noise: information survives."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(-5, 6, (H // 2, H), dtype=np.int8)
    w = np.concatenate([noise, -noise])
    w[np.arange(H), (np.arange(H) + 1) % H] = 127
    return w


def synthetic():
    rng = np.random.default_rng(116)
    embed = rng.integers(-40, 60, (INPUTS, H), dtype=np.int8)
    head = np.zeros((H, 8), np.int8)
    head[:, 0] = rng.integers(-100, 101, H)
    return dict(embed=embed, body=np.stack([random_layer(i) for i in range(30)]), head=head)


def arr(n, dtype=np.uint8):
    return np.ndarray[(n,), np.dtype[dtype]]


def program(rt):
    from aie.iron import Program
    from aie.iron.device import NPU2
    from aie.iron.placers import SequentialPlacer
    return Program(NPU2(), rt).resolve_program(SequentialPlacer())


def resident_design():
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, Kernel, ObjectFifo, Runtime, Worker
    from aie.iron.device import Tile

    out = B * H
    fn = Kernel("repeat", "net.a", [arr(out), arr(H * H, np.int8), arr(out), arr(out)])

    def work(go, result, x, w, scratch, f):
        go.acquire(1)
        f(x, w, result.acquire(1), scratch)
        result.release(1)
        go.release(1)

    workers, channels = [], []
    for col in range(8):
        go = ObjectFifo(arr(64), depth=1, name=f"go{col}")
        res = ObjectFifo(arr(4 * out), depth=1, name=f"res{col}")
        parts = res.prod().join([k * out for k in range(4)], placement=Tile(col, 1), obj_types=[arr(out)] * 4)
        for row, part in enumerate(parts):
            i = 4 * col + row
            x, w = resident_fixture(i)
            workers.append(Worker(work, fn_args=[
                go.cons(), part.prod(), Buffer(initial_value=blocks(x), name=f"x{i}"),
                Buffer(initial_value=panels(w), name=f"w{i}"), Buffer(arr(out), name=f"s{i}"), fn],
                placement=Tile(col, row + 2), stack_size=1024))
        channels.append((go, res))
    rt = Runtime()
    with rt.sequence(arr(64), arr(32 * out)) as (src, dst):
        rt.start(*workers)
        tg = rt.task_group()
        for col, (go, res) in enumerate(channels):
            rt.fill(go.prod(), src, placement=Tile(col, 0), task_group=tg)
            tap = TensorAccessPattern((32, out), col * 4 * out, [1, 1, 4 * out // 256, 256], [0, 0, 256, 1])
            rt.drain(res.cons(), dst, tap=tap, placement=Tile(col, 0), wait=True, task_group=tg)
        rt.finish_task_group(tg)
    return program(rt)


def resident_fixture(i):
    x = np.random.default_rng(500 + i).integers(0, 256, (B, H), dtype=np.uint8)
    return x, random_layer(100 + i)


def pipe_design(batches, weights):
    from aie.iron import Buffer, Kernel, ObjectFifo, Runtime, Worker
    from aie.iron.device import Tile
    from resmlp.design import snake_tile_order

    act, matrix = arr(B * H), arr(H * H, np.int8)
    layer = Kernel("layer", "net.a", [act, matrix, act])
    embed = Kernel("embed", "net.a", [arr(B * INPUTS), arr(INPUTS * H, np.int8), act])
    head = Kernel("head", "net.a", [act, arr(H * 8, np.int8), arr(B * 8, np.int16)])

    def work(src, dst, w, f):
        f(src.acquire(1), w, dst.acquire(1))
        src.release(1)
        dst.release(1)

    types = [arr(B * INPUTS)] + [act] * 31 + [arr(B * 8, np.int16)]
    fifos = [ObjectFifo(t, depth=2, name=f"act{i}") for i, t in enumerate(types)]
    stages = [(embed, weights["embed"])] + [(layer, w) for w in weights["body"]] + [(head, weights["head"])]
    workers = [Worker(work, fn_args=[fifos[i].cons(), fifos[i + 1].prod(),
                                     Buffer(initial_value=panels(w), name=f"w{i}"), f],
                      placement=Tile(*coord), stack_size=1024)
               for i, ((f, w), coord) in enumerate(zip(stages, snake_tile_order(8), strict=True))]
    rt = Runtime()
    with rt.sequence(arr(batches * B * INPUTS), arr(batches * B * 8, np.int16)) as (src, dst):
        rt.start(*workers)
        tg = rt.task_group()
        rt.fill(fifos[0].prod(), src, task_group=tg)
        rt.drain(fifos[-1].cons(), dst, wait=True, task_group=tg)
        rt.finish_task_group(tg)
    return program(rt)


def summary(times, macs, **extra):
    us = float(np.median(times))
    return dict(extra, median_us=us, min_us=min(times), max_us=max(times),
                TOPS=round(2 * macs / us / 1e6, 2), verified=True)


def run_resident(reps, trials=15):
    from benchmarks.int8.tile.xrt_gate import dispatch
    refs = []
    for i in range(32):
        h, w = resident_fixture(i)
        for _ in range(reps):
            prev, h = h, apply(h, w)
        assert np.unique(h).size > 16 and not np.array_equal(prev, h), "fixture collapsed"
        refs.append(blocks(h))
    ref, times, cycles = np.concatenate(refs), [], []
    timed = bool(os.environ.get("CYCLES"))
    with dispatch(64, ref.size) as run:
        for t in range(trials + 3):
            got, us = run(np.full(64, t, np.uint8), ~ref)
            got = got.view(np.uint8).reshape(32, -1)
            if timed:  # the counter replaces the first 4 bytes of each tile's output
                cycles.append(got[:, :4].copy().view(np.uint32).ravel())
                got[:, :4] = ref.reshape(32, -1)[:, :4]
            np.testing.assert_array_equal(got.ravel(), ref)
            times.append(us)
    extra = {}
    if timed:
        c = np.array(cycles[3:], dtype=float)
        per_layer = c / reps
        extra = dict(cycles_per_layer=[per_layer.min(), per_layer.max()],
                     mac_utilization=round(B * H * H / 512 / np.median(per_layer), 4),
                     clock_GHz=round(float(np.median(c.max(1) / times[3:])) / 1e3, 3))
    return summary(times[3:], 32 * reps * B * H * H, mode="resident", reps=reps, **extra)


def load_weights():
    f = np.load(os.environ["WEIGHTS"])
    return {k: f[k] for k in ("embed", "body", "head")}, f["lo"], f["hi"]


def run_higgs(batches, trials=8):
    """Score the whole test set; every raw NPU output must equal the NumPy oracle."""
    import torch
    from sklearn.metrics import roc_auc_score
    from benchmarks.int8.tile.xrt_gate import dispatch
    from benchmarks.pure.model import integer_forward, quantize_inputs

    weights, lo, hi = load_weights()
    data = torch.load(os.environ["HIGGS"], weights_only=True, mmap=True)
    x = quantize_inputs(data["test_features"], torch.from_numpy(lo), torch.from_numpy(hi)).numpy()
    truth, n, size = data["test_labels"].numpy().reshape(-1), len(x), batches * B
    x = np.concatenate([x, np.zeros((-n % size, INPUTS), np.uint8)])
    ref = np.concatenate([integer_forward(c, weights) for c in np.array_split(x, 64)])
    chunks = [(blocks(c.reshape(batches, B, INPUTS)), blocks(r.reshape(batches, B, 8)).ravel())
              for c, r in zip(x.reshape(-1, size, INPUTS), ref.reshape(-1, size, 8))]
    times, wall = [], []
    with dispatch(size * INPUTS, size * 16) as run:
        for t in range(trials + 1):
            scores = []
            for inp, expected in chunks:
                got, us = run(inp, ~expected)
                got = got.view(np.int16)
                np.testing.assert_array_equal(got, expected)
                scores.append(got.reshape(-1, 8, 8)[:, :, 0].ravel())
                if t:
                    times.append(us)
        for t in range(trials + 1):  # uint8 host rows in, scores out
            t0 = perf_counter_ns()
            for c in x.reshape(-1, size, INPUTS):
                got, _ = run(blocks(c.reshape(batches, B, INPUTS)))
                got.view(np.int16).reshape(-1, 8, 8)[:, :, 0].copy()
            if t:
                wall.append((perf_counter_ns() - t0) / 1000)
    scores = np.concatenate(scores)[:n]
    macs = size * sum(w.size for w in weights.values())
    return summary(times, macs, mode="higgs", batches=batches, n_test=n,
                   launch_Mev_s=round(size / np.median(times), 2),
                   host_Mev_s=round(len(x) / np.median(wall), 2),
                   npu_accuracy=round(float(((scores > 0) == truth).mean()), 5),
                   npu_auc=round(float(roc_auc_score(truth, scores)), 5))


def run_pipe(batches, weights, trials=15):
    from benchmarks.int8.tile.xrt_gate import dispatch
    fixtures = []
    for seed in range(2):
        x = np.random.default_rng(900 + seed).integers(0, 256, (batches * B, INPUTS), dtype=np.uint8)
        h = apply(x, weights["embed"])
        for w in weights["body"]:
            h = apply(h, w)
        acc = (h.astype(np.float32) @ weights["head"].astype(np.float32)).astype(np.int32)
        ref = ((acc + (1 << HEAD_SHIFT - 1)) >> HEAD_SHIFT).clip(-32768, 32767).astype(np.int16)
        assert np.unique(ref[:, 0]).size > 100, "fixture collapsed"
        fixtures.append((x, blocks(ref.reshape(batches, B, 8)).ravel(), ref[:, 0]))
    times, wall = [], []
    with dispatch(fixtures[0][0].size, fixtures[0][1].nbytes) as run:
        for t in range(trials + 3):
            x, ref, _ = fixtures[t % 2]
            got, us = run(blocks(x.reshape(batches, B, INPUTS)), ~ref)
            np.testing.assert_array_equal(got.view(np.int16), ref)
            times.append(us)
        for t in range(trials + 3):  # uint8 host rows in, scores out
            x, _, scores = fixtures[t % 2]
            t0 = perf_counter_ns()
            got, _ = run(blocks(x.reshape(batches, B, INPUTS)))
            out = got.view(np.int16).reshape(-1, 8, 8)[:, :, 0].copy()
            wall.append((perf_counter_ns() - t0) / 1000)
            np.testing.assert_array_equal(out.ravel(), scores)
    macs = batches * B * sum(w.size for w in (weights["embed"], weights["body"], weights["head"]))
    return summary(times[3:], macs, mode="pipe", batches=batches, events=batches * B,
                   launch_Mev_s=round(batches * B / np.median(times[3:]), 2),
                   host_Mev_s=round(batches * B / np.median(wall[3:]), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["design", "run"])
    p.add_argument("mode", choices=["resident", "pipe", "higgs"])
    p.add_argument("n", type=int)
    a = p.parse_args()
    if a.action == "design":
        design = (resident_design() if a.mode == "resident" else
                  pipe_design(a.n, synthetic() if a.mode == "pipe" else load_weights()[0]))
        Path("tile.mlir").write_text(str(design))
    else:
        result = (run_resident(a.n) if a.mode == "resident" else
                  run_pipe(a.n, synthetic()) if a.mode == "pipe" else run_higgs(a.n))
        print(json.dumps(result))
