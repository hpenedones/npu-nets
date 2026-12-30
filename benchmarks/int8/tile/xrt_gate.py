"""Locked XRT context, poisoned outputs and bounded waits shared by hardware checks."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, perf_counter_ns, sleep

import numpy as np


def idle():
    text = subprocess.check_output(
        ["/opt/xilinx/xrt/bin/xrt-smi", "examine", "--report", "aie-partitions"],
        text=True,
        timeout=10,
    )
    if (
        text.count("No hardware contexts running on device") != 1
        or text.count("NPU Strix") != 1
    ):
        raise RuntimeError("Device is not verifiably idle:\n" + text)


def sole_context():
    path = Path("context-live.json")
    subprocess.run(
        [
            "/opt/xilinx/xrt/bin/xrt-smi",
            "examine",
            "--report",
            "aie-partitions",
            "--format",
            "JSON",
            "-o",
            str(path),
            "--force",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        timeout=10,
    )
    (dev,) = json.loads(path.read_text())["devices"]
    contexts = [
        c for p in dev["aie_partitions"]["partitions"] for c in p["hw_contexts"]
    ]
    if len(contexts) != 1 or int(contexts[0]["pid"]) != os.getpid():
        raise RuntimeError("Unexpected hardware context: refusing to benchmark")


@contextmanager
def lease():
    with open("/tmp/npu.lock", "rb") as lock:
        deadline = monotonic() + 30
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if monotonic() >= deadline:
                    raise TimeoutError("NPU lock unavailable")
                sleep(0.25)
        idle()
        try:
            yield
        finally:
            idle()


class Dispatch:
    def __init__(self, src_size, dst_size):
        import pyxrt as xrt

        self.xrt = xrt
        self.dev = xrt.device(0)
        binary = xrt.xclbin("tile.xclbin")
        self.dev.register_xclbin(binary)
        self.ctx = xrt.hw_context(self.dev, binary.get_uuid())
        self.kernel = xrt.kernel(self.ctx, "MLIR_AIE")
        ins = Path("tile.bin").read_bytes()
        self.words = len(ins) // 4
        self.ins = xrt.bo(
            self.dev, len(ins), xrt.bo.flags.cacheable, self.kernel.group_id(1)
        )
        self.to = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        self.fr = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        self.ins.write(ins, 0)
        self.ins.sync(self.to)
        self.src, self.dst = [
            xrt.bo(self.dev, sz, xrt.bo.flags.host_only, self.kernel.group_id(i))
            for i, sz in [(3, src_size), (4, dst_size)]
        ]
        self.dst_size = dst_size

    def close(self):
        # Release BOs, context and device in-lease, including on a failed check.
        del self.src, self.dst, self.ins, self.kernel, self.ctx, self.dev

    def __call__(self, inp, poison=None):
        self.src.write(np.ascontiguousarray(inp).view(np.uint8).ravel(), 0)
        self.src.sync(self.to)
        if poison is not None:
            self.dst.write(poison.view(np.uint8).ravel(), 0)
            self.dst.sync(self.to)
        start = perf_counter_ns()
        run = self.kernel(3, self.ins, self.words, self.src, self.dst)
        status = run.wait(5000)
        elapsed = (perf_counter_ns() - start) / 1000
        if status != self.xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"XRT dispatch did not complete: {status}")
        self.dst.sync(self.fr)
        return np.array(self.dst.read(self.dst_size, 0), copy=True), elapsed


@contextmanager
def dispatch(src_size, dst_size):
    with lease():
        runner = Dispatch(src_size, dst_size)
        try:
            sole_context()
            yield runner
            sole_context()
        finally:
            runner.close()


def resident(fixtures, n, r, report=True):
    fixtures = list(fixtures)
    with dispatch(2048, 2048) as runner:
        times = []
        for trial in range(6):
            for inp, ref in fixtures:
                got, us = runner(inp, ~ref)
                np.testing.assert_array_equal(got.view(np.int8), ref)
                if trial:
                    times.append(us)
    lo, med, hi = np.percentile(times, [10, 50, 90])
    if report:
        print(
            f"PASS inner={n} R={r} checks=12 dispatch_us={med:.2f} [{lo:.2f},{hi:.2f}] "
            f"M_sample_layers/s={64*r/med:.5f} useful_GOP/s={4*64*32*n*r/med/1000:.3f}"
        )
    return med
