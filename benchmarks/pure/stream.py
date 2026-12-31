"""Continuous scoring: the host fills the next buffer while the NPU works.

The tiles' DMA engines reorder the data, so the host only writes plain rows
into NPU-visible memory and reads plain scores back.
"""
import ctypes
from collections import deque
from pathlib import Path
import subprocess

import numpy as np
import torch

INPUTS, FEATURES, ONE = 32, 28, 64


def copy_rows(rows, out):
    np.copyto(out, rows)


def quantizer(lo, hi):
    """Compile quantize.c next to the design and wrap it as a fill function."""
    lib = Path("quantize.so").resolve()
    subprocess.run(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-fno-math-errno",
                    "-fno-trapping-math", "-shared", "-fPIC", "-o", str(lib),
                    str(Path(__file__).with_name("quantize.c")), "-lm"], check=True)
    fn = ctypes.CDLL(str(lib)).quantize
    ptr = ctypes.c_void_p
    fn.argtypes, fn.restype = [ptr, ptr, ptr, ptr, ctypes.c_long], None
    # Divide in PyTorch, as training did: NumPy differs in the last bit, which
    # moves a common feature value across a rounding tie.
    scale = (255 / (torch.from_numpy(hi) - torch.from_numpy(lo))).numpy()
    assert lo.dtype == scale.dtype == np.float32

    def fill(raw, out):
        assert raw.dtype == np.float32 and raw.flags.c_contiguous and raw.shape[1:] == (FEATURES,)
        fn(raw.ctypes.data, lo.ctypes.data, scale.ctypes.data, out.ctypes.data, len(raw))
    return fill


class Stream:
    """A ring of input/output buffers on an open Dispatch."""

    def __init__(self, npu, size, slots=3):
        xrt, self.npu, self.size = npu.xrt, npu, size

        def buffer(nbytes, arg):
            return xrt.bo(npu.dev, nbytes, xrt.bo.flags.host_only, npu.kernel.group_id(arg))
        self.slots = []
        for _ in range(slots):
            src, dst = buffer(size * INPUTS, 3), buffer(size * 2, 4)
            rows = np.frombuffer(src.map(), np.uint8).reshape(size, INPUTS)
            rows[:, FEATURES:] = ONE, 255, 255, 255
            self.slots.append((src, dst, rows, np.frombuffer(dst.map(), np.int16)))

    def __call__(self, data, fill, scores):
        """Score len(data) events, a multiple of the dispatch size, into scores."""
        assert len(data) == len(scores) and len(data) % self.size == 0
        npu, free, busy = self.npu, deque(self.slots), deque()

        def finish():
            run, slot, start = busy.popleft()
            if run.wait(5000) != npu.xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                raise RuntimeError("XRT dispatch did not complete")
            slot[1].sync(npu.fr)
            scores[start:start + self.size] = slot[3]
            free.append(slot)

        for start in range(0, len(data), self.size):
            if not free:
                finish()
            slot = free.popleft()
            fill(data[start:start + self.size], slot[2])
            slot[0].sync(npu.to)
            busy.append((npu.kernel(3, npu.ins, npu.words, slot[0], slot[1]), slot, start))
        while busy:
            finish()
