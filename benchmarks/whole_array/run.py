import sys, time, json, argparse
import numpy as np
if not hasattr(np, "bool"):
    np.bool = np.bool_
import pyxrt

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--dtin"); ap.add_argument("--dtout")
ap.add_argument("-M", type=int); ap.add_argument("-K", type=int); ap.add_argument("-N", type=int)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--chain", type=int, default=0, help="chain L layers (needs K==N, bf16/bf16 or i8->i8 not supported)")
ap.add_argument("--relu_host", action="store_true")
a = ap.parse_args()

NP = {"bf16": np.uint16, "i8": np.int8, "i16": np.int16, "f32": np.float32, "i32": np.int32}
def to_bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
def from_bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)

dev = pyxrt.device(0)
xb = pyxrt.xclbin(a.dir + "/final.xclbin")
dev.register_xclbin(xb)
ctx = pyxrt.hw_context(dev, xb.get_uuid())
kname = xb.get_kernels()[0].get_name()
k = pyxrt.kernel(ctx, kname)
insts = np.fromfile(a.dir + "/insts.txt", dtype=np.uint32)
bi = pyxrt.bo(dev, insts.nbytes, pyxrt.bo.cacheable, k.group_id(1))
bi.write(insts.tobytes(), 0); bi.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

M, K, N = a.M, a.K, a.N
szin = np.dtype(NP[a.dtin]).itemsize; szout = np.dtype(NP[a.dtout]).itemsize
def mk(nbytes, gid):
    return pyxrt.bo(dev, nbytes, pyxrt.bo.host_only, k.group_id(gid))
bA = mk(M * K * szin, 3); bB = mk(K * N * szin, 4); bC = mk(M * N * szout, 5)
bT = mk(1, 6); bTr = mk(4, 7)
rng = np.random.default_rng(0)
if a.dtin == "bf16":
    A = rng.standard_normal((M, K), dtype=np.float32) * 0.5
    B = rng.standard_normal((K, N), dtype=np.float32) * 0.5
    bA.write(to_bf16(A).tobytes(), 0); bB.write(to_bf16(B).tobytes(), 0)
    A = from_bf16(to_bf16(A)); B = from_bf16(to_bf16(B))
else:
    A = rng.integers(-8, 8, (M, K)).astype(NP[a.dtin]); B = rng.integers(-8, 8, (K, N)).astype(NP[a.dtin])
    bA.write(A.tobytes(), 0); bB.write(B.tobytes(), 0)
for b in (bA, bB, bC):
    b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

def go(ba, bb, bc):
    r = k(3, bi, len(insts), ba, bb, bc, bT, bTr)
    s = r.wait()
    assert s == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED, s

for _ in range(3): go(bA, bB, bC)
ts = []
for _ in range(a.iters):
    t = time.perf_counter(); go(bA, bB, bC); ts.append(time.perf_counter() - t)
ts = np.array(ts)
bC.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
raw = np.frombuffer(bC.read(M * N * szout, 0), dtype=NP[a.dtout]).reshape(M, N)
C = from_bf16(raw) if a.dtout == "bf16" else raw.astype(np.float64)
ref = A.astype(np.float64) @ B.astype(np.float64)
rows = rng.integers(0, M, 64)
err = np.abs(C[rows] - ref[rows]).max() / (np.abs(ref[rows]).max() + 1e-9)
flops = 2.0 * M * K * N
res = dict(M=M, K=K, N=N, dtin=a.dtin, dtout=a.dtout, mean_ms=ts.mean() * 1e3, min_ms=ts.min() * 1e3,
           tflops_mean=flops / ts.mean() / 1e12, tflops_best=flops / ts.min() / 1e12, rel_err=float(err))

if a.chain:
    assert K == N and a.dtin == a.dtout == "bf16"
    L = a.chain
    Ws = []
    for i in range(L):
        W = mk(K * N * 2, 4)
        W.write(to_bf16(rng.standard_normal((K, N), dtype=np.float32) * 0.05).tobytes(), 0)
        W.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE); Ws.append(W)
    act = [bA, mk(M * K * 2, 5)]
    # layer i reads act[i%2], writes act[(i+1)%2]
    def chain():
        for i in range(L):
            go(act[i % 2], Ws[i], act[(i + 1) % 2])
            if a.relu_host:
                src = act[(i + 1) % 2]
                src.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                x = np.frombuffer(src.read(M * N * 2, 0), dtype=np.uint16).copy()
                x[(x & 0x8000) != 0] = 0
                src.write(x.tobytes(), 0)
                src.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    for _ in range(2): chain()
    cts = []
    for _ in range(max(5, a.iters // 4)):
        t = time.perf_counter(); chain(); cts.append(time.perf_counter() - t)
    cts = np.array(cts)
    res.update(chain_L=L, relu_host=a.relu_host, chain_mean_ms=cts.mean() * 1e3, chain_min_ms=cts.min() * 1e3,
               chain_samples_per_s=M / cts.mean(), chain_tflops=L * flops / cts.mean() / 1e12)
print(json.dumps(res))
