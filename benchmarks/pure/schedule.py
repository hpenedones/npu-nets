"""Emit the dense layer as an explicit AIE2P schedule.

One row block (8 events x N outputs) is a single software-pipelined block:
every cycle issues one 8x8x8 vmac and one weight load; every fourth cycle
also loads an activation block. Operand loads for a panel are issued while
the previous panel is still computing, so there are no bubbles between
panels or between hardware-loop iterations.

Latencies used (core is an exposed pipeline): vld -> vmac 7, last vmac -> srs 6.
"""
import sys
from collections import defaultdict

LOAD, DRAIN = 7, 6
ROWS = 8  # blocks of 8 events per call


def layer(name, K, N, shift, mode=0x108):
    k, panels = K // 8, N // 32
    body = 4 * k * panels
    ops = defaultdict(dict)  # cycle within the loop -> slot -> instruction

    def put(t, slot, text):
        t %= body  # modulo schedule: early loads / late stores wrap around
        if slot in ops[t]:
            raise ValueError(f"slot {slot} used twice at {t}")
        ops[t][slot] = text

    for t in range(body):  # t: issue cycle of one MAC
        panel, step, j = t // (4 * k), t // 4 % k, t % 4
        last_step, last_panel = step == k - 1, panel == panels - 1
        # x1 holds each weight block for exactly one cycle, x0 an activation for four.
        put(t - LOAD, "b", f"vldb x1, [p1], {'m1' if t == body - 1 else '#0x40'}")
        if j == 0:
            put(t - LOAD, "a", f"vlda x0, [p0], {'m0' if last_step and not last_panel else '#0x40'}")
        put(t, "v", f"vmac dm{j}, dm{j}, x0, x1, r1" if step else f"vmul dm{j}, x0, x1, r1")
        if last_step:
            wraps = last_panel and j == 3
            put(t + DRAIN, "s", f"vst.srs.4x dm{j}, s0, srssign0, [p2], {'m2' if wraps else '#0x40'}")
    # A row's last panel is stored during the next iteration. So iteration 0
    # stores junk into the final panel (rewritten by the epilogue), then m2
    # rewinds to y; every later iteration steps forward normally.
    put(DRAIN + 4, "m", "mov m2, r5")

    def bundle(t, only=None):
        o = {k: v for k, v in ops[t % body].items() if not only or k in only}
        return "\t" + "; ".join([o.get("a", "nopa"), o.get("b", "nopb"), o.get("s", "nops")]
                                + (["nopx", o["m"]] if "m" in o else ["nopxm"])
                                + [o.get("v", "nopv")])

    out = f"""\t.section .text.{name},"ax",@progbits
\t.globl {name}
\t.p2align 4
\t.type {name},@function
{name}:
\tmova r0, #{shift}; movxm m1, #{-(K * N - 64)}
\tmova r4, #{ROWS}; movxm m0, #{-(K * 8 - 64)}
\tmova r5, #64; movxm m2, #{-(ROWS * 8 * N - 64)}
\tmovxm m3, #{ROWS * 8 * N - 256}
\tmovxm r1, #{mode:#x}
\tpadda [p2], m3; mov r2, crrnd
\tmov r3, crsat
\tmov s0, r0
\tmov crrnd, #0x9
\tmov crsat, #0x1
\tmov crsrsmode, #0x0
\tadd.nc lc, r4, #0x0
\tmovxm ls, #.L{name}_loop
\tmovxm le, #.L{name}_end
\t.p2align 4
""".splitlines()
    out += [bundle(t, "ab") for t in range(-LOAD, 0)]
    out += [f".L{name}_loop:"] + [bundle(t) for t in range(body - 1)]
    out += [f".L{name}_end:", bundle(body - 1)]
    out += [bundle(t, "s") for t in range(DRAIN)]
    out += ["\tret lr", "\tnop", "\tnop", "\tnop", "\tmov crrnd, r2", "\tmov crsat, r3",
            f".Lfunc_{name}:", f"\t.size {name}, .Lfunc_{name}-{name}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    shift = int(sys.argv[1])
    print(layer("layer", 128, 128, shift) + layer("embed", 32, 128, shift))
