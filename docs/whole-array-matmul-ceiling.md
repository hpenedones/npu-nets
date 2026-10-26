# Whole-array matmul ceiling on XDNA2 (Ryzen AI 9 HX 370)

Goal: how much of NPU peak does AMD's reference *whole-array* GEMM reach, as a ceiling for a "few very wide layers" network?
Our HIGGS residual-MLP (H=32..128, weights resident) reaches only ~3-4 TFLOPS (~7%).

## Setup

- Design: `programming_examples/basic/matrix_multiplication/whole_array/whole_array.py` from **mlir-aie tag v1.2.1**
  (the checkout in `/tmp/npu-bench-mlir-aie` is v1.3.x and its Python API, e.g. `external_func(link_with=...)`, does not work with the
  installed mlir-aie 1.2.1 wheel). Kernel: `aie_kernels/aie2p/mm.cc`. All 8 columns x 4 rows = 32 cores (`--n-aie-cols 8`), Peano toolchain, no Chess.
- Built with `aiecc.py` (peano); run with a small pyxrt host (`benchmarks/whole_array/run.py`; the C++ host was not needed).
  Time = one `kernel(...)`+`wait()` including instruction dispatch, with A/B/C already resident in host-visible BOs (no H2D/D2H sync). Mean of 20-30 runs after 3 warmups.
- Correctness: 64 random rows checked against numpy. f32/i32 outputs match (rel err ~1e-6 / 0). `bf16>bf16` has rel err 0.03-0.3 (bf16 accumulate/rounding in the kernel; larger K -> worse). `bf16` with bfp16 emulation adds ~1e-2. `i8>i8` saturates on random data (value check meaningless); use `i8>i32` for exactness.
- **Peak assumption**: 32 tiles x 512 MACs/cycle x 2 FLOP x 1.5 GHz = **49.2 TOPS** (the 1.5 GHz clock is assumed, not measured). The bf16 kernel only reaches 512 MAC/cycle in bfp16-emulation mode (`--emulate-bf16-mmul-with-bfp16`, 8x8x8 microkernel); native bf16 mmul is 4x8x8 (256 MAC/cycle, i.e. 24.6 TOPS peak), so native bf16 percentages are doubly pessimistic.
- Tile sizes (m x k x n per core) were swept; larger **n** tiles help most. L1 (64 KB) limits bf16/f32-out/i32-out to roughly 64x32x128 / 64x64x64; `i8>i8` fits 64x32x256. Best tile per shape is shown. Shapes not divisible by 8 cols x n use smaller n.
- Not available/not tried: true BFP16 data (`ml/block_datatypes/.../whole_array`, `mm_bfp.cc`) - not built; the emulation mode above is the closest bf16 path.

## Results (best tile per row, TFLOPS = 2MKN / time, % of 49.2)

Excerpt (full table: `python benchmarks/whole_array/best.py`, raw data `benchmarks/whole_array/results.jsonl`).

| M x K x N | bf16 (bfp16-emu, bf16 out) ms / TFLOPS / % | i8>i32 ms / TFLOPS / % | i8>i8 ms / TFLOPS / % |
|---|---|---|---|
| 512x512x512 | 0.127 / 2.1 / 4.3% | 0.166 / 1.6 / 3.3% | 0.116 / 2.3 / 4.7% |
| 1024x1024x1024 | 0.332 / 6.5 / 13.1% | 0.318 / 6.7 / 13.7% | 0.271 / 7.9 / 16.2% |
| 2048x2048x2048 | 2.166 / 7.9 / 16.1% | 2.107 / 8.2 / 16.6% | 1.003 / 17.1 / 34.8% |
| 4096x4096x4096 | 16.27 / 8.4 / 17.2% | 15.93 / 8.6 / 17.6% | 7.90 / 17.4 / 35.4% |
| 256x2048x2048 | 0.361 / 6.0 / 12.1% | 0.355 / 6.0 / 12.3% | 0.251 / 8.6 / 17.4% |
| 512x2048x2048 | 0.621 / 6.9 / 14.1% | 0.644 / 6.7 / 13.6% | 0.377 / 11.4 / 23.2% |
| 1024x2048x2048 | 1.138 / 7.5 / 15.4% | 1.065 / 8.1 / 16.4% | 0.562 / 15.3 / 31.1% |
| 256x4096x4096 | 1.122 / 7.7 / 15.6% | 1.367 / 6.3 / 12.8% | 0.584 / 14.7 / 29.9% |
| 512x4096x4096 | 2.159 / 8.0 / 16.2% | 2.463 / 7.0 / 14.2% | 1.100 / 15.6 / 31.8% |
| 1024x4096x4096 | 4.285 / 8.0 / 16.3% | 4.055 / 8.5 / 17.2% | 2.114 / 16.3 / 33.1% |

Other bf16 variants (512x4096x4096): native bf16 mmul `bf16>bf16` 2.9 TFLOPS (5.9%); `bf16>f32` out 1.8 (native) / 4.8 TFLOPS (bfp16-emu).

Takeaways:
- Best achievable with this reference design is **~8 TFLOPS bf16 (~16%)** and **~17 TOPS int8 (~35%)**; it plateaus already at 1024-2048 sizes, so more size does not help.
- Skinny batched-layer shapes (M=512, K=N=2048/4096) get the same ~7-8 TFLOPS bf16 / ~11-16 TOPS int8 as big squares; M=256 is slightly worse. So B=512 is large enough to amortize.
- This is ~2-2.5x our current resident HIGGS design for bf16 and ~4-5x for int8, not the 50 TOPS peak. The example is DMA/L1-bound (A and B tiles re-streamed from DDR through the memtiles), not compute-bound; the shape of the curve (n-tile size dominates) supports that.

## Chain of layers (bf16, M=B=512, bfp16-emu, tile 64x32x128)

L back-to-back GEMMs (separate dispatches, activations stay in device-visible BOs, ping-pong A/C; each layer has its own weight BO). **No activation/residual is applied** in the fast row, so it is an upper bound; ReLU is not fused in the reference kernel. The "host ReLU" row does sync+numpy+sync per layer and is a pessimistic lower bound (a fused or on-device ReLU would sit near the fast row).

| K=N | L | no activation: ms / samples/s / TFLOPS | host ReLU: ms / samples/s |
|---|---|---|---|
| 2048 | 3 | 1.85 / 276k / 6.9 | 12.8 / 40k |
| 2048 | 6 | 3.59 / 143k / 7.2 | 24.9 / 21k |
| 4096 | 3 | 6.32 / 81k / 8.2 | 27.3 / 19k |
| 4096 | 6 | 12.2 / 42k / 8.4 | 54.3 / 9k |

Per-dispatch overhead is small (single 512x512x512 call is 0.13-0.2 ms), so chains scale linearly in L. Estimated wide-shallow MLP end-to-end at B=512: ~140-275k samples/s for 3-6 layers of width 2048 with fused activation (compute only, ~7 TFLOPS), ~40-80k samples/s at width 4096. int8 (`i8>i8`, ~2x faster, requantization not modeled) would give roughly 2x those numbers. Whether this beats the current HIGGS design depends on the model-size/accuracy tradeoff; the ceiling is ~8 TFLOPS bf16 / ~17 TOPS int8, regardless.

## Reproduce

```
cd benchmarks/whole_array
git clone --depth 1 --branch v1.2.1 https://github.com/Xilinx/mlir-aie.git /tmp/wa/m121
./build.sh bf16 bf16 512 4096 4096 64 32 128 8 1   # dtin dtout M K N m k n cols emulate_bfp16
flock /tmp/npu.lock python run.py /tmp/wa/out/bf16_bf16_512x4096x4096_64x32x128_8c_e1 --dtin bf16 --dtout bf16 -M 512 -K 4096 -N 4096 [--chain 6]
```
(`env.sh` sets PYTHONPATH=/opt/xilinx/xrt/python and the venv/peano paths; `run.py` shims `np.bool`.)
