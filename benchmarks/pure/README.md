# A network that is only matrix multiplies

`28 features + 4 constants -> 128 -> 30 distinct 128x128 layers -> score`, one
layer per tile. Each layer is `y = clip(round(x W / 128), 0, 255)` with uint8
activations and int8 weights. The clip at 0 is the ReLU, a 127 on the diagonal
of `W` is the skip connection, and a constant channel can supply the bias.

`schedule.py` generates the inner loop: one `vmac` and one weight load per cycle.

| Test (synthetic weights, every output checked) | TOPS |
|---|---:|
| `resident 16384`: each tile repeats its own layer | 42.9-47.4 |
| `pipe 4096`: distinct layers, 262,144 events per dispatch | 35.7-42.4 |
| `pipe 64`: distinct layers, 4,096 events per dispatch | 17.5 |

TOPS = 2 x executed MACs / launch-to-completion time, medians of 15 dispatches,
range over separate runs in the Default power mode.

The core counter (`CYCLES=1`) reads 2,089 cycles per resident layer against an
ideal 2,048: 98.0% MAC utilization. That figure is for the resident test only;
pipeline utilization has not been measured. The clock implied by dispatch time
was 1.33-1.40 GHz in those runs, and the advertised 50 TOPS needs about 1.53 GHz.

## Trained on HIGGS

Accuracy on the 500,000-event test set, scored on the NPU, is 78.17% with ROC
AUC 0.8673. Every NPU output equals the integer reference. One seed, 15 epochs,
about 20 minutes on a Radeon 890M; weights chosen on 100k validation events.

| Events per dispatch | Dispatch | NPU events/s | With host | TOPS, five runs |
|---:|---:|---:|---:|---:|
| 4,096 | 0.20 ms | 20.6M | 16.2M | 20.4-20.7 |
| 16,384 | 0.42 ms | 39.3M | 24.6M | 38.5-39.1 |
| 65,536 | 1.47 ms | 44.5M | 19.8M | 41.2-47.8 |
| 262,144 | 5.9 ms | 44.8M | 25.3M | 44.1-45.7 |

"With host" goes from uint8 rows to scores and excludes feature quantization.
The last dispatch of each pass is padded. Same weights elsewhere on this machine
(`baseline.py`, best batch size): CPU INT8 3.0M, CPU float32 0.49M, GPU float16
2.3M events/s.

Training is sensitive to the learning rate of the hidden layers: 0.02 collapsed
to a constant output, and 0.004 without weight decay became unstable after a few
epochs. The defaults (0.002, decay 1) were stable.

    HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m benchmarks.pure.train \
        --out build/pure/trained --epochs 15
    bash benchmarks/pure/run.sh both higgs 4096
    HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m benchmarks.pure.baseline \
        build/pure/trained/weights.npz

## Synthetic benchmarks

    bash benchmarks/pure/run.sh both resident 16384
    bash benchmarks/pure/run.sh both pipe 4096
    CYCLES=1 bash benchmarks/pure/run.sh both resident 16384
