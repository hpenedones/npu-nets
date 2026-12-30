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

| 500,000-event test set, scored on the NPU | |
|---|---:|
| Accuracy | 78.17% |
| ROC AUC | 0.8673 |
| TOPS, three runs | 44.0-46.1 |
| Events/s during dispatch, three runs | 44.3-46.4M |

Every NPU output equals the integer reference. One seed, 15 epochs, about 20
minutes on a Radeon 890M; the weights were chosen on 100k validation events.
Speed is the median dispatch time for 262,144 events. It excludes feature
quantization and host copies, and the second of the two dispatches is partly
padding. Dispatch times vary with the clock from run to run.

Training is sensitive to the learning rate of the hidden layers: 0.02 collapsed
to a constant output, and 0.004 without weight decay became unstable after a few
epochs. The defaults (0.002, decay 1) were stable.

    HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m benchmarks.pure.train \
        --out build/pure/trained --epochs 15
    bash benchmarks/pure/run.sh both higgs 4096

## Synthetic benchmarks

    bash benchmarks/pure/run.sh both resident 16384
    bash benchmarks/pure/run.sh both pipe 4096
    CYCLES=1 bash benchmarks/pure/run.sh both resident 16384
