# A network that is only matrix multiplies

`28 features + 4 constants -> 128 -> 30 distinct 128x128 layers -> score`, one
layer per tile. Each layer is `y = clip(round(x W / 128), 0, 255)` with uint8
activations and int8 weights. The clip at 0 is the ReLU, a 127 on the diagonal
of `W` is the skip connection, and a constant channel can supply the bias.

`schedule.py` generates the inner loop: one `vmac` and one weight load per cycle.

| Test (synthetic weights, every output checked) | TOPS |
|---|---:|
| `resident 16384`: each tile repeats its own layer | 55.6-57.1 |
| `pipe 4096`: distinct layers, 262,144 events per dispatch | 46.4 |
| `pipe 64`: distinct layers, 4,096 events per dispatch | 20.7 |

TOPS = 2 x executed MACs / launch-to-completion time, medians of 15 dispatches
in the Default power mode.

**These figures move with the NPU clock.** The core counter (`CYCLES=1`) always
reads 2,089 cycles per resident layer against an ideal 2,048 (98.0% MAC
utilization), but the clock implied by dispatch time was about 1.75 GHz here and
1.33-1.40 GHz in earlier runs, which gave 42.9-47.4 TOPS resident. The driver
lists up to 1.8 GHz; the advertised 50 TOPS needs about 1.53 GHz.

## Trained on HIGGS

Accuracy on the 500,000-event test set, scored on the NPU, is 78.17% with ROC
AUC 0.8673. Every NPU output equals the integer reference. One seed, 15 epochs,
about 20 minutes on a Radeon 890M; weights chosen on 100k validation events.

| Events per dispatch | One dispatch | Streaming, floats to scores | Streaming TOPS |
|---:|---:|---:|---:|
| 4,096 | 0.19 ms | 31.1M events/s | 30.9 |
| 16,384 | 0.43 ms | 45.0M events/s | 44.7 |
| 65,536 | 1.40 ms | 50.4M events/s | 50.1 |
| 262,144 | 5.5 ms | 51.4M events/s | 51.0 |

Medians of five runs, host work included. Three things keep the host out of the
way (`stream.py`): the first tile's DMA reorders plain rows into blocks, the last
tile returns only scores, and the host fills the next buffer while the NPU works.
Up to three dispatches are in flight, so latency is higher than one dispatch.

Same weights elsewhere on this machine, from uint8 rows (`baseline.py`, best
batch size): CPU INT8 2.9M, CPU float32 0.49M, GPU float16 2.3M events/s. The
NPU reaches 52.0M from uint8 rows.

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
