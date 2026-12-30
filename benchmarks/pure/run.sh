#!/usr/bin/env bash
# run.sh build|run|both resident|pipe|higgs N     (N = repetitions or batches)
# higgs uses $WEIGHTS (default build/pure/trained/weights.npz) and $HIGGS.
# CYCLES=1 run.sh both resident N: also read each core's cycle counter.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd)
action=$1; mode=$2; n=$3
[[ $action =~ ^(build|run|both)$ && $mode =~ ^(resident|pipe|higgs)$ && $n =~ ^[1-9][0-9]*$ ]] || exit 2
dir="$root/build/pure/${mode}_$n${CYCLES:+_cycles}"; mkdir -p "$dir"
export WEIGHTS=$(realpath -m "${WEIGHTS:-$root/build/pure/trained/weights.npz}")
export HIGGS=${HIGGS:-$root/data/higgs_full/HIGGS.pt}
cd "$dir"
source /opt/xilinx/xrt/setup.sh >/dev/null
export PATH="${AIE_VENV:-$HOME/source/npu-nets/.venv}/bin:$PATH" TMPDIR="$PWD"
export PYTHONPATH="$root:/opt/xilinx/xrt/python" PYTHONDONTWRITEBYTECODE=1
site=$(python -c 'import site; print(site.getsitepackages()[0])'); bin="$site/llvm-aie/bin"
if [[ $action != run ]]; then
    python "$here/schedule.py" 7 > layer.s
    "$bin/clang" --target=aie2p-none-unknown-elf -c layer.s -o layer.o
    [[ $mode == resident ]] && reps=-DREPS=$n || reps=
    [[ -z $CYCLES ]] || reps+=" -DCYCLES"
    "$bin/clang++" --target=aie2p-none-unknown-elf -std=c++20 -O2 -Wno-everything -DHEAD_SHIFT=6 $reps \
        -I"$site/mlir_aie/include" -c "$here/kernel.cc" -o kernel.o
    rm -f net.a; "$bin/llvm-ar" rcs net.a layer.o kernel.o
    python -m benchmarks.pure.array design "$mode" "$n"
    timeout -k 5s 300s python "$site/mlir_aie/bin/aiecc.py" --no-compile-host --no-xchesscc \
        --no-xbridge --peano "$site/llvm-aie" --dynamic-objFifos --aie-generate-xclbin \
        --xclbin-name=tile.xclbin --xclbin-kernel-name=MLIR_AIE --aie-generate-npu \
        --npu-insts-name=tile.bin tile.mlir >build.log 2>&1 || { tail -20 build.log; exit 1; }
fi
[[ $action == build ]] || timeout -k 5s 180s python -m benchmarks.pure.array run "$mode" "$n" | tee results.json
