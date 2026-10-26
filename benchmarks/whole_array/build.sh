#!/bin/bash
# usage: build.sh dtin dtout M K N m k n cols [emul]
. $(dirname $0)/env.sh
S=${MLIR_AIE_121:-/tmp/wa/m121}; D=$S/programming_examples/basic/matrix_multiplication/whole_array
in=$1 out=$2 M=$3 K=$4 N=$5 m=$6 k=$7 n=$8 c=$9 emul=${10:-0}
T=${in}_${out}_${M}x${K}x${N}_${m}x${k}x${n}_${c}c_e${emul}
B=${OUT:-/tmp/wa/out}/$T; mkdir -p $B; cd $B
EX=""; DEFE=""
[ "$emul" = 1 ] && EX="--emulate-bf16-mmul-with-bfp16 true" && DEFE="-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"
python $D/whole_array.py --dev npu2 -M $M -K $K -N $N -m $m -k $k -n $n --n-aie-cols $c --b-col-maj 0 --dtype_in $in --dtype_out $out $EX --trace_size 0 > aie.mlir || exit 1
$PEANO_INSTALL_DIR/bin/clang++ -O2 -std=c++20 --target=aie2p-none-unknown-elf -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body -Wno-missing-template-arg-list-after-template-kw -DNDEBUG -I $V/lib/python3.12/site-packages/mlir_aie/include -D${in}_${out}_ONLY -DDIM_M=$m -DDIM_K=$k -DDIM_N=$n -DVECTORIZED_ONLY -DOPT_PERF_ENABLED $DEFE -c $S/aie_kernels/aie2p/mm.cc -o mm_${m}x${k}x${n}.o || exit 2
aiecc.py --alloc-scheme=basic-sequential --aie-generate-xclbin --no-compile-host --xclbin-name=final.xclbin --no-xchesscc --no-xbridge --peano $PEANO_INSTALL_DIR --aie-generate-npu-insts --npu-insts-name=insts.txt aie.mlir || exit 3
echo BUILT $B
