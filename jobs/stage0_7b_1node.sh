#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:40:00
#PJM -j

# Stage 0, follow-up: the 2-node 7B runs reached only 29-38 TFLOP/s/GPU. Same layouts on ONE node with the same
# work per GPU (GBS halved, so each rank still does 16 micro-batches per step): fast here => the cross-node part
# is the problem; slow here too => the model / config is. Plus the data-parallel overlap switch.
#   pjsub -o logs/stage0_7b_1node.out jobs/stage0_7b_1node.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
OUT=${ROOT}/runs/stage0
mkdir -p ${OUT}
hostname
nvidia-smi --query-gpu=index,clocks.max.sm,clocks.sm,power.limit,temperature.gpu --format=csv

for cfg in "tp2 --tp 2 --sp --mbs 1" "tp4 --tp 4 --sp --mbs 2" "tp4_overlap --tp 4 --sp --mbs 2 --overlap" \
           "tp4_overlap_nonan --tp 4 --sp --mbs 2 --overlap --no-nan-check"; do
  set -- ${cfg}; NAME=7b_1n_$1; shift
  echo "===== ${NAME}: $* ====="
  ${RUN} torchrun --nproc-per-node 8 scripts/bench_qwen.py --size 7b --seq 2048 --gbs 64 --iters 15 "$@" \
    2>&1 | ${FILTER} > ${OUT}/${NAME}.log
  grep -E "iteration +(1|5|10|15)/" ${OUT}/${NAME}.log | cut -c1-200
  grep -m1 -E "memory \(MB\)" ${OUT}/${NAME}.log
  grep -m2 -E "OutOfMemory|out of memory|Error" ${OUT}/${NAME}.log
done
