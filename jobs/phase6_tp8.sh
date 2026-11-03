#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:00:00
#PJM -j

# Phase 6: GPT-3 6.7B shape, TP=8 on one node, SP off vs on at B = 8 / 12 / 16 sequences of 1024 tokens per step
# (the llm.c-parallel sequence-parallelism benchmark). 30 steps each; scripts/phase6_summary.py averages steps 11-30.
#   pjsub -o logs/phase6_tp8.out jobs/phase6_tp8.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
OUT=${ROOT}/runs/phase6
mkdir -p ${OUT}
hostname
nvidia-smi --query-gpu=index,clocks.max.sm,clocks.sm,power.limit,temperature.gpu --format=csv

for cfg in "8 off" "8 on" "12 off" "12 on" "16 off" "16 on"; do
  set -- ${cfg}
  NAME=b$1_sp$2
  echo "===== ${NAME} ====="
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > ${OUT}/${NAME}.mem.csv &
  SMI=$!
  ${RUN} torchrun --nproc-per-node 8 scripts/bench_gpt3_6p7b.py --batch $1 $([ $2 = on ] && echo --sp) \
    2>&1 | ${FILTER} > ${OUT}/${NAME}.log
  kill ${SMI}
  grep -E "iteration +(1|10|30)/|padded vocab|number of parameters" ${OUT}/${NAME}.log | cut -c1-230
  grep -m1 -E "memory \(MB\)" ${OUT}/${NAME}.log
  grep -m2 -E "OutOfMemory|out of memory|Traceback" ${OUT}/${NAME}.log
  echo "peak nvidia-smi MiB: $(sort -t, -k2 -n ${OUT}/${NAME}.mem.csv | tail -1)"
done
