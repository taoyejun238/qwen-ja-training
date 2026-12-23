#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=2
#PJM -L jobenv=singularity
#PJM -L elapse=1:00:00
#PJM -j

# Stage 1: parallel-topology sweep for Qwen2.5-7B on 2 nodes (16 A100), mock data, seq 2048, GBS 128, 15 steps each.
# TP in {1,2,4} (28 heads / 4 KV heads rule out TP=8), PP in {1,2,4}, SP, recompute, micro batch size. A100 40GB:
# TP=1 without PP cannot fit (bf16 weights + fp32 grads alone ~45 GB), so TP=1 only appears with PP=4.
# Every config gets a hard time limit so one hang cannot eat the job. Already measured in stage 0 (not repeated):
# tp4 sp mbs2 149 TFLOP/s, + overlap 157, tp2 sp mbs1 overlap 128.
#   pjsub -o logs/stage1_7b_topo.out jobs/stage1_7b_topo.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh cuda/12.2 ompi-cuda/4.1.5-12.2 singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
NNODES=$(sort -u ${PJM_O_NODEINF} | wc -l)
MASTER=$(getent ahostsv4 $(head -1 ${PJM_O_NODEINF}) | awk 'NR==1{print $1}')
OUT=${ROOT}/runs/stage1
mkdir -p ${OUT}
echo "nodes: $(sort -u ${PJM_O_NODEINF} | tr '\n' ' ') master ${MASTER}"
FILTER="grep --line-buffered -vE not.a.valid.test.operator|torchao"
export SINGULARITYENV_NCCL_DEBUG=WARN

CONFIGS=(
  "tp1_pp4_mbs1    --tp 1 --pp 4 --mbs 1 --overlap"
  "tp2_pp2_mbs1    --tp 2 --pp 2 --sp --mbs 1 --overlap"
  "tp2_pp2_mbs2    --tp 2 --pp 2 --sp --mbs 2 --overlap"
  "tp4_nosp_mbs2   --tp 4 --mbs 2 --overlap"
  "tp4_mbs1        --tp 4 --sp --mbs 1 --overlap"
  "tp4_mbs4        --tp 4 --sp --mbs 4 --overlap"
  "tp4_mbs4_sel    --tp 4 --sp --mbs 4 --overlap --recompute selective"
  "tp4_mbs2_full   --tp 4 --sp --mbs 2 --overlap --recompute full"
  "tp4_pp2_mbs2    --tp 4 --pp 2 --sp --mbs 2 --overlap"
)
PORT=29600
for cfg in "${CONFIGS[@]}"; do
  set -- ${cfg}; NAME=7b_2n_$1; shift
  echo "===== ${NAME}: $* ====="
  timeout 6m mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 --bind-to none \
    -x PATH -x LD_LIBRARY_PATH -x SINGULARITYENV_NCCL_DEBUG bash jobs/torchrun_node.sh ${ROOT} ${MASTER} ${PORT} \
    ${NNODES} scripts/bench_qwen.py --size 7b --seq 2048 --gbs 128 --iters 15 "$@" 2>&1 | ${FILTER} > ${OUT}/${NAME}.log
  echo "exit ${PIPESTATUS[0]}"
  grep -E "iteration +(5|10|15)/" ${OUT}/${NAME}.log | cut -c1-200
  grep -m1 -E "memory \(MB\)" ${OUT}/${NAME}.log | cut -c1-200
  grep -m2 -E "OutOfMemory|out of memory|Traceback|Error" ${OUT}/${NAME}.log | cut -c1-200
  PORT=$((PORT + 1))
  sleep 5
done
