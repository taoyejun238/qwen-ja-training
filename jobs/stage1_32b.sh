#!/bin/bash
#PJM -L rscgrp=regular-a
#PJM -L node=4
#PJM -L jobenv=singularity
#PJM -L elapse=0:50:00
#PJM -j

# Stage 1: Qwen2.5-32B throughput on 4 or 8 nodes (A100 40GB), mock data, seq 2048, GBS 256, 10 steps each.
# Same configs at both sizes -> scaling efficiency 4 -> 8 nodes at fixed GBS (strong scaling) and whether the best
# split changes. TP in {4,8} (40 heads / 8 KV heads); 32B training state (~18 B/param) needs PP >= 2 on 40GB GPUs.
#   pjsub -o logs/stage1_32b_4n.out jobs/stage1_32b.sh          (4 nodes, regular-a -> medium-a)
#   pjsub -L node=8 -o logs/stage1_32b_8n.out jobs/stage1_32b.sh   (8 nodes -> large-a)

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh cuda/12.2 ompi-cuda/4.1.5-12.2 singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
NNODES=$(sort -u ${PJM_O_NODEINF} | wc -l)
MASTER=$(getent ahostsv4 $(head -1 ${PJM_O_NODEINF}) | awk 'NR==1{print $1}')
OUT=${ROOT}/runs/stage1_32b_${NNODES}n
mkdir -p ${OUT}
echo "nodes: $(sort -u ${PJM_O_NODEINF} | tr '\n' ' ') master ${MASTER}"
FILTER="grep --line-buffered -vE not.a.valid.test.operator|torchao"
export SINGULARITYENV_NCCL_DEBUG=WARN

CONFIGS=(
  "tp8_pp2_mbs1    --tp 8 --pp 2 --sp --mbs 1 --overlap"
  "tp4_pp4_mbs1    --tp 4 --pp 4 --sp --mbs 1 --overlap"
  "tp8_pp2_mbs2    --tp 8 --pp 2 --sp --mbs 2 --overlap"
  "tp4_pp4_mbs2    --tp 4 --pp 4 --sp --mbs 2 --overlap"
)
PORT=29600
for cfg in "${CONFIGS[@]}"; do
  set -- ${cfg}; NAME=32b_${NNODES}n_$1; shift
  echo "===== ${NAME}: $* ====="
  timeout 10m mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 --bind-to none \
    -x PATH -x LD_LIBRARY_PATH -x SINGULARITYENV_NCCL_DEBUG bash jobs/torchrun_node.sh ${ROOT} ${MASTER} ${PORT} \
    ${NNODES} scripts/bench_qwen.py --size 32b --seq 2048 --gbs 256 --iters 10 "$@" 2>&1 | ${FILTER} > ${OUT}/${NAME}.log
  echo "exit ${PIPESTATUS[0]}"
  grep -E "iteration +(5|10|15)/" ${OUT}/${NAME}.log | cut -c1-200
  grep -m1 -E "memory \(MB\)" ${OUT}/${NAME}.log | cut -c1-200
  grep -m2 -E "OutOfMemory|out of memory|Traceback|Error" ${OUT}/${NAME}.log | cut -c1-200
  PORT=$((PORT + 1))
  sleep 5
done
