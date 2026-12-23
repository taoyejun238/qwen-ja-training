#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=2
#PJM -L jobenv=singularity
#PJM -L elapse=0:40:00
#PJM -j

# Stage 0: first multi-node Megatron run. Qwen2.5-7B shape on 2 nodes (16 A100), mock data, seq 2048, GBS 128,
# TP=2/4 with and without data-parallel overlap (TP=8 is impossible: 28 heads / 4 KV heads), 15 steps each: checks inter-node NCCL (InfiniBand) and measures the training speed used to
# estimate the cost of the 7B CPT / SFT / RL stages. mpiexec must not bind (--bind-to none): by default Open MPI
# pins the one launcher process per node to a single core, and all 8 ranks it starts inherit that core.
#   pjsub -o logs/stage0_7b_2node.out jobs/stage0_7b_2node.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh cuda/12.2 ompi-cuda/4.1.5-12.2 singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
NNODES=$(sort -u ${PJM_O_NODEINF} | wc -l)
MASTER=$(getent ahostsv4 $(head -1 ${PJM_O_NODEINF}) | awk 'NR==1{print $1}')
OUT=${ROOT}/runs/stage0
mkdir -p ${OUT}
echo "nodes: $(sort -u ${PJM_O_NODEINF} | tr '\n' ' ') master ${MASTER}"
FILTER="grep --line-buffered -vE not.a.valid.test.operator|torchao"
echo "CPU affinity of the per-node process, default binding vs --bind-to none:"
mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 bash -c 'echo "  default: $(hostname) $(grep Cpus_allowed_list /proc/self/status)"'
mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 --bind-to none bash -c 'echo "  none:    $(hostname) $(grep Cpus_allowed_list /proc/self/status)"'

PORT=29500
for cfg in "tp4 --tp 4 --sp --mbs 2" "tp4_overlap --tp 4 --sp --mbs 2 --overlap" "tp2_overlap --tp 2 --sp --mbs 1 --overlap"; do
  set -- ${cfg}; NAME=7b_2n_$1; shift
  echo "===== ${NAME}: $* ====="
  # NCCL transport report (first run only): NET/IB means InfiniBand is used between nodes
  export SINGULARITYENV_NCCL_DEBUG=$([ ${PORT} = 29500 ] && echo INFO || echo WARN) SINGULARITYENV_NCCL_DEBUG_SUBSYS=INIT,NET
  mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 --bind-to none -x PATH -x LD_LIBRARY_PATH -x SINGULARITYENV_NCCL_DEBUG -x SINGULARITYENV_NCCL_DEBUG_SUBSYS bash jobs/torchrun_node.sh ${ROOT} ${MASTER} ${PORT} \
    ${NNODES} scripts/bench_qwen.py --size 7b --seq 2048 --gbs 128 --iters 15 "$@" 2>&1 | ${FILTER} > ${OUT}/${NAME}.log
  grep -m3 -E "NET/IB|NET/Socket|Using network|Cpus_allowed_list" ${OUT}/${NAME}.log
  grep -E "iteration +(1|5|10|15)/" ${OUT}/${NAME}.log | cut -c1-200
  grep -m1 -E "memory \(MB\)" ${OUT}/${NAME}.log
  grep -m2 -E "OutOfMemory|out of memory|Traceback|Error" ${OUT}/${NAME}.log
  PORT=$((PORT + 1))
done
