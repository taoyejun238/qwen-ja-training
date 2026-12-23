#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=2
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# nsys profile of one parallel configuration (mock data, same settings as the stage 1 throughput runs): 10 steps,
# steps 6-7 recorded on the 8 GPUs of node 0, then a per-GPU breakdown (compute / exposed vs hidden communication /
# idle) with scripts/nsys_breakdown.py -> runs/profile/NAME.{nsys-rep,sqlite,txt,json}
#   SIZE 7b|32b   GBS   NAME   ARGS (bench_qwen.py options, ":"-separated, since pjsub -x splits on commas)
#   pjsub -g $GROUP -x NAME=7b_2n_best,SIZE=7b,GBS=128,ARGS=--tp:4:--sp:--mbs:4:--overlap -o logs/prof_7b_2n.out jobs/profile_nsys.sh
#   pjsub -g $GROUP -L rscgrp=regular-a,node=4 -x NAME=32b_4n,SIZE=32b,GBS=256,ARGS=--tp:4:--pp:4:--sp:--mbs:1:--overlap ...
module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh cuda/12.2 ompi-cuda/4.1.5-12.2 singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
NNODES=$(sort -u ${PJM_O_NODEINF} | wc -l)
MASTER=$(getent ahostsv4 $(head -1 ${PJM_O_NODEINF}) | awk 'NR==1{print $1}')
OUT=${ROOT}/runs/profile
mkdir -p ${OUT}
REP=${OUT}/${NAME}
echo "nodes: $(sort -u ${PJM_O_NODEINF} | tr '\n' ' ') master ${MASTER}; ${SIZE} GBS ${GBS} ${ARGS}"
export SINGULARITYENV_NCCL_DEBUG=WARN
timeout 20m mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 --bind-to none \
  -x PATH -x LD_LIBRARY_PATH -x SINGULARITYENV_NCCL_DEBUG bash jobs/nsys_node.sh ${ROOT} ${MASTER} 29700 ${NNODES} ${REP} \
  scripts/bench_qwen.py --size ${SIZE} --seq 2048 --gbs ${GBS} --iters 10 --nsys 6:8:8 $(echo ${ARGS} | tr : ' ') \
  2>&1 | ${FILTER} > ${REP}.log
echo "exit ${PIPESTATUS[0]}"
grep -E "iteration +(5|6|7|8|10)/" ${REP}.log | cut -c1-200
grep -m3 -E "Traceback|Error|nsys|Generated|\.nsys-rep" ${REP}.log | cut -c1-200
ls -la ${REP}.nsys-rep || exit 1
${RUN} nsys export --type sqlite --force-overwrite true -o ${REP}.sqlite ${REP}.nsys-rep > /dev/null 2>&1
${RUN} python scripts/nsys_breakdown.py ${REP}.sqlite --steps 2 --json ${REP}.json | tee ${REP}.txt
