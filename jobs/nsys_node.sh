#!/bin/bash
# Like jobs/torchrun_node.sh, but node rank 0 runs torchrun under nsys (all 8 local ranks in one report; recording
# only between cudaProfilerStart/Stop, i.e. the steps given to scripts/bench_qwen.py --nsys).
#   mpiexec ... bash jobs/nsys_node.sh ROOT MASTER_IP PORT NNODES REPORT script.py args...
ROOT=$1; MASTER=$2; PORT=$3; NNODES=$4; REPORT=$5; shift 5
source /etc/profile.d/modules.sh 2>/dev/null; source ${ROOT}/jobs/modules.sh singularity/3.9.5 >/dev/null 2>&1
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
R=${OMPI_COMM_WORLD_RANK}
NSYS=""
[ "${R}" = 0 ] && NSYS="nsys profile -t cuda,nvtx -s none --cpuctxsw=none --capture-range=cudaProfilerApi \
  --capture-range-end=stop --force-overwrite true -o ${REPORT}"
echo "node rank ${R} on $(hostname)${NSYS:+ (nsys -> ${REPORT}.nsys-rep)}"
${RUN} ${NSYS} torchrun --nnodes ${NNODES} --node-rank ${R} --nproc-per-node 8 \
  --master-addr ${MASTER} --master-port ${PORT} "$@"
