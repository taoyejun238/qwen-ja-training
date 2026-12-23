#!/bin/bash
# Per-node launcher for multi-node jobs: started once per node by mpiexec (-npernode 1), runs torchrun for this
# node's 8 GPUs inside the container. The node rank comes from Open MPI.
#   mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 bash jobs/torchrun_node.sh ROOT MASTER_IP PORT NNODES script.py args...
ROOT=$1; MASTER=$2; PORT=$3; NNODES=$4; shift 4
source /etc/profile.d/modules.sh 2>/dev/null; source ${ROOT}/jobs/modules.sh singularity/3.9.5 >/dev/null 2>&1
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
echo "node rank ${OMPI_COMM_WORLD_RANK} on $(hostname): $(grep Cpus_allowed_list /proc/self/status)"
${RUN} torchrun --nnodes ${NNODES} --node-rank ${OMPI_COMM_WORLD_RANK} --nproc-per-node 8 \
  --master-addr ${MASTER} --master-port ${PORT} "$@"
