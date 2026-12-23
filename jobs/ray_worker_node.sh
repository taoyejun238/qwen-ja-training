#!/bin/bash
# Ray worker on the second node of a 2-node GRPO job (started by jobs/grpo7b_2node.sh through mpiexec): waits for
# the head's GCS port, joins with 8 GPUs, blocks until the head stops Ray or the time limit hits.
#   bash jobs/ray_worker_node.sh ROOT MASTER_IP OUT TLIMIT
ROOT=$1; MASTER=$2; OUT=$3; TL=$4
source /etc/profile.d/modules.sh 2>/dev/null; source ${ROOT}/jobs/modules.sh singularity/3.9.5 >/dev/null 2>&1
cd ${ROOT}
source jobs/env.sh
source jobs/rl_env.sh
ulimit -u $(ulimit -Hu)
IP=$(getent ahostsv4 $(hostname) | awk 'NR==1{print $1}')
echo "ray worker on $(hostname) ${IP}, head ${MASTER}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > ${OUT}/gpu_node1.csv &
SMI=$!
procs_logger ${OUT}/procs_node1.log &
PS=$!
for i in $(seq 120); do (exec 3<>/dev/tcp/${MASTER}/6379) 2>/dev/null && break; sleep 5; done
timeout ${TL} ${RUN} ${RAYBIN} start --address=${MASTER}:6379 --node-ip-address=${IP} --num-cpus=24 --num-gpus=8 \
  --disable-usage-stats --block
echo "ray worker exit $?"
kill ${SMI} ${PS}
mkdir -p ${OUT}/ray_logs_node1 && cp -r /tmp/ray/session_latest/logs/. ${OUT}/ray_logs_node1/ 2>/dev/null
