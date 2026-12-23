#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=2
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Stage 3: GRPO on Japanese math (configs/grpo_7b_ja.yaml) on 2 nodes, not colocated: node 0 trains (Megatron, TP4 x
# DP2), node 1 generates (8 vLLM TP1 engines); weights go node 0 -> node 1 over NCCL after every step.
# Why: colocated on one node, 8 vLLM + 8 Megatron workers + Ray exceed the 2,048 threads a user may have on a node
# (NCCL proxy: "pthread_create failed"; runs/G_smoke*). Split, each node carries about half.
#   NAME MODEL STEPS EXTRA TLIMIT as in jobs/grpo7b_run.sh
#   pjsub -g $GROUP -x NAME=G2_smoke,MODEL=exports/S2_synth_R3/final,STEPS=2 -L elapse=0:40:00 -o logs/G2_smoke.out jobs/grpo7b_2node.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh cuda/12.2 ompi-cuda/4.1.5-12.2 singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
source jobs/rl_env.sh
ulimit -u $(ulimit -Hu)
NODES=($(sort -u ${PJM_O_NODEINF}))
MASTER=$(getent ahostsv4 ${NODES[0]} | awk 'NR==1{print $1}')
OUT=${ROOT}/runs/${NAME}
mkdir -p ${OUT}
TL=${TLIMIT:-110m}
echo "nodes ${NODES[*]}, head ${MASTER}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > ${OUT}/gpu_node0.csv &
SMI=$!
procs_logger ${OUT}/procs_node0.log &
PS=$!
mpiexec -host ${NODES[1]} -n 1 --bind-to none -x PATH -x LD_LIBRARY_PATH \
  bash jobs/ray_worker_node.sh ${ROOT} ${MASTER} ${OUT} ${TL} > ${OUT}/worker.log 2>&1 &
MPI=$!
OVR=$(echo "${EXTRA}" | tr : ' ')
timeout ${TL} ${RUN} bash -c "cd ${ROOT} && \
  ${RAYBIN} start --head --port=6379 --node-ip-address=${MASTER} --num-cpus=24 --num-gpus=8 --include-dashboard=false \
    --temp-dir=/tmp/ray_${USER} --disable-usage-stats > ${OUT}/ray_start.log 2>&1 && \
  for i in \$(seq 60); do ${RAYBIN} status 2>/dev/null | grep -q '16.0 GPU' && break; sleep 5; done && \
  ${RAYBIN} status > ${OUT}/ray_status.log 2>&1; \
  RAY_ADDRESS=${MASTER}:6379 /opt/nemo_rl_venv/bin/python /opt/nemo-rl/examples/run_grpo.py --config configs/grpo_7b_ja.yaml \
  cluster.num_nodes=2 policy.generation.colocated.enabled=false \
  policy.generation.colocated.resources.num_nodes=1 policy.generation.colocated.resources.gpus_per_node=8 \
  policy.generation.vllm_cfg.gpu_memory_utilization=0.85 \
  policy.model_name=${ROOT}/${MODEL} ${STEPS:+grpo.max_num_steps=${STEPS} grpo.val_period=${STEPS} checkpointing.enabled=false} \
  logger.log_dir=${OUT}/logs logger.wandb.name=${NAME} checkpointing.checkpoint_dir=${OUT}/ckpt ${OVR}; \
  E=\$?; ${RAYBIN} stop --force > /dev/null 2>&1; exit \$E" > ${OUT}/train.log 2>&1
echo "exit $?"
sleep 20; kill ${MPI} 2>/dev/null
kill ${SMI} ${PS}
mkdir -p ${OUT}/ray_logs && cp -r /tmp/ray_${USER}/session_latest/logs/. ${OUT}/ray_logs/ 2>/dev/null
cat ${OUT}/ray_status.log 2>/dev/null | grep -E "GPU|node_"
for n in 0 1; do echo "max threads node${n}: $(grep -o 'threads [0-9]*' ${OUT}/procs_node${n}.log | sort -k2 -n | tail -1)"; done
tail -3 ${OUT}/worker.log
grep -E "Step [0-9]+/|val.*accuracy|Total step time|Timing|Error|Traceback" ${OUT}/train.log | tail -40
