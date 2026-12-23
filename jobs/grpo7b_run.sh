#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Stage 3: GRPO on Japanese math (configs/grpo_7b_ja.yaml) for one SFT model, one node, NeMo-RL v0.6.0 container.
#   NAME   run name (runs/NAME)
#   MODEL  HF model dir (exports/<SFT run>/final)
#   STEPS  optional: fewer steps (smoke test)
#   EXTRA  optional: more Hydra overrides, ":"-separated (pjsub -x splits on commas)
#   TLIMIT optional: time limit of the training command (default 115m), so a hung run cannot hold the node
#   pjsub -g $GROUP -x NAME=G_smoke,MODEL=exports/S2_synth_R3/final,STEPS=3 -L elapse=0:40:00 -o logs/G_smoke.out jobs/grpo7b_run.sh
# Both container directories that are mode 700 in the image are replaced by our extracted copies:
#   /root (uv-managed pythons of every venv) and /opt/nemo-rl (NeMo-RL source): jobs/extract_nemo_rl_*.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
SIF=${ROOT}/containers/nemo_rl_v0.6.0.sif
# NeMo-RL patches three vLLM source files in place when a vLLM worker starts; they live in /root/.cache/uv (our
# read-only squashfs), so writable copies from cache/vllm_patch are bound over them (copied once from the image).
UVA=/root/.cache/uv/archive-v0/Y2k9whBYO0YxRD4E8GCRI/vllm
P=${ROOT}/cache/vllm_patch
PATCHES="-B ${P}/ray_executor.py:${UVA}/v1/executor/ray_executor.py -B ${P}/llama_eagle3.py:${UVA}/model_executor/models/llama_eagle3.py -B ${P}/hermes_tool_parser.py:${UVA}/tool_parsers/hermes_tool_parser.py"
# HOME on /work too: NeMo-RL points each vLLM worker's compile cache at $HOME/.cache/vllm_<rank> (overriding
# VLLM_CACHE_ROOT), and the default container HOME on a compute node is a tiny in-memory dir ("No space left").
mkdir -p ${ROOT}/cache/rlhome
RUN="singularity exec --nv --cleanenv --home ${ROOT}/cache/rlhome -B ${BIND} -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ -B ${ROOT}/containers/nemo_rl_src.sqfs:/opt/nemo-rl:image-src=/ ${PATCHES} ${SIF}"
OUT=${ROOT}/runs/${NAME}
mkdir -p ${OUT} ${ROOT}/cache/nrl_megatron
# caches and Ray's session dir off the tiny in-memory container HOME
export SINGULARITYENV_VLLM_CACHE_ROOT=${ROOT}/cache/vllm SINGULARITYENV_XDG_CACHE_HOME=${ROOT}/cache/xdg
export SINGULARITYENV_NRL_MEGATRON_CHECKPOINT_DIR=${ROOT}/cache/nrl_megatron
export SINGULARITYENV_WANDB_MODE=offline
export SINGULARITYENV_NEMO_RL_VENV_DIR=/opt/ray_venvs SINGULARITYENV_RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export SINGULARITYENV_PYTHONPATH=/opt/nemo-rl SINGULARITYENV_PYTHONUNBUFFERED=1
# Each Ray process held ~55 threads before doing anything (BLAS / OpenMP pools sized to the 72 cores): with ~40
# processes that alone approaches the 2,048-thread limit. One thread per pool, and no pre-started idle workers.
export SINGULARITYENV_OMP_NUM_THREADS=1 SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=1
export SINGULARITYENV_NUMEXPR_MAX_THREADS=1 SINGULARITYENV_RAY_prestart_worker_first_driver=0
# vLLM V1 runs its engine core in a child process of every worker by default: keep it in-process (8 fewer processes)
export SINGULARITYENV_VLLM_ENABLE_V1_MULTIPROCESSING=0 SINGULARITYENV_NCCL_DEBUG=WARN
# That was not it: the ~51 threads per Ray process are Ray's own RPC pools, sized to the core count. One each.
for v in num_server_call_thread core_worker_num_server_call_thread worker_num_grpc_internal_threads \
         gcs_server_rpc_server_thread_num gcs_server_rpc_client_thread_num object_manager_rpc_threads_num; do
  export SINGULARITYENV_RAY_${v}=1
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > ${OUT}/gpu_node0.csv &
SMI=$!
# The first smoke test sat for 25 min after "Started a local Ray instance" with idle GPUs and no output: snapshot the
# processes and thread count every 30 s, and keep Ray's own logs (in node-local /tmp, lost with the job) at the end.
( while true; do echo "== $(date +%T) threads $(ps -L -u ${USER} --no-headers | wc -l)"; \
    ps -u ${USER} -o nlwp=,comm= | awk '{s[$2]+=$1; c[$2]++} END {for (k in s) print s[k], c[k], k}' | sort -rn | head -30; \
    sleep 20; done ) > ${OUT}/procs.log &
PS=$!
OVR=$(echo "${EXTRA}" | tr : ' ')
# Ray is started here, not by run_grpo.py: left alone it sizes itself to the node's 72 cores, pre-starts ~64 idle
# workers plus a dashboard, and that alone took 1,380 of the 2,048 threads a user may have on a node (ulimit -u, hard);
# the vLLM / Megatron actors then could not start and the run hung silently. 24 CPUs, no dashboard.
RAYBIN=/opt/nemo_rl_venv/bin/ray
timeout ${TLIMIT:-115m} ${RUN} bash -c "cd ${ROOT} && \
  ${RAYBIN} start --head --port=6379 --num-cpus=${RAY_CPUS:-24} --num-gpus=8 --include-dashboard=false \
    --temp-dir=/tmp/ray_${USER} --disable-usage-stats > ${OUT}/ray_start.log 2>&1 && \
  RAY_ADDRESS=127.0.0.1:6379 /opt/nemo_rl_venv/bin/python /opt/nemo-rl/examples/run_grpo.py --config configs/grpo_7b_ja.yaml \
  policy.model_name=${ROOT}/${MODEL} ${STEPS:+grpo.max_num_steps=${STEPS} grpo.val_period=${STEPS} checkpointing.enabled=false} \
  logger.log_dir=${OUT}/logs logger.wandb.name=${NAME} checkpointing.checkpoint_dir=${OUT}/ckpt ${OVR}; \
  E=\$?; ${RAYBIN} stop --force > /dev/null 2>&1; exit \$E" > ${OUT}/train.log 2>&1
echo "exit $?"
kill ${SMI} ${PS}
mkdir -p ${OUT}/ray_logs && cp -r /tmp/ray_${USER}/session_latest/logs/. ${OUT}/ray_logs/ 2>/dev/null
echo "max threads: $(grep -o 'threads [0-9]*' ${OUT}/procs.log | sort -k2 -n | tail -1)"
grep -E "Step [0-9]+/|val.*accuracy|Total step time|Timing|Error|Traceback" ${OUT}/train.log | tail -40
