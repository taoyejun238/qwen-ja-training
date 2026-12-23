# Container environment for NeMo-RL jobs (source after jobs/env.sh, with ROOT set and cwd = ROOT); used by both the
# head node (jobs/grpo7b_2node.sh) and the Ray worker node (jobs/ray_worker_node.sh), so both get the thread limits.
SIF=${ROOT}/containers/nemo_rl_v0.6.0.sif
# NeMo-RL patches three vLLM source files in place when a vLLM worker starts; they live in /root/.cache/uv (our
# read-only squashfs), so writable copies from cache/vllm_patch are bound over them (copied once from the image).
UVA=/root/.cache/uv/archive-v0/Y2k9whBYO0YxRD4E8GCRI/vllm
P=${ROOT}/cache/vllm_patch
PATCHES="-B ${P}/ray_executor.py:${UVA}/v1/executor/ray_executor.py -B ${P}/llama_eagle3.py:${UVA}/model_executor/models/llama_eagle3.py -B ${P}/hermes_tool_parser.py:${UVA}/tool_parsers/hermes_tool_parser.py"
# HOME on /work: NeMo-RL points each vLLM worker's compile cache at $HOME/.cache/vllm_<rank>
mkdir -p ${ROOT}/cache/rlhome ${ROOT}/cache/nrl_megatron
# Megatron compiles its C++ dataset helper into the (read-only) source tree at startup: writable copy, helper prebuilt
# with the Megatron worker venv (cache/mcore_datasets/helpers_cpp.cpython-313-*.so)
MCDS=/opt/nemo-rl/3rdparty/Megatron-LM-workspace/Megatron-LM/megatron/core/datasets
PATCHES="${PATCHES} -B ${ROOT}/cache/mcore_datasets:${MCDS}"
RUN="singularity exec --nv --cleanenv --home ${ROOT}/cache/rlhome -B ${BIND} -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ -B ${ROOT}/containers/nemo_rl_src.sqfs:/opt/nemo-rl:image-src=/ ${PATCHES} ${SIF}"
RAYBIN=/opt/nemo_rl_venv/bin/ray
export SINGULARITYENV_VLLM_CACHE_ROOT=${ROOT}/cache/vllm SINGULARITYENV_XDG_CACHE_HOME=${ROOT}/cache/xdg
export SINGULARITYENV_NRL_MEGATRON_CHECKPOINT_DIR=${ROOT}/cache/nrl_megatron
export SINGULARITYENV_WANDB_MODE=offline
export SINGULARITYENV_NEMO_RL_VENV_DIR=/opt/ray_venvs SINGULARITYENV_RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export SINGULARITYENV_PYTHONPATH=/opt/nemo-rl SINGULARITYENV_PYTHONUNBUFFERED=1
# thread budget: 2,048 per user per node (ulimit -u, hard); see jobs/grpo7b_run.sh for how each item was found
export SINGULARITYENV_OMP_NUM_THREADS=1 SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=1
export SINGULARITYENV_NUMEXPR_MAX_THREADS=1 SINGULARITYENV_RAY_prestart_worker_first_driver=0
export SINGULARITYENV_VLLM_ENABLE_V1_MULTIPROCESSING=0 SINGULARITYENV_NCCL_DEBUG=WARN
for v in num_server_call_thread core_worker_num_server_call_thread worker_num_grpc_internal_threads \
         gcs_server_rpc_server_thread_num gcs_server_rpc_client_thread_num object_manager_rpc_threads_num; do
  export SINGULARITYENV_RAY_${v}=1
done
# per-command thread totals of this user on this node every 20 s -> $1
procs_logger() {
  while true; do echo "== $(date +%T) $(hostname) threads $(ps -L -u ${USER} --no-headers | wc -l)"
    ps -u ${USER} -o nlwp=,comm= | awk '{s[$2]+=$1; c[$2]++} END {for (k in s) print s[k], c[k], k}' | sort -rn | head -20
    sleep 20; done > $1
}
