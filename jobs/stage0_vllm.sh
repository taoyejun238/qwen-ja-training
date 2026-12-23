#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=2
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# Stage 0: does vLLM (NeMo-RL v0.6.0 container, CUDA 12.9) run on this driver, and how fast does it generate with a
# Qwen2.5-7B-shaped model? Used to estimate the RL rollout cost. Random weights, fixed 400-token answers.
#   pjsub -o logs/stage0_vllm.out jobs/stage0_vllm.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
SIF=${ROOT}/containers/nemo_rl_v0.6.0.sif
RUN="singularity exec --nv --cleanenv -B ${BIND} -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ ${SIF}"  # image /root is mode 700: see jobs/extract_nemo_rl_root.sh, jobs/pack_nemo_rl_root.sh
OUT=${ROOT}/runs/stage0
# the container HOME on compute nodes is a tiny in-memory dir: vLLM / inductor compile caches must go to /work
export SINGULARITYENV_VLLM_CACHE_ROOT=${ROOT}/cache/vllm SINGULARITYENV_XDG_CACHE_HOME=${ROOT}/cache/xdg
mkdir -p ${OUT}
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# NeMo-RL keeps vLLM in its own virtual environment
PY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
echo "python with vllm: ${PY}"
${RUN} ${PY} -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
# share-short: use the GPUs the scheduler assigned (host CUDA_VISIBLE_DEVICES; --cleanenv drops it otherwise)
echo "host CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi -L
GPUS=${CUDA_VISIBLE_DEVICES:-0,1}
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=${GPUS%%,*}
timeout 12m ${RUN} ${PY} -I scripts/bench_vllm.py --tp 1 --seqs 32,128,512 --out ${OUT}/vllm_tp1.json > ${OUT}/vllm_tp1.log 2>&1; grep -E "tokens/s|Error|error" ${OUT}/vllm_tp1.log | grep -v Warning | tail -20
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=${GPUS}
timeout 12m ${RUN} ${PY} -I scripts/bench_vllm.py --tp 2 --seqs 64,256,1024 --out ${OUT}/vllm_tp2.json > ${OUT}/vllm_tp2.log 2>&1; grep -E "tokens/s|Error|error" ${OUT}/vllm_tp2.log | grep -v Warning | tail -20
