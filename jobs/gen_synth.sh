#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Synthetic Japanese data with Qwen2.5-32B-Instruct (scripts/gen_synth.py): 2 vLLM engines of TP4 on one node,
# each on its own half of every task. Output data/synth/shard{0,1}/, logs logs/gen_synth/.
#   full run:   pjsub -g $GROUP -o logs/gen_synth.out jobs/gen_synth.sh
#   smoke test: pjsub -g $GROUP -L rscgrp=share-short,gpu=4 -L elapse=0:30:00 -x LIMIT=16,NSH=1 -o logs/gen_synth_smoke.out jobs/gen_synth.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
SIF=${ROOT}/containers/nemo_rl_v0.6.0.sif
RUN="singularity exec --nv --cleanenv -B ${BIND} -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ ${SIF}"
PY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
export SINGULARITYENV_VLLM_CACHE_ROOT=${ROOT}/cache/vllm SINGULARITYENV_XDG_CACHE_HOME=${ROOT}/cache/xdg
LIMIT=${LIMIT:-0}; NSH=${NSH:-2}
OUT=${ROOT}/data/synth; [ ${LIMIT} -gt 0 ] && OUT=${ROOT}/data/synth_smoke
mkdir -p logs/gen_synth ${OUT}

[ -s data/raw/gsm8k/train.jsonl ] || ${RUN} /opt/nemo_rl_venv/bin/python -I scripts/parquet_to_jsonl.py
nvidia-smi -L
GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}; IFS=, read -ra G <<< "${GPUS}"
for s in $(seq 0 $((NSH - 1))); do
  export SINGULARITYENV_CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]:$((s * 4)):4}")
  timeout 115m ${RUN} ${PY} -I scripts/gen_synth.py --shard ${s} --nshards ${NSH} --tp 4 --limit ${LIMIT} --out ${OUT} \
    > logs/gen_synth/shard${s}$([ ${LIMIT} -gt 0 ] && echo _smoke).log 2>&1 &
done
wait
grep -h "requests," logs/gen_synth/shard*.log
cat ${OUT}/shard*/stats.json
