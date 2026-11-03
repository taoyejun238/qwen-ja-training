#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# Phase 1: HF -> Megatron (AutoBridge.import_ckpt) -> HF (export_ckpt), then compare weights and logits.
# The imported checkpoint (checkpoints/qwen25_0.5b_base) is also the starting point for CPT.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
export SINGULARITYENV_HF_HOME=${ROOT}/hf_home SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
RUN="singularity exec --nv --cleanenv -B ${BIND:-/work} ${ROOT}/containers/nemo_25.09.02.sif"
CONV=/opt/Megatron-Bridge/examples/models/checkpoint_conversion.py
HF=${ROOT}/models/Qwen2.5-0.5B
MEG=${ROOT}/checkpoints/qwen25_0.5b_base
EXP=${ROOT}/exports/qwen25_0.5b_roundtrip

${RUN} python ${CONV} import --hf-model ${HF} --megatron-path ${MEG} --torch-dtype bfloat16 2>&1 | grep -v "not a valid test operator"
${RUN} python ${CONV} export --hf-model ${HF} --megatron-path ${MEG} --hf-path ${EXP} --no-progress 2>&1 | grep -v "not a valid test operator"
${RUN} torchrun --nproc-per-node 1 scripts/compare_roundtrip.py --hf ${HF} --megatron ${MEG} --hf-export ${EXP} 2>&1 | grep -v "not a valid test operator"
du -sh ${MEG} ${EXP}
