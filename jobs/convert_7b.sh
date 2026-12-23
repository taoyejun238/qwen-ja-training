#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:00:00
#PJM -j

# Qwen2.5-7B: HF -> Megatron distributed checkpoint (AutoBridge.import_ckpt), the starting point of the 7B CPT.
# Megatron dist checkpoints reshard on load, so one import serves any TP/PP. ~15 GB weights only (no optimizer).
#   pjsub -o logs/convert_7b.out jobs/convert_7b.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
CONV=/opt/Megatron-Bridge/examples/models/checkpoint_conversion.py
HF=${ROOT}/models/Qwen2.5-7B
MEG=${ROOT}/checkpoints/qwen25_7b_base
(cd ${HF} && sha256sum -c SHA256SUMS)
${RUN} python ${CONV} import --hf-model ${HF} --megatron-path ${MEG} --torch-dtype bfloat16 2>&1 | ${FILTER}
du -sh ${MEG}; find ${MEG} | wc -l
