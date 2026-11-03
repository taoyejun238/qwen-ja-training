#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:15:00
#PJM -j

# Re-run the HF vs Megatron logit comparison in fp32 to separate conversion errors from bf16 kernel noise.
module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
${RUN} torchrun --nproc-per-node 1 scripts/compare_roundtrip.py --dtype float32 --hf models/Qwen2.5-0.5B \
  --megatron checkpoints/qwen25_0.5b_base --hf-export exports/qwen25_0.5b_roundtrip 2>&1 | ${FILTER} | grep -E "weights|HF orig|Error|error"
