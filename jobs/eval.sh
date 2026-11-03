#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:00:00
#PJM -j

# Evaluate one HF model: JA / EN held-out PPL, HellaSwag (0-shot, acc_norm), JCommonsenseQA (3-shot, acc).
#   pjsub -x NAME=R0,MODEL=models/Qwen2.5-0.5B -o logs/eval_R0.out jobs/eval.sh
# Set TASKS=none to compute only the PPL. SETS selects the PPL sets (":"-separated, default all; new sets are added
# to an existing result file).

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
# upstream lm_eval 0.4.8 + sqlitedict in pylibs/ (pip --target): the container ships nvidia_lm_eval, which has no "hf" backend
export SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs
TASKS=${TASKS:-hellaswag,jcommonsenseqa_local}
SETS=${SETS:-ja:en:en_wiki}
mkdir -p results/ppl results/lm_eval

${RUN} python scripts/eval_ppl.py --model ${MODEL} --sets $(echo ${SETS} | tr : ,) --out results/ppl/${NAME}.json 2>&1 | ${FILTER} | grep -vE "Warning|warn"

if [ "${TASKS}" != none ]; then
  ${RUN} lm_eval --model hf --model_args pretrained=${MODEL},dtype=bfloat16 \
    --tasks ${TASKS} --include_path ${ROOT}/lm_eval_tasks --batch_size 32 --seed 1234 --log_samples \
    --output_path results/lm_eval/${NAME} 2>&1 | ${FILTER} | grep -E "^\||Error|error" | grep -v Warning
fi
