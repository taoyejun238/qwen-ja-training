#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:30:00
#PJM -j

# Phase 5 for one run: export every saved checkpoint (iter 100..572) to HF with Megatron Bridge, held-out JA/EN PPL
# for each (forgetting curve), then HellaSwag + JCommonsenseQA for the final one.
#   pjsub -x NAME=R1 -o logs/export_eval_R1.out jobs/export_eval.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
export SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs  # upstream lm_eval (see jobs/eval.sh)
CONV=/opt/Megatron-Bridge/examples/models/checkpoint_conversion.py
HF=${ROOT}/models/Qwen2.5-0.5B
mkdir -p results/ppl results/lm_eval exports/${NAME}

for ITER in $(ls -d runs/${NAME}/ckpt/iter_* | sort); do
  STEP=$((10#${ITER##*iter_}))
  EXP=exports/${NAME}/step${STEP}
  # tokenizer files are not part of the Megatron checkpoint; the export writes config + weights
  [ -f ${EXP}/model.safetensors ] || ${RUN} python ${CONV} export --hf-model ${HF} --megatron-path ${ITER} \
    --hf-path ${EXP} --no-progress 2>&1 | ${FILTER} | grep -E "Successfully|Error|error" | grep -v Warning
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do [ -f ${EXP}/$f ] || cp ${HF}/$f ${EXP}/; done
  echo "== ${NAME} step ${STEP}"
  ${RUN} python scripts/eval_ppl.py --model ${EXP} --out results/ppl/${NAME}_step${STEP}.json 2>&1 | ${FILTER} | grep -E "^(ja|en):|Error"
done

FINAL=exports/${NAME}/step${STEP}
${RUN} lm_eval --model hf --model_args pretrained=${FINAL},dtype=bfloat16 \
  --tasks hellaswag,jcommonsenseqa_local --include_path ${ROOT}/lm_eval_tasks --batch_size 32 --seed 1234 \
  --output_path results/lm_eval/${NAME} 2>&1 | ${FILTER} | grep -E "^\||Error|error" | grep -v Warning
