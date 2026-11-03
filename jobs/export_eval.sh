#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Phase 5 for one run: export every saved checkpoint (iter 100..572) to HF with Megatron Bridge, held-out PPL and
# HellaSwag for each (forgetting curves), then HellaSwag + JCommonsenseQA with per-sample logs for the final one.
#   pjsub -x NAME=R1 -o logs/export_eval_R1.out jobs/export_eval.sh
# SETS selects the PPL sets (default: all in scripts/eval_ppl.py); new sets are added to existing result files,
# e.g. SETS=en_wiki to add only the English Wikipedia set to runs evaluated before it existed.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
export SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs  # upstream lm_eval (see jobs/eval.sh)
CONV=/opt/Megatron-Bridge/examples/models/checkpoint_conversion.py
HF=${ROOT}/models/Qwen2.5-0.5B
SETS=${SETS:-ja:en:en_wiki}  # ":"-separated, because pjsub -x splits on ","
LM_EVAL="lm_eval --model hf --include_path ${ROOT}/lm_eval_tasks --batch_size 32 --seed 1234"
mkdir -p results/ppl results/lm_eval results/lm_eval_steps/${NAME} exports/${NAME}

for ITER in $(ls -d runs/${NAME}/ckpt/iter_* | sort); do
  STEP=$((10#${ITER##*iter_}))
  EXP=exports/${NAME}/step${STEP}
  # tokenizer files are not part of the Megatron checkpoint; the export writes config + weights
  [ -f ${EXP}/model.safetensors ] || ${RUN} python ${CONV} export --hf-model ${HF} --megatron-path ${ITER} \
    --hf-path ${EXP} --no-progress 2>&1 | ${FILTER} | grep -E "Successfully|Error|error" | grep -v Warning
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do [ -f ${EXP}/$f ] || cp ${HF}/$f ${EXP}/; done
  echo "== ${NAME} step ${STEP}"
  ${RUN} python scripts/eval_ppl.py --model ${EXP} --sets $(echo ${SETS} | tr : ,) \
    --out results/ppl/${NAME}_step${STEP}.json 2>&1 | ${FILTER} | grep -E "^(ja|en|en_wiki):|Error"
  [ -d results/lm_eval_steps/${NAME}/step${STEP} ] || ${RUN} ${LM_EVAL} \
    --model_args pretrained=${EXP},dtype=bfloat16 --tasks hellaswag \
    --output_path results/lm_eval_steps/${NAME}/step${STEP} 2>&1 | ${FILTER} | grep -E "^\|.*acc_norm|Error|error" | grep -v Warning
done

FINAL=exports/${NAME}/step${STEP}
${RUN} ${LM_EVAL} --model_args pretrained=${FINAL},dtype=bfloat16 --tasks hellaswag,jcommonsenseqa_local --log_samples \
  --output_path results/lm_eval/${NAME} 2>&1 | ${FILTER} | grep -E "^\||Error|error" | grep -v Warning
