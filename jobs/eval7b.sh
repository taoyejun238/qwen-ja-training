#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:30:00
#PJM -j

# Stage 2 evaluation of one 7B CPT run on one node: every saved checkpoint (iter 100..572) and, with BASE=1, the
# original Qwen2.5-7B (as 7B_R0) are evaluated in parallel, one model per GPU (a 7B PPL pass over the three 5M-token
# held-out sets takes ~25 min on one A100, so a serial loop like jobs/export_eval.sh would not fit).
# Per model: export to HF (Megatron Bridge), held-out PPL (ja / en / en_wiki), HellaSwag; for the final checkpoint and
# the base model also HellaSwag + JCommonsenseQA with per-sample logs. Same output layout as jobs/export_eval.sh.
#   pjsub -x NAME=7B_R3,BASE=1 -o logs/eval7b_7B_R3.out jobs/eval7b.sh
#   pjsub -x NAME=7B_R1        -o logs/eval7b_7B_R1.out jobs/eval7b.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
export SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs  # upstream lm_eval (see jobs/eval.sh)
CONV=/opt/Megatron-Bridge/examples/models/checkpoint_conversion.py
HF=${ROOT}/models/Qwen2.5-7B
LM_EVAL="lm_eval --model hf --include_path ${ROOT}/lm_eval_tasks --batch_size 32 --seed 1234"
mkdir -p results/ppl results/lm_eval results/lm_eval_steps/${NAME} exports/${NAME} logs/eval7b/${NAME}

evaluate() {  # gpu model_dir ppl_name steps_dir final_dir
  local GPU=$1 MODEL=$2 PPL=$3 STEPDIR=$4 FINALDIR=$5
  export SINGULARITYENV_CUDA_VISIBLE_DEVICES=${GPU} SINGULARITYENV_MASTER_PORT=$((29500 + GPU))
  [ -f results/ppl/${PPL}.json ] || ${RUN} python scripts/eval_ppl.py --model ${MODEL} --sets ja,en,en_wiki --out results/ppl/${PPL}.json 2>&1 | ${FILTER} \
    | grep -E "^(ja|en|en_wiki):|Error"
  [ -z "${STEPDIR}" ] || [ -d ${STEPDIR} ] || ${RUN} ${LM_EVAL} --model_args pretrained=${MODEL},dtype=bfloat16 \
    --tasks hellaswag --output_path ${STEPDIR} 2>&1 | ${FILTER} | grep -E "^\|.*acc_norm|Error|error" | grep -v Warning
  [ -z "${FINALDIR}" ] || ${RUN} ${LM_EVAL} --model_args pretrained=${MODEL},dtype=bfloat16 \
    --tasks hellaswag,jcommonsenseqa_local --log_samples --output_path ${FINALDIR} 2>&1 | ${FILTER} \
    | grep -E "^\||Error|error" | grep -v Warning
}

ITERS=($(ls -d runs/${NAME}/ckpt/iter_* | sort))
LAST=${ITERS[-1]}
# Exports run one at a time: six concurrent 7B exports exhausted the host memory and were killed without a Python
# error (only one of six survived), so export serially (~2 min each), then evaluate in parallel.
for ITER in "${ITERS[@]}"; do
  EXP=exports/${NAME}/step$((10#${ITER##*iter_}))
  ls ${EXP}/*.safetensors >/dev/null 2>&1 || ${RUN} python ${CONV} export --hf-model ${HF} --megatron-path ${ITER} \
    --hf-path ${EXP} --no-progress 2>&1 | ${FILTER} | tail -3
  ls ${EXP}/*.safetensors >/dev/null 2>&1 || { echo "export of ${ITER} failed"; exit 1; }
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do [ -f ${EXP}/$f ] || cp ${HF}/$f ${EXP}/; done
done
free -g | head -2
GPU=0
for ITER in "${ITERS[@]}"; do
  STEP=$((10#${ITER##*iter_}))
  EXP=exports/${NAME}/step${STEP}
  (
    evaluate ${GPU} ${EXP} ${NAME}_step${STEP} results/lm_eval_steps/${NAME}/step${STEP} \
      $([ ${ITER} = ${LAST} ] && echo results/lm_eval/${NAME})
  ) > logs/eval7b/${NAME}/step${STEP}.log 2>&1 &
  GPU=$((GPU + 1))
done
if [ "${BASE}" = 1 ]; then
  evaluate ${GPU} ${HF} 7B_R0 "" results/lm_eval/7B_R0 > logs/eval7b/${NAME}/base.log 2>&1 &
fi
wait
${RUN} python -I scripts/check_exports.py --base models/Qwen2.5-7B --runs "${NAME}" --out results/export_check_${NAME}.json 2>&1 | ${FILTER} | grep -vE "Warning|warn"
for f in logs/eval7b/${NAME}/*.log; do echo "== ${f}"; cat ${f}; done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
