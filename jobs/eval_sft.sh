#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:00:00
#PJM -j

# Stage 2 evaluation of the four SFT runs on one node, one model per GPU:
#   GPUs 0-3: HellaSwag (0-shot) + JCommonsenseQA (3-shot) with lm_eval, the same harness and settings as the CPT
#             evaluation (jobs/eval7b.sh), so the numbers compare with 7B_R0 / 7B_R3 directly -> results/lm_eval/NAME
#   GPUs 4-7: Japanese math, greedy, chat template (scripts/eval_math.py, vLLM in the NeMo-RL container):
#             MGSM-ja (250) + translated GSM8K test (1,317) -> results/math/NAME.json; afterwards the same for the
#             base model (7B_R0) and the CPT model (7B_R3) as references
#   pjsub -g $GROUP -o logs/eval_sft.out jobs/eval_sft.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
RUNS=(S1_dolly_R3 S2_synth_R3 S3_mix_R3 S4_synth_R0)
LM_EVAL="lm_eval --model hf --include_path ${ROOT}/lm_eval_tasks --batch_size 32 --seed 1234"
RL_SIF=${ROOT}/containers/nemo_rl_v0.6.0.sif
VPY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
mkdir -p logs/eval_sft results/lm_eval results/math

lmeval() {  # gpu name model_dir
  SINGULARITYENV_CUDA_VISIBLE_DEVICES=$1 SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs timeout 50m ${RUN} ${LM_EVAL} \
    --model_args pretrained=$3,dtype=bfloat16 --tasks hellaswag,jcommonsenseqa_local --log_samples \
    --output_path results/lm_eval/$2 > logs/eval_sft/$2_lmeval.log 2>&1
}
math() {  # gpu name model_dir
  SINGULARITYENV_CUDA_VISIBLE_DEVICES=$1 SINGULARITYENV_VLLM_CACHE_ROOT=${ROOT}/cache/vllm \
    SINGULARITYENV_XDG_CACHE_HOME=${ROOT}/cache/xdg timeout 25m singularity exec --nv --cleanenv \
    --home ${ROOT}/cache/rlhome -B ${BIND} -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ ${RL_SIF} \
    ${VPY} -I scripts/eval_math.py --model $3 --name $2 > logs/eval_sft/$2_math.log 2>&1
}

for i in 0 1 2 3; do
  N=${RUNS[$i]}
  lmeval ${i} ${N} ${ROOT}/exports/${N}/final &
  ( math $((i + 4)) ${N} ${ROOT}/exports/${N}/final
    [ ${i} = 0 ] && math 4 7B_R0 ${ROOT}/models/Qwen2.5-7B
    [ ${i} = 1 ] && math 5 7B_R3 ${ROOT}/exports/7B_R3/step572 ) &
done
wait

for N in ${RUNS[@]} 7B_R0 7B_R3; do
  printf "%-12s " ${N}
  grep -h -E "^\|(hellaswag|jcommonsenseqa_local) " logs/eval_sft/${N}_lmeval.log 2>/dev/null | awk -F'|' '{printf "%s %s %s  ", $2, $6, $8}'
  grep -h -E "^(mgsm_ja|gsm8k_ja_test) " logs/eval_sft/${N}_math.log 2>/dev/null | tr '\n' ' '
  echo
done
grep -l -E "Traceback|Error" logs/eval_sft/*.log
