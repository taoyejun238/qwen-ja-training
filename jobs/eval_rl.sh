#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=2
#PJM -L jobenv=singularity
#PJM -L elapse=0:50:00
#PJM -j

# Evaluate GRPO checkpoints with the same math evaluation as the SFT models (scripts/eval_math.py): convert each
# NeMo-RL Megatron checkpoint to HF (examples/converters/convert_megatron_to_hf.py), then one model per GPU.
#   RUNNAME  GRPO run (runs/RUNNAME/ckpt/step_N)    STEPS  ":"-separated steps, e.g. 75:100
#   pjsub -g $GROUP -x RUNNAME=G1_S2,STEPS=75:100 -o logs/eval_rl_G1_S2.out jobs/eval_rl.sh
module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
source jobs/rl_env.sh
ulimit -u $(ulimit -Hu)
MPY=/opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python
VPY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
mkdir -p logs/eval_rl results/math
LIST=$(echo ${STEPS} | tr : ' ')
# convert all first (sequentially, GPU 0), then evaluate in parallel, one model per GPU
for S in ${LIST}; do
  C=${ROOT}/runs/${RUNNAME}/ckpt/step_${S}
  EXP=${ROOT}/exports/${RUNNAME}/step${S}
  [ -f ${EXP}/config.json ] && continue
  SINGULARITYENV_CUDA_VISIBLE_DEVICES=0 timeout 15m ${RUN} ${MPY} /opt/nemo-rl/examples/converters/convert_megatron_to_hf.py \
    --config ${C}/config.yaml --megatron-ckpt-path ${C}/policy/weights/iter_0000000 --hf-ckpt-path ${EXP} \
    > logs/eval_rl/${RUNNAME}_step${S}_convert.log 2>&1
  echo "convert step ${S}: exit $?"; ls ${EXP}
done
G=0
for S in ${LIST}; do
  SINGULARITYENV_CUDA_VISIBLE_DEVICES=${G} timeout 25m ${RUN} ${VPY} -I scripts/eval_math.py \
    --model ${ROOT}/exports/${RUNNAME}/step${S} --name ${RUNNAME}_step${S} > logs/eval_rl/${RUNNAME}_step${S}_math.log 2>&1 &
  G=$((G + 1))
done
wait
grep -H -E "^(mgsm_ja|gsm8k_ja_test) " logs/eval_rl/${RUNNAME}_*_math.log
grep -l -E "Traceback" logs/eval_rl/${RUNNAME}_*.log
