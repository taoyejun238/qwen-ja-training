#!/bin/bash
#PJM -L rscgrp=debug-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:15:00
#PJM -j

# Check the WandB wrapper in scripts/pretrain_qwen.py (full config, tokens/s, MFU, memory) with 20 real-data steps.
module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
OUT=${ROOT}/runs/wandb_check
rm -rf ${OUT}
SINGULARITYENV_WANDB_TAGS=check ${RUN} torchrun --nproc-per-node 8 scripts/pretrain_qwen.py \
  --config-file configs/cpt_base.yaml --data ${ROOT}/data/megatron/wiki_ja_train_text_document \
  train.train_iters=20 logger.wandb_project=cpt-ja-qwen0.5b-smoke logger.wandb_exp_name=wandb_check \
  logger.wandb_save_dir=${OUT}/wandb logger.tensorboard_dir=${OUT}/tb checkpoint.save=null checkpoint.load=null \
  2>&1 | ${FILTER} | grep -E "iteration +(1|20)/|Traceback|Error" | cut -c1-200
${RUN} python -I scripts/wandb_dump.py ${OUT}/wandb/wandb/offline-run-*/run-*.wandb
