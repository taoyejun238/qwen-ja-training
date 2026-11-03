#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:50:00
#PJM -j

# Phase 4: one CPT run (R1 / R2 / R3). Everything except the data blend comes from configs/cpt_base.yaml
# (TP=1, DP=8, MBS 4, GBS 256 x 2048, 572 steps = 300M tokens, seed 1234, checkpoint every 100 steps).
#   pjsub -x NAME=R1,DATA=1.0:JA                 -o logs/R1.out jobs/cpt_run.sh
#   pjsub -x NAME=R2,DATA=0.8:JA:0.2:EN          -o logs/R2.out jobs/cpt_run.sh
#   pjsub -x NAME=R3,DATA=0.95:JA:0.05:EN        -o logs/R3.out jobs/cpt_run.sh
# JA / EN in DATA are replaced by the training-set prefixes.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)

JA=${ROOT}/data/megatron/wiki_ja_train_text_document
EN=${ROOT}/data/megatron/fineweb_train_text_document
BLEND=$(echo ${DATA} | tr : , | sed "s|JA|${JA}|; s|EN|${EN}|")  # pjsub -x splits on commas, so DATA uses ":"
OUT=${ROOT}/runs/${NAME}
mkdir -p ${OUT}

# node / GPU state, to explain any throughput difference between runs on different nodes
hostname
nvidia-smi --query-gpu=index,clocks.max.sm,clocks.sm,power.limit,temperature.gpu --format=csv
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > ${OUT}/mem.csv &
SMI=$!

SINGULARITYENV_WANDB_TAGS=cpt,${NAME},$(echo ${DATA} | tr -d : | sed "s/JA/ja/; s/EN/en/") ${RUN} torchrun --nproc-per-node 8 \
  scripts/pretrain_qwen.py --config-file configs/cpt_base.yaml --data ${BLEND} \
  logger.wandb_exp_name=${NAME} logger.wandb_save_dir=${OUT}/wandb logger.tensorboard_dir=${OUT}/tb \
  checkpoint.save=${OUT}/ckpt checkpoint.load=${OUT}/ckpt 2>&1 | ${FILTER} > ${OUT}/train.log
kill ${SMI}
grep -E "iteration +(1|100|200|300|400|500|572)/" ${OUT}/train.log | cut -c1-260
echo "peak nvidia-smi MiB: $(sort -t, -k2 -n ${OUT}/mem.csv | tail -1)"
ls ${OUT}/ckpt
