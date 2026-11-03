#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:30:00
#PJM -j

# Phase 3 on one node (8 x A100):
#   smoke: 100 CPT steps from the converted base checkpoint on the R2 blend (0.8 JA / 0.2 EN), checkpoint at 100,
#          WandB offline log
#   throughput: TP=1 (DP=8) vs TP=2 + SP (DP=4), 50 steps each at several micro-batch sizes, GBS 256 x 2048

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)

OUT=${ROOT}/runs/smoke
mkdir -p ${OUT}
BLEND=0.8,${ROOT}/data/megatron/wiki_ja_train_text_document,0.2,${ROOT}/data/megatron/fineweb_train_text_document

run() {  # name, overrides...
  NAME=$1; shift
  echo "===== ${NAME}: $* ====="
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > ${OUT}/${NAME}.mem.csv &
  SMI=$!
  SINGULARITYENV_WANDB_TAGS=smoke,${NAME} ${RUN} torchrun --nproc-per-node 8 scripts/pretrain_qwen.py \
    --config-file configs/cpt_base.yaml --data ${BLEND} \
    logger.wandb_project=cpt-ja-qwen0.5b-smoke logger.wandb_exp_name=${NAME} logger.wandb_save_dir=${OUT}/wandb \
    logger.tensorboard_dir=${OUT}/${NAME}/tb "$@" 2>&1 | ${FILTER} > ${OUT}/${NAME}.log
  kill ${SMI}
  grep -E "iteration +(1|2|10|50|100)/" ${OUT}/${NAME}.log | cut -c1-330
  grep -m2 -E "memory \(MB\)|OutOfMemory|out of memory" ${OUT}/${NAME}.log
  echo "peak nvidia-smi MiB: $(sort -t, -k2 -n ${OUT}/${NAME}.mem.csv | tail -1)"
}

run smoke_r2_tp1_mbs4 train.train_iters=100 train.micro_batch_size=4 \
  checkpoint.save=${OUT}/smoke_r2_tp1_mbs4/ckpt checkpoint.load=${OUT}/smoke_r2_tp1_mbs4/ckpt
ls ${OUT}/smoke_r2_tp1_mbs4/ckpt

for cfg in "tp1_mbs8 1 8 false" "tp2sp_mbs8 2 8 true" "tp2sp_mbs16 2 16 true" "tp1_mbs2 1 2 false"; do
  set -- ${cfg}
  run thr_$1 train.train_iters=50 model.tensor_model_parallel_size=$2 train.micro_batch_size=$3 \
    model.sequence_parallel=$4 checkpoint.save=null checkpoint.load=null logger.wandb_project=null
done
