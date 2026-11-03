#!/bin/bash
#PJM -L rscgrp=debug-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# Phase 1 container check on 8 A100s: bf16 matmul, TE Linear fwd/bwd, Triton JIT, NCCL all-reduce,
# then 10 Megatron Bridge training steps of Qwen2.5-0.5B on mock data (+ WandB offline logging + checkpoint save),
# then resume from that checkpoint for 2 more steps.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu); echo "max user processes: $(ulimit -u)"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

echo "===== gpu_sanity ====="
${RUN} torchrun --nproc-per-node 8 scripts/gpu_sanity.py 2>&1 | ${FILTER}

OUT=/tmp/${USER}/sanity_run; rm -rf ${OUT}  # a failed save of an earlier job may be on this node
ARGS="train.global_batch_size=32 train.micro_batch_size=2 train.eval_interval=1000 train.eval_iters=0 \
  model.seq_length=1024 dataset.sequence_length=1024 scheduler.lr_warmup_iters=2 scheduler.lr_decay_iters=12 \
  logger.log_interval=1 logger.log_throughput=true logger.tensorboard_dir=${OUT}/tb \
  logger.wandb_project=cpt-ja-sanity logger.wandb_exp_name=sanity logger.wandb_save_dir=${ROOT}/wandb_sanity \
  checkpoint.save=${OUT}/ckpt checkpoint.load=${OUT}/ckpt checkpoint.save_interval=10"

echo "===== megatron bridge mock 10 steps + save ====="
${RUN} torchrun --nproc-per-node 8 scripts/pretrain_qwen.py --mock ${ARGS} train.train_iters=10 2>&1 | ${FILTER}
ls ${OUT}/ckpt
echo "===== resume to 12 steps ====="
${RUN} torchrun --nproc-per-node 8 scripts/pretrain_qwen.py --mock ${ARGS} train.train_iters=12 2>&1 | ${FILTER}
ls ${ROOT}/wandb_sanity/wandb
