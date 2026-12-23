#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=2
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Stage 2: one Qwen2.5-7B CPT run on 2 nodes (16 x A100 40GB). Everything except the data blend comes from
# configs/cpt_7b.yaml (TP4 + SP, MBS 4, GBS 256 x 2048, 572 steps = 300M tokens, weights-only checkpoint every 100 steps).
#   pjsub -x NAME=7B_smoke,DATA=0.95:JA:0.05:EN,ITERS=20 -L elapse=0:20:00 -o logs/7B_smoke.out jobs/cpt7b_run.sh
#   pjsub -x NAME=7B_R3,DATA=0.95:JA:0.05:EN   -o logs/7B_R3.out jobs/cpt7b_run.sh
#   pjsub -x NAME=7B_R1,DATA=1.0:JA            -o logs/7B_R1.out jobs/cpt7b_run.sh
# Names follow the 0.5B runs with the same blend (R1: Japanese only, R3: 95% Japanese + 5% English).
# ITERS (smoke test only) shortens the run and saves once at the end.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh cuda/12.2 ompi-cuda/4.1.5-12.2 singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
NNODES=$(sort -u ${PJM_O_NODEINF} | wc -l)
MASTER=$(getent ahostsv4 $(head -1 ${PJM_O_NODEINF}) | awk 'NR==1{print $1}')

JA=${ROOT}/data/megatron/wiki_ja_train_text_document
EN=${ROOT}/data/megatron/fineweb_train_text_document
BLEND=$(echo ${DATA} | tr : , | sed "s|JA|${JA}|; s|EN|${EN}|")  # pjsub -x splits on commas, so DATA uses ":"
SHORT=${ITERS:+train.train_iters=${ITERS} checkpoint.save_interval=${ITERS}}
OUT=${ROOT}/runs/${NAME}
mkdir -p ${OUT}
echo "nodes: $(sort -u ${PJM_O_NODEINF} | tr '\n' ' ') master ${MASTER}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > ${OUT}/mem_node0.csv &
SMI=$!

export SINGULARITYENV_WANDB_TAGS=cpt,7b,${NAME},$(echo ${DATA} | tr -d : | sed "s/JA/ja/; s/EN/en/")
export SINGULARITYENV_NCCL_DEBUG=WARN
mpiexec -machinefile ${PJM_O_NODEINF} -n ${NNODES} -npernode 1 --bind-to none \
  -x PATH -x LD_LIBRARY_PATH -x SINGULARITYENV_WANDB_TAGS -x SINGULARITYENV_NCCL_DEBUG \
  bash jobs/torchrun_node.sh ${ROOT} ${MASTER} 29500 ${NNODES} \
  scripts/pretrain_qwen.py --size 7b --config-file configs/cpt_7b.yaml --data ${BLEND} \
  logger.wandb_exp_name=${NAME} logger.wandb_save_dir=${OUT}/wandb logger.tensorboard_dir=${OUT}/tb \
  checkpoint.save=${OUT}/ckpt checkpoint.load=${OUT}/ckpt ${SHORT} 2>&1 | ${FILTER} > ${OUT}/train.log
kill ${SMI}
grep -E "iteration +(1|2|5|10|20|100|200|300|400|500|572)/" ${OUT}/train.log | cut -c1-260
grep -m3 -E "OutOfMemory|out of memory|Traceback|Error" ${OUT}/train.log | cut -c1-200
echo "peak nvidia-smi MiB (node 0): $(sort -t, -k2 -n ${OUT}/mem_node0.csv | tail -1)"
ls ${OUT}/ckpt; du -sh ${OUT}/ckpt
