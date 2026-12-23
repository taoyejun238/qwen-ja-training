#!/bin/bash
#PJM -L rscgrp=short-a
#PJM -L node=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:30:00
#PJM -j

# Stage 2: one full-parameter SFT run of Qwen2.5-7B on one node (configs/sft_7b.yaml), then export to HF.
#   NAME   run name (runs/NAME, exports/NAME/final)
#   DATA   dolly | synth | mix  (data/sft/DATA, scripts/build_sft_data.py)
#   START  R3 (the CPT model 7B_R3) | R0 (the original Qwen2.5-7B)
#   ITERS  optional, a smoke test: train this many steps (export included)
#   pjsub -g $GROUP -x NAME=S_smoke,DATA=synth,START=R3,ITERS=10 -L elapse=0:30:00 -o logs/S_smoke.out jobs/sft7b_run.sh
#   pjsub -g $GROUP -x NAME=S1_dolly_R3,DATA=dolly,START=R3 -o logs/S1_dolly_R3.out jobs/sft7b_run.sh
# Default length: 2 epochs at GBS 64; weights saved after each epoch (halfway and at the end).

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
ulimit -u $(ulimit -Hu)
case ${START} in
  R3) CKPT=${ROOT}/runs/7B_R3/ckpt ;;
  R0) CKPT=${ROOT}/checkpoints/qwen25_7b_base ;;
  *) echo "START must be R3 or R0"; exit 1 ;;
esac
SFT=${ROOT}/data/sft/${DATA}
N=$(wc -l < ${SFT}/training.jsonl)
STEPS=${ITERS:-$(( (2 * N + 63) / 64 ))}
OUT=${ROOT}/runs/${NAME}
mkdir -p ${OUT}
echo "data ${DATA}: ${N} examples, start ${START} (${CKPT}), ${STEPS} steps"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > ${OUT}/mem_node0.csv &
SMI=$!
echo "ulimit -u soft $(ulimit -u) hard $(ulimit -Hu)"
# thread count of this user on the node every 2 s: the first smoke test died with "can't start new thread" while saving
( while true; do echo "$(date +%T) $(ps -L -u ${USER} --no-headers | wc -l)"; sleep 2; done ) > ${OUT}/threads.log &
THR=$!
export SINGULARITYENV_WANDB_TAGS=sft,7b,${NAME},${DATA},${START}
timeout ${TLIMIT:-80m} ${RUN} torchrun --nproc-per-node 8 scripts/pretrain_qwen.py --size 7b --config-file configs/sft_7b.yaml --sft ${SFT} \
  train.train_iters=${STEPS} checkpoint.save_interval=$(( (STEPS + 1) / 2 )) checkpoint.pretrained_checkpoint=${CKPT} \
  logger.wandb_exp_name=${NAME} logger.wandb_save_dir=${OUT}/wandb logger.tensorboard_dir=${OUT}/tb \
  checkpoint.save=${OUT}/ckpt checkpoint.load=${OUT}/ckpt > ${OUT}/train.log 2>&1
# straight to a file, filtered afterwards: through a pipe, a crashed run left the job waiting on the pipe until killed
echo "torchrun exit $?"
kill ${SMI} ${THR}
echo "max threads: $(sort -k2 -n ${OUT}/threads.log | tail -1)"
grep -E "iteration +(1|2|5|10|50|100|200|300|400|${STEPS})/" ${OUT}/train.log | cut -c1-240
grep -m3 -E "OutOfMemory|out of memory|Traceback|Error|pthread_create" ${OUT}/train.log | grep -v "_target_\|error_inj" | cut -c1-200
echo "peak nvidia-smi MiB (node 0): $(sort -t, -k2 -n ${OUT}/mem_node0.csv | tail -1)"

LAST=$(ls -d ${OUT}/ckpt/iter_* | sort | tail -1)
[ -n "${LAST}" ] || exit 1
EXP=${ROOT}/exports/${NAME}/final
HF=${ROOT}/models/Qwen2.5-7B
${RUN} python /opt/Megatron-Bridge/examples/models/checkpoint_conversion.py export --hf-model ${HF} \
  --megatron-path ${LAST} --hf-path ${EXP} --no-progress 2>&1 | grep -v torchao | tail -3
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do [ -f ${EXP}/$f ] || cp ${HF}/$f ${EXP}/; done
ls ${EXP}; du -sh ${EXP}
