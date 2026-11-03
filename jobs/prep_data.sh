#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=4
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Phase 2 (CPU only; gpu=4 is just to get ~half a node of cores/RAM): clean + split -> JSONL,
# then Megatron tools/preprocess_data.py (Qwen tokenizer, EOD appended per document) -> .bin/.idx.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_TOKENIZERS_PARALLELISM=false
RUN="singularity exec --cleanenv -B ${BIND:-/work} ${ROOT}/containers/nemo_25.09.02.sif"
NCPU=$(python3 -c "import os; print(len(os.sched_getaffinity(0)))"); echo "cpus=${NCPU} OMP_NUM_THREADS=${OMP_NUM_THREADS}"; free -g | head -2

${RUN} python -I scripts/prepare_data.py --source wiki_ja &
${RUN} python -I scripts/prepare_data.py --source fineweb &
wait

mkdir -p data/megatron
W=$(( NCPU / 4 > 1 ? NCPU / 4 : 1 ))
for name in wiki_ja_train wiki_ja_heldout fineweb_train fineweb_heldout; do
  ${RUN} python /opt/megatron-lm/tools/preprocess_data.py \
    --input data/jsonl/${name}.jsonl --json-keys text --output-prefix data/megatron/${name} \
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model ${ROOT}/models/Qwen2.5-0.5B \
    --append-eod --workers ${W} --log-interval 100000 2>&1 | grep -vE "not a valid test operator" | tail -3 &
done
wait
ls -l data/megatron
${RUN} python -I scripts/data_stats.py
