#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=1:00:00
#PJM -j

# English Wikipedia held-out set (evaluation only): same cleaning / split procedure as jobs/prep_data.sh, but only
# the held-out split is tokenized. It is an English PPL set unrelated to the FineWeb replay data.

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_TOKENIZERS_PARALLELISM=false
RUN="singularity exec --cleanenv -B ${BIND:-/work} ${ROOT}/containers/nemo_25.09.02.sif"

${RUN} python -I scripts/prepare_data.py --source wiki_en
${RUN} python /opt/megatron-lm/tools/preprocess_data.py \
  --input data/jsonl/wiki_en_heldout.jsonl --json-keys text --output-prefix data/megatron/wiki_en_heldout \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model ${ROOT}/models/Qwen2.5-0.5B \
  --append-eod --workers 4 --log-interval 100000 2>&1 | grep -vE "not a valid test operator" | tail -3
${RUN} python -I scripts/data_stats.py
