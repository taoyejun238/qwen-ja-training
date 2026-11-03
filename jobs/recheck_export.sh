#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# Re-export one checkpoint whose first export gave nonsense PPL (R5 step 400), compare the two exports tensor by
# tensor, and evaluate the new one.
#   pjsub -x NAME=R5,STEP=400 -o logs/recheck_export.out jobs/recheck_export.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
export SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs
CONV=/opt/Megatron-Bridge/examples/models/checkpoint_conversion.py
ITER=runs/${NAME}/ckpt/iter_$(printf %07d ${STEP})
OLD=exports/${NAME}/step${STEP}
NEW=exports/${NAME}/step${STEP}_reexport
rm -rf ${NEW}
${RUN} python ${CONV} export --hf-model models/Qwen2.5-0.5B --megatron-path ${ITER} --hf-path ${NEW} --no-progress \
  2>&1 | ${FILTER} | grep -E "Successfully|Error|error" | grep -v Warning
sha256sum ${OLD}/model.safetensors ${NEW}/model.safetensors
${RUN} python -I -c "
from safetensors.torch import load_file
a, b = load_file('${OLD}/model.safetensors'), load_file('${NEW}/model.safetensors')
bad = [(k, (a[k].float() - b[k].float()).abs().max().item(), a[k].float().isnan().any().item()) for k in a if not a[k].equal(b[k])]
print(f'{len(a)} tensors, {len(bad)} differ'); [print(*x) for x in bad[:10]]
" 2>&1 | ${FILTER} | grep -vE "Warning|warn"
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt; do cp models/Qwen2.5-0.5B/$f ${NEW}/; done
${RUN} python scripts/eval_ppl.py --model ${NEW} --out /tmp/${USER}_recheck.json 2>&1 | ${FILTER} | grep -E "^(ja|en|en_wiki):|Error"
