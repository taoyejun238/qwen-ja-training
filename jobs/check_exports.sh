#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# Check all exported checkpoints for all-zero / non-finite tensors (see scripts/check_exports.py).
#   pjsub -o logs/check_exports.out jobs/check_exports.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}
source jobs/env.sh
${RUN} python -I scripts/check_exports.py 2>&1 | ${FILTER} | grep -vE "Warning|warn"
