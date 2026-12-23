#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=4
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# Smoke test of jobs/gen_synth.sh on 4 GPUs of a shared node (one TP4 engine, 16 items per task).
# The node=1 directive of the full job cannot be overridden for share-short, hence this wrapper.
#   pjsub -g $GROUP -o logs/gen_synth_smoke.out jobs/gen_synth_smoke.sh
export LIMIT=16 NSH=1
source ${PJM_O_WORKDIR}/jobs/gen_synth.sh
