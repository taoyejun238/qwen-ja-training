#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:10:00
#PJM -j

# Debug "Failed to enter in shared mount namespace" on compute nodes: try several ways to start the container.
SIF=${PJM_O_WORKDIR}/containers/nemo_25.09.02.sif
grep NoNewPrivs /proc/self/status
mount | grep -E " /work | /tmp " | head -3
try() { echo "===== $1"; shift; timeout 300 "$@" 2>&1 | grep -v "not a valid test operator" | tail -4; echo "exit ${PIPESTATUS[0]}"; }

module purge; source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
try "3.9.5 exec"            singularity exec $SIF python -c "print('ok')"
try "3.9.5 exec --nv"       singularity exec --nv $SIF nvidia-smi -L
try "3.9.5 exec -u --nv"    singularity exec -u --nv $SIF nvidia-smi -L
