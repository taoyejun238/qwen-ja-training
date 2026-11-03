#!/bin/bash
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=2:00:00
#PJM -j

# Pull the NeMo container into a single SIF (1 inode). Layer cache + squashfs temp on node-local /tmp.
set -e
TAG=${TAG:-25.09.02}
OUT=${PJM_O_WORKDIR}/containers/nemo_${TAG}.sif
hostname; nproc; df -h /tmp | cat
echo -n "nvcr.io -> "; timeout 10 curl -s -o /dev/null -w "%{http_code}\n" https://nvcr.io/v2/
module purge; source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
export SINGULARITY_CACHEDIR=/tmp/$USER/sing_cache SINGULARITY_TMPDIR=/tmp/$USER/sing_tmp
mkdir -p $SINGULARITY_CACHEDIR $SINGULARITY_TMPDIR
time singularity pull ${OUT} docker://nvcr.io/nvidia/nemo:${TAG}
ls -l ${OUT}
rm -rf /tmp/$USER/sing_cache /tmp/$USER/sing_tmp
