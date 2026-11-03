#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L elapse=0:05:00
#PJM -j

# Phase 0: check compute-node internet access, GPU driver, singularity availability.
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for u in https://huggingface.co https://nvcr.io/v2/ https://pypi.org/simple/ https://api.wandb.ai; do
  echo -n "$u -> "; timeout 10 curl -s -o /dev/null -w "%{http_code}\n" $u || echo "FAIL"
done
env | grep -i proxy
module purge; source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
singularity --version
singularity buildcfg | grep -iE "SESSIONDIR|SYSCONFDIR"
grep -E "^(allow setuid|enable overlay|enable underlay|mount home|user bind control)" /work/opt/local/x86_64/cores/singularity/3.9.5/etc/singularity/singularity.conf
cat /proc/sys/user/max_user_namespaces
df -h /tmp ${PJM_O_WORKDIR} | cat
