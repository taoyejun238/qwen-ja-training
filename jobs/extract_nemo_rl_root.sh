#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# The NeMo-RL image's virtual environments (vLLM worker, NeMo-RL itself) use Python interpreters under
# /root/.local/share/uv, but /root is mode 700 in the image, so as a normal user no venv python can start.
# Extract the image's /root (owned by us afterwards) and bind it over /root at run time:
#   singularity exec -B ${ROOT}/containers/nemo_rl_root:/root containers/nemo_rl_v0.6.0.sif ...
# (then packed into one squashfs file by jobs/pack_nemo_rl_root.sh, and the directory removed: inode limit)
#   pjsub -o logs/extract_nemo_rl_root.out jobs/extract_nemo_rl_root.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}/containers
SIF=nemo_rl_v0.6.0.sif
SQ=${ROOT}/containers/.nemo_rl_fs.sqfs
singularity sif dump 4 ${SIF} > ${SQ}
unsquashfs -n -d nemo_rl_root_tmp ${SQ} root
rm -f ${SQ}
rm -rf nemo_rl_root && mv nemo_rl_root_tmp/root nemo_rl_root && rmdir nemo_rl_root_tmp
chmod -R u+rwX nemo_rl_root
du -sh nemo_rl_root; find nemo_rl_root | wc -l; ls -la nemo_rl_root nemo_rl_root/.local/share/uv/python
V=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
singularity exec --nv --cleanenv -B /work -B ${ROOT}/containers/nemo_rl_root:/root ${SIF} ${V} -c \
  "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
