#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# containers/nemo_rl_root (the image's /root, see jobs/extract_nemo_rl_root.sh) holds ~160k files, mostly the uv
# cache that every NeMo-RL venv symlinks into. The group is close to its inode limit, so pack it into one squashfs
# file and mount that read-only over /root instead:
#   singularity exec -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ containers/nemo_rl_v0.6.0.sif ...
#   pjsub -o logs/pack_nemo_rl_root.out jobs/pack_nemo_rl_root.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}/containers
rm -f nemo_rl_root.sqfs.tmp
mksquashfs nemo_rl_root nemo_rl_root.sqfs.tmp -noappend -no-progress -no-xattrs -processors 8 | tail -3
mv nemo_rl_root.sqfs.tmp nemo_rl_root.sqfs
ls -la nemo_rl_root.sqfs
V=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
singularity exec --nv --cleanenv -B /work -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ nemo_rl_v0.6.0.sif \
  ${V} -c "import vllm, torch; print('OK vllm', vllm.__version__, torch.cuda.is_available())"
singularity exec --nv --cleanenv -B /work -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ nemo_rl_v0.6.0.sif \
  /opt/nemo_rl_venv/bin/python -c "import nemo_rl; print('OK nemo_rl', nemo_rl.__file__)"
