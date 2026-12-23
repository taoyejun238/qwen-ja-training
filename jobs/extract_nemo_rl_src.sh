#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:30:00
#PJM -j

# /opt/nemo-rl (NeMo-RL's source, its examples/configs and 3rdparty Megatron-LM etc.) is mode 700 root in the image,
# so `import nemo_rl` fails with PermissionError for a normal user. Same fix as jobs/extract_nemo_rl_root.sh:
# extract it, pack it into one squashfs file (inode limit) and mount it over /opt/nemo-rl at run time:
#   -B ${ROOT}/containers/nemo_rl_src.sqfs:/opt/nemo-rl:image-src=/
# Also lists anything else in the image that a normal user cannot read.
#   pjsub -o logs/extract_nemo_rl_src.out jobs/extract_nemo_rl_src.sh

module purge
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
ROOT=${PJM_O_WORKDIR:?submit with pjsub from the repository root}
cd ${ROOT}/containers
SIF=nemo_rl_v0.6.0.sif
SQ=${ROOT}/containers/.nemo_rl_fs.sqfs
TMP=${ROOT}/containers/nemo_rl_src_tmp
singularity sif dump 4 ${SIF} > ${SQ}
echo "== unreadable dirs in the image (depth <= 3)"
unsquashfs -n -lls ${SQ} | awk '$1 ~ /^d/ && $1 !~ /r.x$/ {print $1, $2, $NF}' | awk -F/ 'NF <= 5' | head -40
rm -rf ${TMP}
unsquashfs -n -d ${TMP} ${SQ} opt/nemo-rl
rm -f ${SQ}
chmod -R u+rwX ${TMP}
du -sh ${TMP}/opt/nemo-rl; find ${TMP} | wc -l
mksquashfs ${TMP}/opt/nemo-rl nemo_rl_src.sqfs.tmp -noappend -no-progress -no-xattrs -processors 8 | tail -3
mv nemo_rl_src.sqfs.tmp nemo_rl_src.sqfs
rm -rf ${TMP}
ls -la nemo_rl_src.sqfs
RUN="singularity exec --nv --cleanenv -B /work -B ${ROOT}/containers/nemo_rl_root.sqfs:/root:image-src=/ -B ${ROOT}/containers/nemo_rl_src.sqfs:/opt/nemo-rl:image-src=/ ${SIF}"
${RUN} /opt/nemo_rl_venv/bin/python -c "import nemo_rl, torch; print('OK nemo_rl', nemo_rl.__file__, torch.__version__, torch.cuda.is_available())"
${RUN} bash -c 'cd /opt/nemo-rl && git log -1 --format="%H %cd" 2>&1 | head -1; ls examples examples/configs | head -60; ls 3rdparty; ls /opt/ray_venvs'
