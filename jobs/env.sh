# Common container environment for all compute-node jobs (source from a job script after `cd ${ROOT}`).
SIF=${ROOT}/containers/nemo_25.09.02.sif
export SINGULARITYENV_HF_HOME=${ROOT}/hf_home SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_WANDB_MODE=offline
export SINGULARITYENV_TRITON_CACHE_DIR=/tmp/${USER}/triton SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR=/tmp/${USER}/inductor
# The job's process limit (ulimit -u 2048) counts threads; inductor's default compile pool forks one worker per
# core in every rank, which exhausted it during the first checkpoint save ("can't start new thread").
export SINGULARITYENV_TORCHINDUCTOR_COMPILE_THREADS=1
BIND=${BIND:-/work}  # host tree that contains ROOT, mounted into the container (here: /work)
RUN="singularity exec --nv --cleanenv -B ${BIND} ${SIF}"
FILTER="grep --line-buffered -vE not.a.valid.test.operator|torchao"
