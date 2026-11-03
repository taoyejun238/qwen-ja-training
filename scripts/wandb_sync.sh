#!/bin/bash
# Upload the offline WandB runs (R1-R3) from the login node. Needs a one-time `wandb login` (writes ~/.netrc):
#   source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
#   singularity exec containers/nemo_25.09.02.sif wandb login
# The container's wandb 0.23.0 cannot sync against the current wandb.ai server (upsert_run crashes in
# server_settings_introspection, yet the CLI still prints "done"), so syncing uses wandb 0.31.0 + its own deps,
# installed once with:  pip install --target pylibs_wandb wandb==0.31.0   (inside the container)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENTITY=${WANDB_ENTITY:?set WANDB_ENTITY to your WandB team or user name}
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
for r in R1 R2 R3; do
  SINGULARITYENV_PYTHONPATH=${ROOT}/pylibs_wandb singularity exec -B ${BIND:-/work} ${ROOT}/containers/nemo_25.09.02.sif \
    python -m wandb sync --entity ${ENTITY} --project cpt-ja-qwen0.5b --include-synced \
    ${ROOT}/runs/${r}/wandb/wandb/offline-run-*
done
