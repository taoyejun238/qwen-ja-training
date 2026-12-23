#!/bin/bash
# Parallel (4 streams) resume of the Qwen2.5-32B-Instruct shards; one stream was ~10 MB/s. Login node, network only.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
URL=https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/resolve/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
DEST=$ROOT/models/Qwen2.5-32B-Instruct
printf 'model-%05d-of-00017.safetensors\n' $(seq 1 17) | xargs -P 4 -I{} bash -c \
  "[ -s $DEST/{} ] && exit 0; curl -fsSL --retry 5 -C - -o $DEST/{}.part $URL/{} && mv $DEST/{}.part $DEST/{} && echo done {}"
ls $DEST/*.part 2>/dev/null && { echo "incomplete"; exit 1; }
cd $DEST && sha256sum *.safetensors > SHA256SUMS && du -sh $DEST
