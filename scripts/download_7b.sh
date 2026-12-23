#!/bin/bash
# Download Qwen2.5-7B (base) weights at a pinned revision (login node; network I/O only). ~15 GB.
# Usage: bash scripts/download_7b.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REV=d149729398750b98c0af14eb82c78cfe92750796
URL=https://huggingface.co/Qwen/Qwen2.5-7B/resolve/$REV
DEST=$ROOT/models/Qwen2.5-7B
for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json LICENSE \
         model.safetensors.index.json model-0000{1,2,3,4}-of-00004.safetensors; do
  [ -s $DEST/$f ] && { echo "skip $f"; continue; }
  curl -fsSL --retry 5 -C - -o $DEST/$f.part $URL/$f && mv $DEST/$f.part $DEST/$f && echo "done $f"
done
cd $DEST && sha256sum *.safetensors > SHA256SUMS && du -sh $DEST
