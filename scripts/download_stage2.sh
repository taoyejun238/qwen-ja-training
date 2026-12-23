#!/bin/bash
# Stage 2/3 downloads at pinned revisions (login node; network I/O only).
#   models/Qwen2.5-32B-Instruct   ~65 GB  teacher for synthetic data and GSM8K translation
#   data/raw/gsm8k/               GSM8K main train/test (MIT)
#   data/raw/mgsm/                MGSM ja + en test (CC-BY-SA-4.0), RL/SFT evaluation
#   data/raw/dolly_ja/            databricks-dolly-15k-ja (CC-BY-SA-3.0), the public SFT set
# Usage: bash scripts/download_stage2.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

get() {  # get URL DEST
  [ -s "$2" ] && { echo "skip $(basename "$2")"; return; }
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2" && echo "done $(basename "$2")"
}

HF=https://huggingface.co
get $HF/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet $ROOT/data/raw/gsm8k/train.parquet
get $HF/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet  $ROOT/data/raw/gsm8k/test.parquet
for l in ja en; do
  get $HF/datasets/juletxara/mgsm/resolve/b2f13d426afe3be8d69a7e739b36724db8b66bbc/$l/test-00000-of-00001.parquet $ROOT/data/raw/mgsm/${l}_test.parquet
done
get $HF/datasets/kunishou/databricks-dolly-15k-ja/resolve/6391034b0126850543299cda071dc6281c31a6fb/databricks-dolly-15k-ja.json $ROOT/data/raw/dolly_ja/databricks-dolly-15k-ja.json

REV=5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
URL=$HF/Qwen/Qwen2.5-32B-Instruct/resolve/$REV
DEST=$ROOT/models/Qwen2.5-32B-Instruct
for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json LICENSE \
         model.safetensors.index.json $(printf 'model-%05d-of-00017.safetensors ' $(seq 1 17)); do
  get $URL/$f $DEST/$f
done
cd $DEST && sha256sum *.safetensors > SHA256SUMS && du -sh $DEST
