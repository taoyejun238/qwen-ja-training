#!/bin/bash
# Download model + raw corpora at pinned revisions (run on the login node; network I/O only).
# Usage: bash scripts/download.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HF=https://huggingface.co

QWEN_REV=060db6499f32faf8b98477b0a26969ef7d8b9987
WIKI_REV=b04c8d1ceb2f5cd4588862100d08de323dccfbaa
FINEWEB_REV=9bb295ddab0e05d785b879661af7260fed5140fc

fetch() {  # url dest
  [ -s "$2" ] && { echo "skip $2"; return; }
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
  echo "done $2"
}

# Qwen2.5-0.5B (base)
for f in config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json LICENSE; do
  fetch $HF/Qwen/Qwen2.5-0.5B/resolve/$QWEN_REV/$f $ROOT/models/Qwen2.5-0.5B/$f
done

# Japanese Wikipedia 20231101.ja (all 15 shards, ~4.1 GB)
for i in $(seq -f %05g 0 14); do
  f=train-$i-of-00015.parquet
  fetch $HF/datasets/wikimedia/wikipedia/resolve/$WIKI_REV/20231101.ja/$f $ROOT/data/raw/wiki_ja/$f
done

# FineWeb sample-10BT, one shard (~2.1 GB)
fetch $HF/datasets/HuggingFaceFW/fineweb/resolve/$FINEWEB_REV/sample/10BT/000_00000.parquet $ROOT/data/raw/fineweb/000_00000.parquet

# English Wikipedia 20231101.en, first shard (~0.4 GB): English held-out set unrelated to the FineWeb replay data
fetch $HF/datasets/wikimedia/wikipedia/resolve/$WIKI_REV/20231101.en/train-00000-of-00041.parquet $ROOT/data/raw/wiki_en/train-00000-of-00041.parquet

cd $ROOT && sha256sum models/Qwen2.5-0.5B/* data/raw/*/*.parquet > data/raw/SHA256SUMS

# JCommonsenseQA v1.2 (JGLUE tag v1.2.0) as plain JSON lines: the HF copy (Rakuten/JGLUE) needs a remote loading script
for s in train valid; do
  fetch https://raw.githubusercontent.com/yahoojapan/JGLUE/refs/tags/v1.2.0/datasets/jcommonsenseqa-v1.2/$s-v1.2.json $ROOT/data/eval/jcommonsenseqa/$s-v1.2.json
done

# Upstream lm-evaluation-harness for the "hf" backend (the container's nvidia_lm_eval only has API backends).
# Installed with the container's pip into pylibs/ and put on PYTHONPATH by jobs/eval.sh only.
source ${PJM_O_WORKDIR:-.}/jobs/modules.sh singularity/3.9.5
singularity exec -B ${BIND:-/work} $ROOT/containers/nemo_25.09.02.sif \
  pip install --no-deps --target $ROOT/pylibs lm_eval==0.4.8 sqlitedict==2.1.0
# HellaSwag into the HF datasets cache (compute nodes run with HF_DATASETS_OFFLINE=1)
SINGULARITYENV_HF_HOME=$ROOT/hf_home singularity exec -B ${BIND:-/work} $ROOT/containers/nemo_25.09.02.sif \
  python -c "from datasets import load_dataset; load_dataset('hellaswag')"
