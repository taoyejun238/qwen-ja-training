#!/usr/bin/env python3
"""Count documents / tokens in every Megatron .bin/.idx dataset and check the EOD token + split disjointness."""
import glob
import json
import os

import numpy as np
from megatron.core.datasets.indexed_dataset import IndexedDataset
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = AutoTokenizer.from_pretrained(f"{ROOT}/models/Qwen2.5-0.5B")
print(f"tokenizer eos = {tok.eos_token!r} ({tok.eos_token_id})")

stats = {}
for idx in sorted(glob.glob(f"{ROOT}/data/megatron/*_text_document.idx")):
    prefix = idx[: -len(".idx")]
    ds = IndexedDataset(prefix)
    lens = ds.sequence_lengths
    last = {int(ds[i][-1]) for i in range(0, len(ds), max(1, len(ds) // 1000))}
    name = os.path.basename(prefix).replace("_text_document", "")
    stats[name] = {"docs": len(ds), "tokens": int(lens.sum()), "mean_doc_tokens": float(np.mean(lens)),
                   "median_doc_tokens": float(np.median(lens)), "last_token_of_docs": sorted(last)}
    print(name, json.dumps(stats[name]))

for src in ["wiki_ja", "fineweb", "wiki_en"]:
    held = set(open(f"{ROOT}/data/jsonl/{src}_heldout_ids.txt").read().split())
    overlap = sum(json.loads(l)["id"] in held for l in open(f"{ROOT}/data/jsonl/{src}_train.jsonl"))
    print(f"{src}: {len(held)} held-out ids, {overlap} of them in train")
    stats[f"{src}_heldout_train_overlap"] = overlap

with open(f"{ROOT}/data/megatron/stats.json", "w") as f:
    json.dump(stats, f, indent=1)
