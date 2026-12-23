#!/usr/bin/env python3
"""Merge the translated GSM8K shards and write the RL / evaluation sets.

  data/synth/gsm8k_{train,test}_ja.jsonl   all shards, sorted by GSM8K id (scripts/eval_math.py reads the test file)
  data/rl/gsm8k_train_ja.jsonl             {"input": question, "output": answer} for NeMo-RL's ResponseDataset
  data/rl/mgsm_ja.jsonl                    MGSM-ja (250, human translation) in the same form: RL validation set

    python scripts/build_rl_data.py
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fmt(x):
    x = float(x)
    return str(int(x)) if x.is_integer() else str(x)


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)}")


for split in ["train", "test"]:
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/data/synth/shard*/gsm8k_{split}_ja.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    rows.sort(key=lambda r: r["id"])
    total = sum(1 for _ in open(f"{ROOT}/data/raw/gsm8k/{split}.jsonl"))
    print(f"gsm8k {split}: {len(rows)} of {total} translated with the answer intact")
    write(f"{ROOT}/data/synth/gsm8k_{split}_ja.jsonl", rows)
    if split == "train":
        write(f"{ROOT}/data/rl/gsm8k_train_ja.jsonl", [{"input": r["question"], "output": fmt(r["answer"])} for r in rows])

mgsm = [json.loads(l) for l in open(f"{ROOT}/data/raw/mgsm/ja_test.jsonl")]
write(f"{ROOT}/data/rl/mgsm_ja.jsonl", [{"input": r["question"], "output": fmt(r["answer_number"])} for r in mgsm])
