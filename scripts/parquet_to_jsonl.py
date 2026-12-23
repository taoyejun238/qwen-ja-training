#!/usr/bin/env python3
"""Convert the downloaded parquet files (GSM8K, MGSM) to jsonl, so the generation and RL code needs no pyarrow.

    python scripts/parquet_to_jsonl.py      (run with a python that has pandas + pyarrow, e.g. the container's)
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["gsm8k/train", "gsm8k/test", "mgsm/ja_test", "mgsm/en_test"]

for f in FILES:
    src, dst = f"{ROOT}/data/raw/{f}.parquet", f"{ROOT}/data/raw/{f}.jsonl"
    df = pd.read_parquet(src)
    with open(dst, "w") as fo:
        for i, row in enumerate(df.to_dict("records")):
            row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            fo.write(json.dumps({"id": i, **row}, ensure_ascii=False) + "\n")
    print(f"{dst}: {len(df)} rows, columns {list(df.columns)}")
