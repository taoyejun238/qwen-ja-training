#!/usr/bin/env python3
"""Clean + split raw corpora into train / held-out JSONL (input for Megatron's tools/preprocess_data.py).

Split is by document: documents are shuffled with a fixed seed and taken in order into the held-out set until
it holds >= --heldout-tokens Qwen tokens (EOD included); every other document goes to train. A document is in
exactly one split, and the held-out doc ids are written out so the disjointness can be re-checked.

    python scripts/prepare_data.py --source wiki_ja --out data/jsonl
    python scripts/prepare_data.py --source fineweb --out data/jsonl
    python scripts/prepare_data.py --source wiki_en --out data/jsonl
"""
import argparse
import glob
import json
import os
import random
import unicodedata

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    "wiki_ja": (f"{ROOT}/data/raw/wiki_ja/*.parquet", ["id", "url", "title", "text"]),
    "fineweb": (f"{ROOT}/data/raw/fineweb/*.parquet", ["id", "url", "dump", "date", "language_score", "text"]),
    # evaluation only (English held-out set unrelated to the FineWeb replay data); its train split is unused
    "wiki_en": (f"{ROOT}/data/raw/wiki_en/*.parquet", ["id", "url", "title", "text"]),
}


def clean(text, source):
    text = unicodedata.normalize("NFKC", text) if source == "wiki_ja" else text
    lines = [l.rstrip() for l in text.split("\n")]
    out, blank = [], 0
    for l in lines:  # collapse runs of blank lines
        blank = blank + 1 if not l else 0
        if blank <= 1:
            out.append(l)
    return "\n".join(out).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=SOURCES, required=True)
    p.add_argument("--out", default=f"{ROOT}/data/jsonl")
    p.add_argument("--min-chars", type=int, default=200, help="drop documents shorter than this after cleaning")
    p.add_argument("--heldout-tokens", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tokenizer", default=f"{ROOT}/models/Qwen2.5-0.5B")
    args = p.parse_args()

    pattern, cols = SOURCES[args.source]
    docs, n_raw = [], 0
    for f in sorted(glob.glob(pattern)):
        t = pq.read_table(f, columns=cols).to_pylist()
        n_raw += len(t)
        for row in t:
            row["text"] = clean(row["text"], args.source)
            if len(row["text"]) >= args.min_chars:
                docs.append(row)
        print(f"{os.path.basename(f)}: {len(t)} docs, kept so far {len(docs)}/{n_raw}", flush=True)

    docs.sort(key=lambda r: r["id"])  # make the shuffle independent of file order
    random.Random(args.seed).shuffle(docs)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    n_held, held_tokens = 0, 0
    while held_tokens < args.heldout_tokens:
        held_tokens += len(tok(docs[n_held]["text"])["input_ids"]) + 1  # +1 EOD
        n_held += 1

    os.makedirs(args.out, exist_ok=True)
    for split, part in [("heldout", docs[:n_held]), ("train", docs[n_held:])]:
        with open(f"{args.out}/{args.source}_{split}.jsonl", "w") as fo:
            for row in part:
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(f"{args.out}/{args.source}_heldout_ids.txt", "w") as fo:
        fo.write("\n".join(r["id"] for r in docs[:n_held]) + "\n")

    stats = {
        "source": args.source, "raw_docs": n_raw, "kept_docs": len(docs), "min_chars": args.min_chars,
        "heldout_docs": n_held, "heldout_tokens_incl_eod": held_tokens, "train_docs": len(docs) - n_held,
        "train_chars": sum(len(r["text"]) for r in docs[n_held:]), "seed": args.seed,
    }
    with open(f"{args.out}/{args.source}_stats.json", "w") as fo:
        json.dump(stats, fo, indent=1)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
