#!/usr/bin/env python3
"""Held-out perplexity of an HF model on the exact token streams used for every run.

The held-out .bin/.idx (Qwen tokens, EOD after each document) is concatenated in document order and cut into
non-overlapping windows of --seq-len tokens; PPL = exp(mean NLL over all predicted tokens). The streams are the
same files for every run, so numbers are directly comparable.

    python scripts/eval_ppl.py --model exports/R1 --out results/ppl_R1.json
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from megatron.core.datasets.indexed_dataset import IndexedDataset
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {
    "ja": f"{ROOT}/data/megatron/wiki_ja_heldout_text_document",
    "en": f"{ROOT}/data/megatron/fineweb_heldout_text_document",
    # English Wikipedia: unrelated to the FineWeb replay data ("en" comes from the same FineWeb shard as the replay)
    "en_wiki": f"{ROOT}/data/megatron/wiki_en_heldout_text_document",
}


def windows(prefix, seq_len):
    ds = IndexedDataset(prefix)
    stream = np.concatenate([ds[i] for i in range(len(ds))]).astype(np.int64)
    n = len(stream) // seq_len * seq_len  # drop the final partial window (< seq_len tokens)
    return torch.from_numpy(stream[:n].reshape(-1, seq_len)), len(stream)


@torch.no_grad()
def nll(model, win, batch_size):
    total, count = 0.0, 0
    for i in range(0, len(win), batch_size):
        x = win[i : i + batch_size].cuda()
        logits = model(input_ids=x).logits
        total += F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum").item()
        count += x[:, 1:].numel()
    return total, count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model dir")
    p.add_argument("--out", required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--sets", default=",".join(SETS), help="comma-separated subset of: " + ",".join(SETS))
    args = p.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    res = {"model": args.model, "seq_len": args.seq_len}
    if os.path.exists(args.out):  # add new sets to an existing result file instead of replacing it
        res = json.load(open(args.out)) | res
    for name in args.sets.split(","):
        prefix = SETS[name]
        t = time.time()
        win, stream_tokens = windows(prefix, args.seq_len)
        total, count = nll(model, win, args.batch_size)
        res[name] = {"ppl": math.exp(total / count), "nll": total / count, "windows": len(win),
                     "predicted_tokens": count, "stream_tokens": stream_tokens}
        print(f"{name}: ppl {res[name]['ppl']:.4f} nll {total / count:.4f} ({len(win)} windows, {time.time() - t:.0f}s)",
              flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
