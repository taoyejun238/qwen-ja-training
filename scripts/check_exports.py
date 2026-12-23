#!/usr/bin/env python3
"""Scan every exported HF checkpoint for corrupted tensors: non-finite values, or a norm far from the base model's
(CPT moves weights by a few percent at most). R5 step 400 had 6 MLP weights whose values were all ~1e-38 garbage
(norm ~0 instead of ~40) while training itself was unaffected, so its saved checkpoint, not the run, was corrupted.

    python scripts/check_exports.py                                  -> 0.5B runs, results/export_check.json
    python scripts/check_exports.py --base models/Qwen2.5-7B --runs "7B_*" --out results/export_check_7b.json
Sharded checkpoints (model-0000x-of-0000n.safetensors) are read tensor by tensor, so a 7B model fits in host memory.
"""
import argparse
import glob
import json
import os

from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tensors(d):
    """Yield (name, tensor) for every tensor of an HF model dir, one at a time."""
    for f in sorted(glob.glob(f"{d}/*.safetensors")):
        with safe_open(f, framework="pt") as st:
            for k in st.keys():
                yield k, st.get_tensor(k)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="models/Qwen2.5-0.5B", help="base HF model dir, relative to the repo root")
    p.add_argument("--runs", default="R*", help="glob of run names under exports/")
    p.add_argument("--out", default="results/export_check.json")
    args = p.parse_args()

    base = {k: t.float().norm().item() for k, t in tensors(f"{ROOT}/{args.base}")}
    out = {}
    for d in sorted(glob.glob(f"{ROOT}/exports/{args.runs}/step*")):
        if not glob.glob(f"{d}/*.safetensors"):
            continue
        name = os.path.relpath(d, f"{ROOT}/exports")
        ratio, nonfinite, n = {}, [], 0
        for k, t in tensors(d):
            n += 1
            t = t.float()
            if not t.isfinite().all():
                nonfinite.append(k)
            if base.get(k, 0) > 0:
                ratio[k] = t.norm().item() / base[k]
        bad = sorted(k for k, r in ratio.items() if not 0.5 < r < 2.0)
        out[name] = {"tensors": n, "norm_ratio_min": min(ratio.values()), "norm_ratio_max": max(ratio.values()),
                     "bad_norm": bad, "non_finite": nonfinite}
        print(f"{name:14s} {n} tensors, norm/base {min(ratio.values()):.3f}-{max(ratio.values()):.3f}, "
              f"{len(bad)} bad, {len(nonfinite)} non-finite {bad[:6]}", flush=True)
    with open(f"{ROOT}/{args.out}", "w") as fo:
        json.dump(out, fo, indent=1)


if __name__ == "__main__":
    main()
