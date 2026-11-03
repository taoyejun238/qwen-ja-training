#!/usr/bin/env python3
"""Scan every exported HF checkpoint for corrupted tensors: non-finite values, or a norm far from the base model's
(CPT moves weights by a few percent at most). R5 step 400 had 6 MLP weights whose values were all ~1e-38 garbage
(norm ~0 instead of ~40) while training itself was unaffected, so its saved checkpoint, not the run, was corrupted.

    python scripts/check_exports.py   ->   one line per checkpoint, results/export_check.json
"""
import glob
import json
import os

from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = {k: t.float().norm().item() for k, t in load_file(f"{ROOT}/models/Qwen2.5-0.5B/model.safetensors").items()}
out = {}
for f in sorted(glob.glob(f"{ROOT}/exports/R*/step*/model.safetensors")):
    name = os.path.relpath(os.path.dirname(f), f"{ROOT}/exports")
    w = load_file(f)
    ratio = {k: t.float().norm().item() / base[k] for k, t in w.items() if k in base and base[k] > 0}
    bad = sorted(k for k, r in ratio.items() if not 0.5 < r < 2.0)
    nonfinite = [k for k, t in w.items() if not t.float().isfinite().all()]
    out[name] = {"tensors": len(w), "norm_ratio_min": min(ratio.values()), "norm_ratio_max": max(ratio.values()),
                 "bad_norm": bad, "non_finite": nonfinite}
    print(f"{name:14s} {len(w)} tensors, norm/base {min(ratio.values()):.3f}-{max(ratio.values()):.3f}, "
          f"{len(bad)} bad, {len(nonfinite)} non-finite {bad[:6]}", flush=True)
with open(f"{ROOT}/results/export_check.json", "w") as fo:
    json.dump(out, fo, indent=1)
