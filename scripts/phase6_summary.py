#!/usr/bin/env python3
"""Summarize the Phase 6 benchmark (runs/phase6/*.log) with llm.c-parallel's MFU formula.

llm.c (train_gpt2.cu, gpt2_estimate_mfu): flops/token = 6 N + 6 L C T, with N = all parameters of the full model
(tied embeddings, position embeddings, LayerNorms and biases included) and the A100 bf16 peak of 312 TFLOP/s.
With TP=8 and DP=1 each GPU does 1/8 of the flops of the B x T tokens of a step:
    MFU = (6 N + 6 L C T) * B * T / step_time / (8 * 312e12)
Megatron's own "throughput per GPU" counts more (attention as 12 L C T, the logits layer separately), so it is
reported next to it but not used for the comparison.

    python scripts/phase6_summary.py   ->   results/phase6.json + markdown table on stdout
"""
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L, C, T, VP, MAX_T, TP = 32, 4096, 1024, 50304, 2048, 8
# llm.c fill_in_parameter_sizes: wte, wpe, per layer (ln1 w/b, qkv w/b, attproj w/b, ln2 w/b, fc w/b, fcproj w/b), lnf w/b
N = VP * C + MAX_T * C + L * (12 * C * C + 13 * C) + 2 * C
FLOPS_PER_TOKEN = 6 * N + 6 * L * C * T
PEAK = 312e12
# llm.c-parallel README, "Sequence parallelism" memory table (GPT-3 6.7B, TP=8, DP=1, ZeRO-0): (B, SP) -> ms/step, MB
LLMC = {(8, "off"): (377.8, 31.1), (8, "on"): (383.3, 24.0), (12, "off"): (534.7, 37.9), (12, "on"): (536.3, 27.2),
        (16, "on"): (724.0, 30.4)}

ITER = re.compile(r"iteration +(\d+)/ +\d+ .*elapsed time per iteration \(ms\): ([\d.]+) .*throughput per GPU "
                  r"\(TFLOP/s/GPU\): ([\d.]+)")

rows = []
for log in sorted(glob.glob(f"{ROOT}/runs/phase6/b*_sp*.log")):
    b, sp = re.search(r"b(\d+)_sp(on|off)", log).groups()
    b = int(b)
    text = open(log).read()
    it = [(int(i), float(ms), float(tf)) for i, ms, tf in ITER.findall(text)]
    steady = [x for x in it if x[0] > 10]
    row = {"batch": b, "sp": sp, "oom": "OutOfMemoryError" in text or "out of memory" in text}
    if steady:
        ms = float(np.mean([x[1] for x in steady]))
        row.update({"steps_averaged": len(steady), "ms_per_step": ms, "tokens_per_s": b * T / (ms / 1e3),
                    "mfu_llmc_formula": FLOPS_PER_TOKEN * b * T / (ms / 1e3) / (TP * PEAK),
                    "megatron_tflops_per_gpu": float(np.mean([x[2] for x in steady]))})
    smi = f"{log[:-4]}.mem.csv"
    if os.path.exists(smi):
        row["peak_nvidia_smi_GB"] = max(int(l.split(",")[1]) for l in open(smi) if "," in l) * 2**20 / 1e9
    if (b, sp) in LLMC:
        lms, lmem = LLMC[(b, sp)]
        row.update({"llmc_ms_per_step": lms, "llmc_tokens_per_s": b * T / (lms / 1e3),
                    "llmc_mfu": FLOPS_PER_TOKEN * b * T / (lms / 1e3) / (TP * PEAK), "llmc_memory_GB": lmem})
    rows.append(row)
rows.sort(key=lambda r: (r["batch"], r["sp"] == "on"))

with open(f"{ROOT}/results/phase6.json", "w") as f:
    json.dump({"N": N, "flops_per_token": FLOPS_PER_TOKEN, "rows": rows}, f, indent=1)

print(f"N = {N:,}  flops/token (6N + 6LCT) = {FLOPS_PER_TOKEN / 1e9:.2f} GFLOP\n")
print("| B | SP | Megatron ms/step | tokens/s | MFU | peak memory (nvidia-smi) | "
      "llm.c ms/step | tokens/s | MFU | memory | Megatron speedup |")
print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
for r in rows:
    if r["oom"] or "ms_per_step" not in r:
        meg = "OOM | | | "
    else:
        meg = (f"{r['ms_per_step']:.1f} | {r['tokens_per_s']:,.0f} | {r['mfu_llmc_formula']:.1%} | "
               f"{r['peak_nvidia_smi_GB']:.1f} GB")
    if "llmc_ms_per_step" in r:
        llmc = f"{r['llmc_ms_per_step']:.1f} | {r['llmc_tokens_per_s']:,.0f} | {r['llmc_mfu']:.1%} | {r['llmc_memory_GB']:.1f} GB"
        speed = f"{r['llmc_ms_per_step'] / r['ms_per_step']:.2f}x" if "ms_per_step" in r else ""
    else:
        llmc, speed = "- | - | - | -", ""
    print(f"| {r['batch']} | {r['sp']} | {meg} | {llmc} | {speed} |")
