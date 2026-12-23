#!/usr/bin/env python3
"""HellaSwag / JCommonsenseQA: accuracy per checkpoint and paired comparisons between runs.

The unpaired standard error of one HellaSwag score (10,042 questions) is about 0.5 points, but every run answers the
same questions, so differences between two models are tested on the per-question results (lm_eval --log_samples):
d_i = correct_A(i) - correct_B(i), SE = std(d) / sqrt(n), z = mean(d) / SE. This is much tighter than combining two
unpaired standard errors, because most questions are answered the same way by both models.

    python scripts/hellaswag_analysis.py   ->   results/hellaswag_steps.csv, results/paired_tests.json, tables on stdout
    python scripts/hellaswag_analysis.py 7B_R3 7B_R0   ->   paired test of two runs, results/paired_tests_7B_R3_vs_7B_R0.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = ["R1", "R2", "R3", "R4", "R5"]
STEPS = [100, 200, 300, 400, 500, 572]
TASKS = {"hellaswag": "acc_norm", "jcommonsenseqa_local": "acc"}


def latest(pattern):
    files = sorted(glob.glob(pattern))  # file names end in an ISO timestamp
    return files[-1] if files else None


def score(results_file, task):
    r = json.load(open(results_file))["results"][task]
    return r[f"{TASKS[task]},none"], r[f"{TASKS[task]}_stderr,none"]


def per_question(run, task):
    f = latest(f"{ROOT}/results/lm_eval/{run}/*/samples_{task}_*.jsonl")
    rows = sorted((json.loads(l) for l in open(f)), key=lambda s: s["doc_id"])
    return np.array([s[TASKS[task]] for s in rows])


def paired(a, b):
    d = a - b
    se = d.std(ddof=1) / math.sqrt(len(d))
    return {"diff": float(d.mean()), "se": float(se), "z": float(d.mean() / se),
            "a_only": int((d > 0).sum()), "b_only": int((d < 0).sum()), "n": len(d)}


def main():
    # HellaSwag acc_norm over training (step 0 = R0); the last step comes from the final evaluation
    r0_hs = score(latest(f"{ROOT}/results/lm_eval/R0/*/results_*.json"), "hellaswag")[0]
    with open(f"{ROOT}/results/hellaswag_steps.csv", "w") as f:
        f.write("run,step,acc_norm,stderr\n")
        for run in RUNS:
            f.write(f"{run},0,{r0_hs:.4f},\n")
            for s in STEPS:
                res = latest(f"{ROOT}/results/lm_eval_steps/{run}/step{s}/*/results_*.json") if s != 572 else \
                    latest(f"{ROOT}/results/lm_eval/{run}/*/results_*.json")
                if res:
                    acc, se = score(res, "hellaswag")
                    f.write(f"{run},{s},{acc:.4f},{se:.4f}\n")

    # paired tests on the final models
    out = {}
    for task in TASKS:
        q = {run: per_question(run, task) for run in ["R0"] + RUNS}
        out[task] = {"accuracy": {run: float(v.mean()) for run, v in q.items()}}
        out[task]["vs_R0"] = {run: paired(q[run], q["R0"]) for run in RUNS}
        out[task]["vs_R1"] = {run: paired(q[run], q["R1"]) for run in RUNS if run != "R1"}
    with open(f"{ROOT}/results/paired_tests.json", "w") as f:
        json.dump(out, f, indent=1)

    for task, res in out.items():
        print(f"\n{task} ({TASKS[task]}), paired difference in points (z = diff / paired SE)")
        print("| run | acc | vs R0 | z | vs R1 | z |")
        print("|---|---:|---:|---:|---:|---:|")
        for run in ["R0"] + RUNS:
            a = res["vs_R0"].get(run)
            b = res["vs_R1"].get(run)
            fmt = lambda p: f"{100 * p['diff']:+.2f} +- {100 * p['se']:.2f} | {p['z']:+.1f}" if p else "- | -"
            print(f"| {run} | {100 * res['accuracy'][run]:.2f} | {fmt(a)} | {fmt(b)} |")


def pair_main(a, b):
    """Paired test of run a vs run b on both tasks, e.g. 7B_R3 vs 7B_R0 (results/paired_tests_<a>_vs_<b>.json)."""
    out = {task: paired(per_question(a, task), per_question(b, task)) for task in TASKS}
    for task, r in out.items():
        print(f"{task}: {a} - {b} = {100 * r['diff']:+.2f} +- {100 * r['se']:.2f} points (z = {r['z']:+.1f}), "
              f"only {a} right: {r['a_only']}, only {b} right: {r['b_only']}, n = {r['n']}")
    with open(f"{ROOT}/results/paired_tests_{a}_vs_{b}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    # no arguments: the 0.5B analysis; two run names: a paired comparison of those runs only
    pair_main(*sys.argv[1:3]) if len(sys.argv) == 3 else main()
