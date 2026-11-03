#!/usr/bin/env python3
"""Forgetting curves: held-out JA / EN perplexity and HellaSwag vs training step for R1-R5 (step 0 = R0, the base).

    python scripts/plot_curves.py   ->   results/forgetting_curve.png, results/ppl_table.csv
(run scripts/hellaswag_analysis.py first: it writes results/hellaswag_steps.csv)
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = [100, 200, 300, 400, 500, 572]
RUNS = {  # fixed categorical order (dataviz default palette, slots 1-5)
    "R1": ("R1  JA 100%", "#2a78d6"),
    "R2": ("R2  JA 80% + EN 20%", "#eb6834"),
    "R3": ("R3  JA 95% + EN 5%", "#1baf7a"),
    "R4": ("R4  EN 100%", "#eda100"),
    "R5": ("R5  JA 100%, LR 1e-5", "#e87ba4"),
}
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

def load(path):  # None for a missing point (R5 step 400: its saved checkpoint was corrupted, see RESULTS.md)
    return json.load(open(path)) if os.path.exists(path) else None


r0 = json.load(open(f"{ROOT}/results/ppl/R0.json"))
ppl = {r: [r0] + [load(f"{ROOT}/results/ppl/{r}_step{s}.json") for s in STEPS] for r in RUNS}
xs = [0] + STEPS

with open(f"{ROOT}/results/ppl_table.csv", "w") as f:
    f.write("run,step,tokens_M,ja_ppl,en_fineweb_ppl,en_wiki_ppl\n")
    for r in RUNS:
        for x, d in zip(xs, ppl[r]):
            if d:
                f.write(f"{r},{x},{x * 256 * 2048 / 1e6:.1f},{d['ja']['ppl']:.4f},{d['en']['ppl']:.4f},"
                        f"{d['en_wiki']['ppl']:.4f}\n")

hs = {r: {} for r in RUNS}
for row in csv.DictReader(open(f"{ROOT}/results/hellaswag_steps.csv")):
    hs[row["run"]][int(row["step"])] = 100 * float(row["acc_norm"])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), facecolor=SURFACE)
panels = [
    (axes[0, 0], "Japanese Wikipedia held-out PPL (lower is better)",
     lambda r: [d and d["ja"]["ppl"] for d in ppl[r]], r0["ja"]["ppl"]),
    (axes[0, 1], "English FineWeb held-out PPL (same shard as the replay data)",
     lambda r: [d and d["en"]["ppl"] for d in ppl[r]], r0["en"]["ppl"]),
    (axes[1, 0], "English Wikipedia held-out PPL (unrelated to the replay data)",
     lambda r: [d and d["en_wiki"]["ppl"] for d in ppl[r]], r0["en_wiki"]["ppl"]),
    (axes[1, 1], "HellaSwag acc_norm, % (higher is better; SE about 0.5)",
     lambda r: [hs[r].get(x) for x in xs], hs["R1"][0]),
]
for ax, title, values, base in panels:
    ax.set_facecolor(SURFACE)
    ax.axhline(base, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"R0 (base) {base:.2f}", (300, base), xytext=(0, -5), textcoords="offset points",
                color=MUTED, ha="center", va="top", fontsize=9)
    for r, (label, color) in RUNS.items():
        pts = [(x, y) for x, y in zip(xs, values(r)) if y is not None]
        ax.plot(*zip(*pts), color=color, lw=2, marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=label, zorder=3)
    ax.set_title(title, color=TEXT, loc="left", fontsize=10.5)
    ax.set_xlabel("training step (x 0.52M tokens)")
    ax.set_xticks(xs)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(-15, 660)

# direct labels at the line ends where the end values are spread out; the legend carries identity everywhere
for r in RUNS:
    y = ppl[r][-1]["en"]["ppl"]
    dy = 6 if r == "R3" else 0  # R3 ends on the R0 line
    axes[0, 1].annotate(r, (572, y), xytext=(8, dy), textcoords="offset points", color=TEXT, va="center", fontsize=9)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=5,
           frameon=False, labelcolor=TEXT)
fig.suptitle("Qwen2.5-0.5B CPT, 300M tokens per run: Japanese gain, English forgetting, HellaSwag",
             color=TEXT, x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{ROOT}/results/forgetting_curve.png", dpi=150, facecolor=fig.get_facecolor())
print("wrote results/forgetting_curve.png, results/ppl_table.csv")
