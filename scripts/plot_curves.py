#!/usr/bin/env python3
"""Forgetting curve: held-out JA / EN perplexity vs training step for R1-R3 (step 0 = R0, the base model).

    python scripts/plot_curves.py   ->   results/forgetting_curve.png, results/ppl_table.csv
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = [100, 200, 300, 400, 500, 572]
RUNS = {  # fixed categorical order (dataviz default palette, slots 1-3)
    "R1": ("R1  JA 100%", "#2a78d6"),
    "R2": ("R2  JA 80% + EN 20%", "#eb6834"),
    "R3": ("R3  JA 95% + EN 5%", "#1baf7a"),
}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

r0 = json.load(open(f"{ROOT}/results/ppl/R0.json"))
ppl = {r: [r0] + [json.load(open(f"{ROOT}/results/ppl/{r}_step{s}.json")) for s in STEPS] for r in RUNS}
xs = [0] + STEPS

with open(f"{ROOT}/results/ppl_table.csv", "w") as f:
    f.write("run,step,tokens_M,ja_ppl,en_ppl\n")
    for r in RUNS:
        for x, d in zip(xs, ppl[r]):
            f.write(f"{r},{x},{x * 256 * 2048 / 1e6:.1f},{d['ja']['ppl']:.4f},{d['en']['ppl']:.4f}\n")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#fcfcfb")
for ax, lang, title in [(axes[0], "ja", "Japanese held-out PPL (lower is better)"),
                        (axes[1], "en", "English held-out PPL (lower is better)")]:
    ax.set_facecolor("#fcfcfb")
    ax.axhline(r0[lang]["ppl"], color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"R0 (base) {r0[lang]['ppl']:.2f}", (300, r0[lang]["ppl"]), xytext=(0, -5), textcoords="offset points",
                color=MUTED, ha="center", va="top", fontsize=9)
    for r, (label, color) in RUNS.items():
        ys = [d[lang]["ppl"] for d in ppl[r]]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, markeredgecolor="#fcfcfb", markeredgewidth=1.5,
                label=label, zorder=3)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel("training step (x 0.52M tokens)")
    ax.set_xticks(xs)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(-15, 640)

# direct labels at the line ends where they do not collide; the legend carries identity everywhere
for r, (label, color) in RUNS.items():
    axes[1].annotate(r, (572, ppl[r][-1]["en"]["ppl"]), xytext=(8, 0), textcoords="offset points",
                     color=TEXT, va="center", fontsize=9)
axes[0].legend(frameon=False, loc="center right", labelcolor=TEXT)
fig.suptitle("Qwen2.5-0.5B CPT on Japanese Wikipedia, 300M tokens: Japanese gain vs English forgetting",
             color=TEXT, x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(f"{ROOT}/results/forgetting_curve.png", dpi=150, facecolor=fig.get_facecolor())
print("wrote results/forgetting_curve.png, results/ppl_table.csv")
