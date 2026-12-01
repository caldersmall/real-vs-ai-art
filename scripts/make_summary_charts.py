"""Makes the two summary charts used on the poster from results/results.json.

Run from the repo root:  python scripts/make_summary_charts.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = json.load(open(ROOT / "results" / "results.json"))
out = ROOT / "figures"

plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
NAVY, GRAY, GREEN, BLUE, PURPLE = "#002855", "#8C8C8C", "#5B8C5A", "#2F6DB5", "#7B4FA0"

models = {m["model"]: m for m in res["models"]}

# --- accuracy summary -------------------------------------------------------
names = ["Midterm baseline\n(color, edge, texture)", "+ frequency features", "CNN from scratch", "ResNet-18 fine-tuned"]
acc = [res["baseline"]["midterm_test_acc"] * 100,
       models["Baseline (hand-crafted + LogReg)"]["accuracy"] * 100,
       models["CNN from scratch"]["accuracy"] * 100,
       models["ResNet-18 fine-tuned"]["accuracy"] * 100]
ci = [None] + [tuple(v * 100 for v in models[k]["acc_ci"]) for k in
               ["Baseline (hand-crafted + LogReg)", "CNN from scratch", "ResNet-18 fine-tuned"]]
colors = ["#B8BEC6", GRAY, GREEN, BLUE]

fig, ax = plt.subplots(figsize=(10.3, 4.6), dpi=220)
y = np.arange(len(names))[::-1]
ax.barh(y, acc, color=colors, height=0.62)
for yi, a, c in zip(y, acc, ci):
    right = a
    if c:
        ax.errorbar(a, yi, xerr=[[a - c[0]], [c[1] - a]], fmt="none", ecolor="black", capsize=5, lw=1.5)
        right = c[1]
    ax.text(right + 0.3, yi, f"{a:.1f}%", va="center", fontsize=17, fontweight="bold", color=NAVY)
ax.set_yticks(y, names)
ax.set_xlim(85, 102.5)
ax.set_xticks([86, 88, 90, 92, 94, 96, 98, 100])
ax.set_xlabel("Test accuracy (%) · axis starts at 85% · whiskers = 95% CI")
ax.tick_params(axis="y", length=0)
plt.tight_layout()
plt.savefig(out / "accuracy_summary.png", facecolor="white")

# --- robustness summary -----------------------------------------------------
keep = ["Original", "JPEG q=70", "JPEG q=50", "Noise σ=5", "Blur σ=1", "Downscale 50%", "Crop 75% + resize"]
rob = {r["perturbation"]: r for r in res["robustness"]}
labels = ["Original", "JPEG\nq=70", "JPEG\nq=50", "Noise\nσ=5", "Blur\nσ=1", "Downscale\n50%", "Crop 75%\n+ resize"]

fig, ax = plt.subplots(figsize=(10.3, 5.2), dpi=220)
x = np.arange(len(keep))
w = 0.27
for k, (name, color, label) in enumerate([("CNN from scratch", GREEN, "CNN from scratch"),
                                          ("ResNet-18 fine-tuned", BLUE, "ResNet-18"),
                                          ("ResNet-18 robust-trained", PURPLE, "ResNet-18 robust-trained")]):
    ax.bar(x + (k - 1) * w, [rob[p][name] * 100 for p in keep], w, color=color, label=label)
ax.axhline(50, color="black", ls=":", lw=1.2)
ax.text(-0.45, 44, "coin flip (50%)", fontsize=13)
ax.axvspan(3.5, 5.5, color="#E0782A", alpha=0.08, lw=0)
ax.set_xticks(x, labels, fontsize=14)
ax.set_ylim(0, 100)
ax.set_ylabel("Test accuracy (%)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=13, frameon=False)
plt.tight_layout()
plt.savefig(out / "robustness_summary.png", facecolor="white")
print("saved charts to", out)
