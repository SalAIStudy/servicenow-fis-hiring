"""Fig. 10 — baseline comparison: agreement vs. audited properties."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fis as ENGINE  # noqa: E402
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated categorical slots (see dataviz palette; validator: ALL CHECKS PASS)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY = "#8a8985"
VIOLET, YELLOW = "#4a3aa7", "#eda100"   # panel (b): distinct from panel (a) families
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8,
    "axes.edgecolor": GRID, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.labelcolor": INK2,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

df = pd.DataFrame(json.load(open(ROOT / "results" / "baseline_comparison.json")))

SHORT = {
    "Majority class": "Majority class",
    "Weighted additive (untrained)": "Weighted additive",
    "Decision tree (depth 3)": "Decision tree (d=3)",
    "Decision tree (unpruned)": "Decision tree (full)",
    "Logistic regression": "Logistic regression",
    "Proposed framework": "Proposed framework",
}
FAMILY = {
    "Majority class": ("Trivial floor", GRAY),
    "Weighted additive (untrained)": ("Untrained scorecard", AQUA),
    "Decision tree (depth 3)": ("Supervised", ORANGE),
    "Decision tree (unpruned)": ("Supervised", ORANGE),
    "Logistic regression": ("Supervised", ORANGE),
    "Proposed framework": ("Proposed framework", BLUE),
}

d = df.sort_values("kappa").reset_index(drop=True)
y = np.arange(len(d))
colors = [FAMILY[m][1] for m in d.model]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.15),
                               gridspec_kw={"width_ratios": [1.06, 1]})

# ---- Panel (a): agreement -------------------------------------------------
bars = ax1.barh(y, d.kappa, height=0.62, color=colors, zorder=3)
for b in bars:
    b.set_linewidth(0.8)
    b.set_edgecolor("white")
err = d.kappa_sd.values
m = err > 0
ax1.errorbar(d.kappa[m], y[m], xerr=err[m], fmt="none", ecolor=INK2,
             elinewidth=0.9, capsize=2.2, zorder=4)
for i, (k, s) in enumerate(zip(d.kappa, err)):
    off = 0.012 + (s if s > 0 else 0)
    ax1.text(k + off, i, f"{k:.3f}", va="center", ha="left", fontsize=7.2,
             color=INK)
ax1.set_yticks(y)
ax1.set_yticklabels([SHORT[m] for m in d.model], fontsize=7.4)
ax1.set_xlim(0, 1.0)
ax1.set_xlabel("Cohen's $\\kappa$ vs. reference labels", fontsize=7.8)
ax1.set_title("(a) Agreement", fontsize=8.6, pad=6, loc="left", color=INK)
ax1.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
ax1.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax1.spines[sp].set_visible(False)

# ---- Panel (b): audited property violations -------------------------------
h = 0.30
mono = d.monotonicity_violations.values.astype(float)
gate = d.gate_failures.values.astype(float)
b1 = ax2.barh(y + h / 1.55, mono, height=h, color=VIOLET, zorder=3,
              edgecolor="white", linewidth=0.6, label="Monotonicity violations")
b2 = ax2.barh(y - h / 1.55, gate, height=h, color=YELLOW, zorder=3,
              edgecolor="white", linewidth=0.6, label="DP-1 gate failures")
mx = max(mono.max(), gate.max())
for i in range(len(d)):
    for val, yy in ((mono[i], y[i] + h / 1.55), (gate[i], y[i] - h / 1.55)):
        txt = "0" if val == 0 else f"{int(val)}"
        ax2.text(val + mx * 0.015, yy, txt, va="center", ha="left", fontsize=6.8,
                 color=INK if val else "#008300",
                 fontweight="bold" if val == 0 else "normal")
ax2.set_yticks(y)
ax2.set_yticklabels([])
ax2.set_xlim(0, mx * 1.16)
ax2.set_xlabel("Violations over 57,918 adjacent comparisons /\n1,960 gate profiles",
               fontsize=7.4)
ax2.set_title("(b) Audited properties  (0 is the goal)", fontsize=8.6, pad=6,
              loc="left", color=INK)
ax2.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
ax2.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax2.spines[sp].set_visible(False)
ax2.legend(loc="lower right", frameon=False, fontsize=7, handlelength=1.1,
           borderaxespad=0.3)

# family legend for panel (a)
order = ["Proposed framework", "Untrained scorecard", "Supervised", "Trivial floor"]
col_of = {FAMILY[m][0]: FAMILY[m][1] for m in FAMILY}
handles = [plt.Rectangle((0, 0), 1, 1, color=col_of[f]) for f in order]
ax1.legend(handles, order, loc="lower right", frameon=False, fontsize=6.8,
           handlelength=1.1, borderaxespad=0.3)

fig.tight_layout(pad=0.7)
fig.savefig(str(ROOT / "results" / "fig_baseline_comparison.png"), dpi=600, bbox_inches="tight")
fig.savefig(str(ROOT / "results" / "fig_baseline_comparison.pdf"), bbox_inches="tight")
print("wrote Fig10_Baseline_Comparison.png / .pdf")
