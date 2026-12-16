"""Generate Figure 1 (two-panel bunching & default gradient) from results_38_paperB_round3.json.

Usage: python scripts/39_paperB_figures.py
"""
import os
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import SBA_DIR

RES_PATH = os.path.join(SBA_DIR, "results_38_paperB_round3.json")
with open(RES_PATH, "r", encoding="utf-8") as f:
    res = json.load(f)

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "figures",
)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), dpi=300)
fig.subplots_adjust(wspace=0.28, bottom=0.22, top=0.86, left=0.08, right=0.98)

# ------------------------------------------------------------------ Panel A: Spread distribution (>$50k)
hist_rows = res["fig1_hist_gt50k"]
labels_a = [r["hist_bin"].replace(" (Cap)", "\n(Cap)") for r in hist_rows]
shares_a = [r["share_pct"] for r in hist_rows]
colors_a = [
    "#1b365d" if "Cap" in r["hist_bin"] else ("#7a3b3b" if r["hist_bin"] == ">2.75" else "#9aa5b1")
    for r in hist_rows
]
x_a = np.arange(len(labels_a))
bars = ax1.bar(x_a, shares_a, width=0.72, color=colors_a, edgecolor="#222222", linewidth=0.4)

cap_idx = [i for i, r in enumerate(hist_rows) if "Cap" in r["hist_bin"]][0]
cap_val = shares_a[cap_idx]
ax1.annotate(
    f"{cap_val:.1f}%",
    xy=(cap_idx, cap_val),
    xytext=(cap_idx, cap_val + 2.2),
    ha="center",
    va="bottom",
    fontsize=8,
    fontweight="bold",
    color="#1b365d",
)
ax1.set_xticks(x_a)
ax1.set_xticklabels(labels_a, rotation=30, ha="right")
ax1.set_ylim(0, max(shares_a) * 1.18)
ax1.set_ylabel("Share of loans (%)")
ax1.set_xlabel("Spread over prime (percentage points)")
ax1.set_title("A. Spread distribution (loans > $50,000)", loc="left", fontweight="bold", pad=8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.yaxis.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
ax1.set_axisbelow(True)

# ------------------------------------------------------------------ Panel B: Default gradient (Table 4 Panel B)
p4b = res["table4_clean"]["panel_b"]["coef"]
order_b = [
    ("<2.00\n(Ref.)", None),
    ("2.00–\n2.24", "d_2.00-2.24"),
    ("2.25", "d_2.25"),
    ("2.26–\n2.74", "d_2.26-2.74"),
    ("2.75\n(Cap)", "d_2.75cap"),
    (">2.75", "d_gt2.75"),
]
x_b = np.arange(len(order_b))
y_b = [0.0 if key is None else p4b[key]["b_pp"] for _, key in order_b]
ci_b = [0.0 if key is None else 1.96 * p4b[key]["se_pp"] for _, key in order_b]

ax2.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
ax2.axvline(4.0, color="#1b365d", linestyle="--", linewidth=0.8, alpha=0.55)
ax2.axvspan(3.6, 4.4, color="#1b365d", alpha=0.06)

# Line connecting point estimates up to the ceiling
ax2.plot(x_b[:5], y_b[:5], color="#334e68", linewidth=1.1, zorder=2)

for idx, (lab, key) in enumerate(order_b):
    if key is None:
        ax2.scatter([idx], [0.0], color="#666666", s=26, zorder=4)
    else:
        col = "#1b365d" if key == "d_2.75cap" else ("#7a3b3b" if key == "d_gt2.75" else "#334e68")
        ax2.errorbar(
            idx, y_b[idx], yerr=ci_b[idx], fmt="o", color=col,
            ecolor=col, elinewidth=1.0, capsize=3, markersize=4.5, zorder=5,
        )

ax2.annotate(
    f"+{y_b[4]:.2f} pp\n(t = {p4b['d_2.75cap']['t']:.1f})",
    xy=(4, y_b[4]),
    xytext=(3.15, y_b[4] + 0.55),
    ha="center",
    fontsize=7.5,
    fontweight="bold",
    color="#1b365d",
    arrowprops=dict(arrowstyle="->", color="#1b365d", lw=0.7),
)

ax2.set_xticks(x_b)
ax2.set_xticklabels([lab for lab, _ in order_b])
ax2.set_ylabel("5-year default gap vs. <2.00 (pp)")
ax2.set_xlabel("Spread over prime (percentage points)")
ax2.set_title("B. Within-lender-year default gradient", loc="left", fontweight="bold", pad=8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.yaxis.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
ax2.set_axisbelow(True)
ax2.set_ylim(-0.35, max(np.array(y_b) + np.array(ci_b)) + 0.5)

png_path = os.path.join(OUT_DIR, "fig1_bunching_and_gradient.png")
pdf_path = os.path.join(OUT_DIR, "fig1_bunching_and_gradient.pdf")
fig.savefig(png_path, dpi=300)
fig.savefig(pdf_path)
plt.close(fig)
print("Saved:", png_path, "and", pdf_path)
