"""Figure 7. Chronic tree program versus its control, by district.

Values are those of the chronic tree program table of the paper, from results/original/table_chronic_program.csv
(mean change in weighted failures relative to the budget-balanced fixed cycle, and standard error over
paired replicates). Bars show 90% CI = mean +/- 1.645 SE.

Usage: python3 fig7_chronic_program.py OUTPUT_FILE
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig7.png"

PROGRAM = "#1b7f5e"
CONTROL = "#d95f02"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#d9d9d9"
Z90 = 1.645
LABEL_BOX = dict(boxstyle="square,pad=0.1", fc="white", ec="none")

# district, reports per 1,000 trees and year, program (mean, se), control (mean, se), budget share
rows = [
    ("Salamanca", 30, (-14.9, 1.1), (6.1, 0.8), 5),
    ("Moratalaz", 29, (-15.3, 1.2), (6.8, 1.3), 5),
    ("Chamberí", 21, (-11.1, 1.2), (3.8, 1.1), 5),
    ("Hortaleza", 13, (-8.1, 1.5), (8.1, 1.6), 5),
    ("Carabanchel", 8, (0.5, 1.5), (14.1, 1.3), 10),
]


def pct(v):
    return f"{v:+.1f}%".replace("-", "−")


plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.labelcolor": INK})
fig, ax = plt.subplots(figsize=(7.5, 5.3), dpi=200)

ys = list(range(len(rows)))[::-1]
for y, (name, vol, prog, ctrl, share) in zip(ys, rows):
    ax.plot([prog[0], ctrl[0]], [y, y], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    for (m, se), color, marker in ((prog, PROGRAM, "o"), (ctrl, CONTROL, "s")):
        ax.errorbar(m, y, xerr=Z90 * se, fmt=marker, ms=8, color=color, mec="white", mew=1.2,
                    elinewidth=2, capsize=0, zorder=3)
        ax.annotate(pct(m), (m, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    va="bottom", fontsize=9.5, color=INK, bbox=LABEL_BOX, zorder=4)

labels = []
for name, vol, _, _, share in rows:
    note = "" if share == 5 else ", 10% of budget"
    labels.append(f"{name}{note}\n{vol} reports per 1,000 trees")
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=10, linespacing=1.3)
ax.tick_params(axis="y", length=0)

ax.axvline(0, color=INK, lw=1, zorder=2)
ax.set_xlim(-21, 19)
ax.set_ylim(-0.75, len(rows) - 0.4)
ax.set_xlabel("Change in weighted failures relative to the fixed cycle (%)")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)

ax.text(-0.6, -0.62, "← fewer failures", ha="right", va="center", fontsize=9, color=MUTED)
ax.text(0.6, -0.62, "more failures →", ha="left", va="center", fontsize=9, color=MUTED)

handles = [
    Line2D([], [], color=PROGRAM, marker="o", ls="", ms=8, label="Program, trees chosen by report history"),
    Line2D([], [], color=CONTROL, marker="s", ls="", ms=8, label="Control, trees chosen without report history"),
]
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=1, frameon=False,
           fontsize=9.5, handletextpad=0.3)
fig.savefig(OUT, dpi=200, facecolor="white")
print("saved", OUT)
