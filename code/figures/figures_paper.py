"""Figures 1 to 6 of the paper, with a common style (Figure 7 is drawn by fig7_chronic_program.py).
New York values are those of the trees at risk defined by activity (results/act) and Madrid persistence uses January to September in every year.

Values come from the tables and text of the paper, which take them from the result files listed in README.md. Figure 5 also reads
results/original/district_concentration.csv and the official district boundaries in data/madrid/madrid_districts.json
(converted from the shapefile of datos.madrid.es, dataset 300497).

Usage: python3 figures_paper.py OUTPUT_DIR
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, RESULTS
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import matplotlib.patheffects as pe

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
HERE = os.path.dirname(os.path.abspath(__file__))

# Common palette. Madrid and the report-based program are teal, New York is purple,
# orange marks the alternative (control, independent detection, risk scenario), gray the baselines.
TEAL, PURPLE, ORANGE = "#1b7f5e", "#7570b3", "#d95f02"
LIGHT_PURPLE = "#b3b0d9"
GRAY, LIGHT_GRAY = "#8c8c8c", "#cfcfcf"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e3e3e3"
Z90 = 1.645
WHITE_BOX = dict(boxstyle="square,pad=0.1", fc="white", ec="none")

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.facecolor": "white",
})


def pct(v, digits=1):
    return f"{v:.{digits}f}%"


def signed(v, digits=1):
    s = f"{v:+.{digits}f}"
    return s.replace("-", "−") + "%"


def panel(ax, letter, title):
    """Register a panel label. Labels are drawn by save(), once the layout is final."""
    if not hasattr(ax.figure, "_panels"):
        ax.figure._panels = []
    ax.figure._panels.append((ax, letter, title))


def draw_panel_labels(fig):
    """Bold letter plus short title at the outer top-left corner of each panel, all on one baseline."""
    panels = getattr(fig, "_panels", [])
    if not panels:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [ax.get_tightbbox(renderer).transformed(inv) for ax, _, _ in panels]
    top = max(b.y1 for b in boxes) + 0.025
    for (ax, letter, title), box in zip(panels, boxes):
        fig.text(box.x0, top, letter, fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom")
        fig.text(box.x0 + 0.022, top + 0.002, title, fontsize=10.5, color=INK, ha="left", va="bottom")


def save(fig, name):
    draw_panel_labels(fig)
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


# ---------------------------------------------------------------------------
def fig1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})

    # Madrid with reports from January to September in every year (results/madrid/persistence_madrid_jan_sep.json)
    rows = [("Species, size and exposure (reference)", 24.6, GRAY),
            ("Plus 2025 reports", 30.4, TEAL),
            ("Plus 2024 and 2025 reports", 29.8, TEAL),
            ("Plus 2023 to 2025 reports", 29.0, TEAL),
            ("Plus 2024 reports only", 24.2, GRAY),
            ("Plus 2023 reports only", 23.6, GRAY)]
    y = np.arange(len(rows))[::-1]
    a.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, (_, v, _) in zip(y, rows):
        a.text(v + 0.4, yi, pct(v), va="center", fontsize=9, color=INK)
    a.axvline(24.6, color=GRAY, lw=1, ls=":")
    a.set_yticks(y)
    a.set_yticklabels([r[0] for r in rows], color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 36)
    a.set_xlabel("Share of 2026 reports captured by the top 10% of zones (%)")
    a.spines["left"].set_visible(False)
    panel(a, "a", "Zones of 100 m")

    # Probability of a report the next year by previous years with reports, both cities, 90% CI.
    # Madrid: 2023 to 2025 -> 2026 (results/madrid/persistence_madrid_jan_sep.json). New York: 2022 to 2024 -> 2025 (results/act/results_ny.json).
    x = np.arange(4)
    wbar = 0.38
    for off, p, n, color, name in ((-wbar / 2, [1.2, 8.2, 19.5, 25.0], [647189, 16151, 1228, 104], TEAL, "Madrid"),
                                   (wbar / 2, [3.1, 12.5, 24.5, 34.4], [798206, 66049, 9185, 917], PURPLE, "New York")):
        p, n = np.array(p), np.array(n)
        ci = Z90 * np.sqrt(p / 100 * (1 - p / 100) / n) * 100
        b.bar(x + off, p, color=color, width=wbar, label=name)
        b.errorbar(x + off, p, yerr=ci, fmt="none", ecolor=INK, elinewidth=1.2, capsize=0)
        for xi, v, c in zip(x + off, p, ci):
            b.text(xi, v + c + 0.8, pct(v), ha="center", fontsize=8, color=INK, bbox=WHITE_BOX)
    b.set_xticks(x)
    b.set_xticklabels([str(k) for k in x], color=INK)
    b.tick_params(axis="x", length=0)
    b.set_xlabel("Previous years with a report")
    b.set_ylabel("Probability of a report the next year (%)")
    b.set_ylim(0, 40)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.legend(frameon=False, loc="upper left", fontsize=9)
    panel(b, "b", "Individual trees")
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    save(fig, "fig1.png")


# ---------------------------------------------------------------------------
def fig2():
    fig, (b, c) = plt.subplots(1, 2, figsize=(9.5, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(4)

    f = [0.7, 2.9, 6.0, 8.4]
    b.bar(x, f, color=PURPLE, width=0.62)
    for xi, v in zip(x, f):
        b.text(xi, v + 0.12, pct(v), ha="center", fontsize=9, color=INK)
    b.set_xticks(x)
    b.tick_params(axis="x", length=0)
    b.set_xlabel("Years with a report in 2022 to 2024")
    b.set_ylabel("Probability of a verified failure in 2025 (%)")
    b.set_ylim(0, 9.6)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    panel(b, "a", "Verified failures")

    rows = [("Diameter and genus (reference)", 5.2, GRAY),
            ("Plus report history", 6.5, PURPLE),
            ("Plus inspector rating", 7.7, GRAY),
            ("Plus both", 8.2, PURPLE)]
    y = np.arange(len(rows))[::-1]
    c.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, (_, v, _) in zip(y, rows):
        c.text(v + 0.2, yi, pct(v), va="center", fontsize=9, color=INK)
    c.set_yticks(y)
    c.set_yticklabels([r[0] for r in rows], color=INK)
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_xlim(0, 10)
    c.set_xticks([0, 2, 4, 6, 8, 10])
    c.set_xlabel("Failures captured by the top 1% of trees (%)")
    panel(c, "b", "Prioritization")
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    save(fig, "fig2.png")


# ---------------------------------------------------------------------------
NAMES = {"CHAMBERI": "Chamberí", "TETUAN": "Tetuán", "VICALVARO": "Vicálvaro", "CHAMARTIN": "Chamartín"}


def district_name(raw):
    if raw in NAMES:
        return NAMES[raw]
    name = raw.title().replace(" De ", " de ")
    return name


# Small shifts where the area centroid falls near a border (meters)
LABEL_SHIFT = {"USERA": (250, 150), "CIUDAD LINEAL": (350, -250)}


def ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def ring_centroid(r):
    x, y = r[:, 0], r[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * cross.sum()
    return (np.sum((x + np.roll(x, -1)) * cross) / (6 * a), np.sum((y + np.roll(y, -1)) * cross) / (6 * a))


def fig5():
    d = pd.read_csv(RESULTS + "district_concentration.csv")
    d["name"] = d.district.map(district_name)
    d = d.sort_values("sigma_zone").reset_index(drop=True)

    # Official district boundaries (datos.madrid.es, dataset 300497), same projection as the inventory
    with open(DATA_MAD + "madrid_districts.json") as fh:
        shapes = json.load(fh)["districts"]
    sigma = dict(zip(d.district, d.sigma_zone))

    cmap = LinearSegmentedColormap.from_list("teal", ["#e6f2ee", "#5fae92", TEAL, "#0b3f2e"])
    norm = Normalize(d.sigma_zone.min() - 0.03, d.sigma_zone.max())

    fig = plt.figure(figsize=(11, 5.6))
    m = fig.add_axes([0.02, 0.13, 0.45, 0.74])
    # Districts are numbered by their rank in panel b, from the highest zone frailty down
    rank = {dist: len(d) - k for k, dist in enumerate(d.district)}
    for s in shapes:
        dist = s["upper"].replace(" - ", "-")
        value = sigma[dist]
        rings = [np.array(r) for r in s["rings"]]
        for r in rings:
            m.add_patch(Polygon(r, closed=True, fc=cmap(norm(value)), ec="white", lw=0.8))
        main = max(rings, key=lambda r: abs(ring_area(r)))
        lx, ly = ring_centroid(main)
        dx, dy = LABEL_SHIFT.get(s["upper"], (0, 0))
        m.text(lx + dx, ly + dy, str(rank[dist]), ha="center", va="center", fontsize=8, fontweight="bold",
               color="white" if norm(value) > 0.55 else INK)
    m.autoscale_view()
    m.set_aspect("equal")
    m.axis("off")
    panel(m, "a", "Zone frailty by district")

    cax = fig.add_axes([0.08, 0.08, 0.3, 0.022])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Zone frailty $\\sigma$, standard deviation of log risk", color=INK, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, color=MUTED)

    b = fig.add_axes([0.6, 0.1, 0.3, 0.77])
    y = np.arange(len(d))
    b.hlines(y, d.ci_low, d.ci_high, color=MUTED, lw=1.4)
    b.scatter(d.sigma_zone, y, c=cmap(norm(d.sigma_zone)), s=46, edgecolors=INK, linewidths=0.6, zorder=3)
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.set_yticks(y)
    b.set_yticklabels([f"{len(d) - k}. {name}" for k, name in enumerate(d.name)], color=INK, fontsize=8.5)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlim(0.4, 1.1)
    b.set_ylim(-0.6, len(d) - 0.4)
    b.set_xlabel("Zone frailty $\\sigma$ with 90% bootstrap interval")
    panel(b, "b", "Districts ranked by zone frailty")
    for yi, v in zip(y, d.reports_per_tree_year * 1000):
        b.text(1.16, yi, f"{v:.0f}", va="center", ha="right", fontsize=8, color=MUTED, clip_on=False)
    b.text(1.16, len(d) - 0.1, "Reports per\n1,000 trees", ha="right", va="bottom", fontsize=8, color=MUTED,
           clip_on=False)
    save(fig, "fig5.png")


# ---------------------------------------------------------------------------
def fig6():
    # Paired by seed against the budget-balanced fixed cycle (results/original/table_pruning.csv), ordered by report volume
    districts = ["Salamanca", "Moratalaz", "Chamberí", "Hortaleza", "Carabanchel"]
    # Mean and standard error over 5 paired replicates. Bars show 90% CI = mean +/- 1.645 SE.
    pol = [("Rescheduling by reports", ORANGE, [1.5, -4.9, 1.5, 18.7, 9.9], [1.2, 1.3, 1.2, 2.3, 1.4]),
           ("Hybrid, 10% spot pruning", LIGHT_PURPLE, [-0.6, -1.6, 1.4, 1.1, 3.6], [1.0, 1.5, 1.0, 1.1, 1.9]),
           ("Hybrid, 20% spot pruning", PURPLE, [6.2, 6.3, 13.4, 20.8, 19.6], [1.2, 2.5, 1.9, 2.6, 1.5]),
           ("Oracle, upper bound", GRAY, [-13.5, -15.6, -11.4, -13.6, -15.1], [0.5, 1.3, 1.0, 1.0, 1.1])]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    h = 0.19
    base = np.arange(len(districts))[::-1]
    for k, (name, color, vals, ses) in enumerate(pol):
        yk = base + (1.5 - k) * h
        ax.barh(yk, vals, height=h * 0.9, color=color, label=name)
        ax.errorbar(vals, yk, xerr=Z90 * np.array(ses), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        for yi, v, se in zip(yk, vals, ses):
            gap = Z90 * se + 0.4
            ax.text(v + (gap if v >= 0 else -gap), yi, signed(v),
                    va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(base)
    ax.set_yticklabels(districts, color=INK, fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-23, 28)
    ax.set_xlabel("Change in weighted failures relative to the fixed cycle (%)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(-0.6, -0.62, "← fewer failures", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.text(0.6, -0.62, "more failures →", ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.set_ylim(-0.75, len(districts) - 0.45)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995),
               fontsize=9, handlelength=1.2, columnspacing=1.5)
    save(fig, "fig6.png")


# ---------------------------------------------------------------------------
def fig3():
    # Odds ratios per standard deviation, results/act/model_ny.json
    comps = ["Chronic tree frailty", "Transient zone component", "Zone reporting propensity"]
    allf = [(1.21, 1.2, 1.23), (1.06, 1.03, 1.09), (1.32, 1.28, 1.36)]
    ind = [(1.12, 1.07, 1.17), (1.12, 1.02, 1.22), (0.86, 0.79, 0.94)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    base = np.arange(3)[::-1]
    for vals, off, color, marker in ((allf, 0.15, PURPLE, "o"), (ind, -0.15, ORANGE, "s")):
        for yi, (m, lo, hi) in zip(base + off, vals):
            ax.plot([lo, hi], [yi, yi], color=color, lw=2, solid_capstyle="butt")
            ax.plot(m, yi, marker=marker, ms=8, color=color, mec="white", mew=1.2)
            ax.annotate(f"{m:.2f}", (hi, yi), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)
    ax.axvline(1, color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ticks = [0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.66, 1.45)
    ax.set_yticks(base)
    ax.set_yticklabels(comps, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Odds ratio of failure in 2025 per standard deviation, log scale")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color=PURPLE, marker="o", ls="-", lw=2, ms=8, label="All failures, 85% reported by citizens"),
               Line2D([], [], color=ORANGE, marker="s", ls="-", lw=2, ms=8, label="Failures detected without a citizen report")]
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(handles=handles, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 0.995), fontsize=9)
    save(fig, "fig3.png")


# ---------------------------------------------------------------------------
def fig4():
    # Recovery study, results/original/table_recovery.csv
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    sc = ["Baseline\n6 years", "4 years\nas Madrid", "Lower frailty\n$\\sigma_\\theta = 0.8$", "Half the\nreports",
          "Null\nscenario"]
    prec = np.array([0.94, 0.75, 0.91, 0.74, 0.94]) * 100
    rnd = np.array([0.07, 0.07, 0.04, 0.07, 0.07]) * 100
    x = np.arange(len(sc))
    w = 0.36
    a.bar(x - w / 2, prec, width=w, color=TEAL, label="Trees flagged as chronic")
    a.bar(x + w / 2, rnd, width=w, color=LIGHT_GRAY, label="Random selection")
    for xi, v in zip(x, prec):
        a.text(xi - w / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, color=INK)
    for xi, v in zip(x, rnd):
        a.text(xi + w / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, color=MUTED)
    a.set_xticks(x)
    a.set_xticklabels(sc, color=INK, fontsize=9)
    a.tick_params(axis="x", length=0)
    a.set_ylabel("Share that are truly chronic (%)")
    a.set_ylim(0, 108)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
    panel(a, "a", "Precision of the chronic tree flags")

    cats = ["All detected\nfailures", "Failures detected\nwithout a report"]
    series = [("Simulated, reporting only", GRAY, "o", [0.97, 0.59], None, -0.3),
              ("Simulated, reporting and risk", ORANGE, "s", [1.41, 0.72], None, 0.0),
              ("Observed in New York", INK, "D", [1.32, 0.86], [(1.28, 1.36), (0.79, 0.94)], 0.3)]
    for name, color, marker, vals, cis, off in series:
        for k, v in enumerate(vals):
            if cis:
                b.plot([k + off] * 2, cis[k], color=color, lw=2, zorder=1)
            b.plot(k + off, v, marker=marker, ms=8, color=color, mec="white", mew=1.1, ls="")
            b.annotate(f"{v:.2f}", (k + off, v), xytext=(8, 0), textcoords="offset points", va="center",
                       fontsize=8.5, color=INK)
    b.axhline(1, color=INK, lw=1)
    b.set_yscale("log")
    ticks = [0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.4]
    b.set_yticks(ticks)
    b.set_yticklabels([f"{t:g}" for t in ticks])
    b.minorticks_off()
    b.set_ylim(0.5, 1.6)
    b.set_xticks([0, 1])
    b.set_xticklabels(cats, color=INK)
    b.tick_params(axis="x", length=0)
    b.set_xlim(-0.5, 1.6)
    b.set_ylabel("Odds ratio of zone propensity")
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    handles = [Line2D([], [], color=s[1], marker=s[2], ls="", ms=8, label=s[0]) for s in series]
    b.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=9)
    panel(b, "b", "What the detection test can tell")
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    save(fig, "fig4.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
