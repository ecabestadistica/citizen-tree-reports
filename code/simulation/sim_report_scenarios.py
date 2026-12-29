"""Harder scenarios for simulator v2, in which the citizen reports depart from risk.
SCENARIO (environment variable, scenarios can be combined with '+'):
  base       : the original simulator (reports with an intensity proportional to risk).
  weak       : reports proportional to h^BETA with BETA = 0.5, so that risk explains less of the reports.
  tree       : half of the log variance of tree frailty (sigma 1.3) carries no risk and only affects the reports
               (repeated reporters). tree25: a quarter.
  treeextra  : the same tree reporting factor without risk (sigma 0.92), but added to the full risk frailty.
  zone       : persistent zone reporting propensity (sigma 0.6) that carries no risk.
  propensity : tree + zone.
  noise      : 30% of the reports fall on trees chosen at random.
The mean report rate is the same in all scenarios, and the planner does not change (it assumes reports proportional to risk)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os
import numpy as np
import sim_madrid as S
from sim_madrid_v2 import RHO, SIG_TREE, TREE_SETUP_H, D, CI, N, NC, W, TPTS, ORDER, INSP_H, INSP_EFF, CHRON_H, insertion_pts, tree_gain, greedy_trees, sweep
SCENARIO = os.environ.get("SCENARIO", "base")
BETA = 0.5 if "weak" in SCENARIO else 1.0
NOISE = 0.3 if "noise" in SCENARIO else 0.0
SIG_REP_ZONE = 0.6
FR_TREE = 0.25 if "tree25" in SCENARIO else (0.0 if "treeextra" in SCENARIO else (0.5 if ("tree" in SCENARIO or "propensity" in SCENARIO) else 0.0))
EXTRA = "treeextra" in SCENARIO   # tree reporting factor without risk ADDED, without reducing the risk frailty (sigma 1.3)
ZONE = ("zone" in SCENARIO) or ("propensity" in SCENARIO)


def simulate(policy, seed, sig_cell):
    rng = np.random.default_rng(seed)
    ztree = rng.lognormal(0, SIG_TREE, N)
    er = np.random.default_rng(seed + 555)   # reporting-only factors (they do not change the other random sequences)
    rep = np.ones(N)
    if FR_TREE > 0:   # a share FR_TREE of the log variance of tree frailty only affects the reports (repeated reporters)
        ztree = ztree ** np.sqrt(1 - FR_TREE)
        rep = rep * er.lognormal(0, SIG_TREE * np.sqrt(FR_TREE), N)
    if EXTRA:
        rep = rep * er.lognormal(0, SIG_TREE / np.sqrt(2), N)
    if ZONE:          # persistent zone reporting propensity that carries no risk
        rep = rep * er.lognormal(0, SIG_REP_ZONE, NC)[CI]
    rep = rep / rep.mean()
    lzc = rng.normal(0, sig_cell, NC)
    norm = np.mean(ztree * np.exp(lzc)[CI])
    vigor = rng.lognormal(0, S.SIG_VIGOR, N) * rng.lognormal(0, S.SIG_LIGHT, NC)[CI]
    last_c = np.zeros(NC, int)
    for zi, zz in enumerate(S.ZONES): last_c[zz] = -(24 - zi)
    last_t = last_c[CI].copy()
    g = S.RATE * vigor * S.ssum(last_t, 0)
    zfun = lambda: ztree * np.exp(lzc)[CI] / norm
    h0 = S.hazard(g, zfun(), 6)
    c_av = (S.REPORTS_PER_TREE_YEAR / 12) / np.mean(h0 * W[CI])
    c_rep = (S.REPORTS_PER_TREE_YEAR / 12) / np.mean(h0 ** BETA * W[CI] * rep)   # same mean report rate in all scenarios
    en = np.random.default_rng(seed + 777)
    a_c, a_t = 1 / np.expm1(sig_cell ** 2), 1 / np.expm1(SIG_TREE ** 2)   # shape of the gamma prior
    Oc = np.zeros(NC); Ec = np.zeros(NC); Ot = np.zeros(N); Et = np.zeros(N)
    ev = np.random.default_rng(seed + 999)
    frac = float(policy.split("_")[1]) / 100 if policy.startswith(("hybrid", "chronic")) else 0.0
    ptr = 0; bank = 0.0; fails_w = 0.0
    for month in range(S.MONTHS):
        fixed = []
        g_est = S.RATE * S.ssum(last_t, month)
        if policy == "fixed_2_years":
            cells, trees = list(S.ZONES[month % 24]), []
        elif policy == "oracle":
            sc = np.bincount(CI, tree_gain(g, zfun(), S.RATE * vigor, month), NC)
            cells, trees = S.greedy(sc), []
        else:
            zc = (a_c + Oc) / (a_c + Ec); zt = (a_t + Ot) / (a_t + Et)
            zhat = zc[CI] * zt
            if policy == "greedy_reports":
                cells, trees = S.greedy(np.bincount(CI, tree_gain(g_est, zhat, S.RATE, month), NC)), []
            else:
                bank += S.BUDGET * (1 - frac)
                cells, ptr, bank = sweep(ptr, bank)
                trees, fixed = [], []
                if policy.startswith("chronic") and frac > 0:
                    # chronic tree program: inspection and correction of defects (reduces frailty)
                    base_h = S.hazard(g_est, np.ones(N), month) * W[CI]
                    if policy.startswith("chronicbase"):   # control: chooses only by species, size and exposure
                        sc = base_h * CHRON_H
                    else:                                  # uses the report history of the tree
                        sc = np.maximum(zt - 1, 0) * zc[CI] * base_h * CHRON_H
                    fixed = greedy_trees(sc, S.BUDGET * frac, np.full(N, INSP_H))
                elif frac > 0:
                    sc = tree_gain(g_est, zhat, S.RATE, month); sc[np.isin(CI, cells)] = 0
                    trees = greedy_trees(sc, S.BUDGET * frac)
        if cells:
            m = np.isin(CI, cells); g[m] = 0; last_t[m] = month
        if trees:
            g[trees] = 0; last_t[trees] = month
        if policy.startswith("chronic") and fixed:
            ztree[fixed] = ztree[fixed] ** (1 - INSP_EFF) * np.minimum(ztree[fixed], 1.0) ** INSP_EFF
            Ot[fixed] = 0; Et[fixed] = 0
        # dynamics
        g += S.RATE * vigor * S.SEASON[month % 12] * ev.lognormal(0, 0.15, N)
        lzc = RHO * lzc + np.sqrt(1 - RHO ** 2) * ev.normal(0, sig_cell, NC)
        z = zfun()
        h = S.hazard(g, z, month)
        f = ev.random(N) < h
        fails_w += (f * W[CI]).sum()
        lam = c_rep * h ** BETA * W[CI] * rep
        av = ev.poisson((1 - NOISE) * lam)
        if NOISE: av = av + en.poisson(NOISE * lam.mean(), N)   # a share NOISE of the reports falls on trees at random
        ex = c_av * S.hazard(S.RATE * S.ssum(last_t, month + 1), np.ones(N), month) * W[CI]
        Oc = RHO * Oc + np.bincount(CI, av, NC); Ec = RHO * Ec + np.bincount(CI, ex, NC)
        Ot += av; Et += ex
    return fails_w / (S.MONTHS / 12)
