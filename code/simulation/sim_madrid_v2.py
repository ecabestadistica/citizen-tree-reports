"""
Simulator v2 on a real Madrid district (uses the data loaded by sim_madrid.py).

Changes with respect to v1, following the validation 2023 to 2026:
  - Transient ZONE frailty: log Z_zone follows a monthly AR(1) with a correlation time of about 1 year
    (the reports of a zone only predict the next year).
  - Persistent TREE frailty (trees with reports keep having them years later).
  - The planner estimates both from reports: by zone with a decaying memory, by tree with the whole history
    (gamma-Poisson, prior with shape 1/(exp(sigma^2)-1)).
Policies:
  fixed_2_years  : cycle of 24 contiguous zones.
  greedy_reports : the whole budget by estimated priority (zones).
  hybrid_XX      : fixed cycle with (1-XX%) of the budget (the cycle becomes longer) and XX% for spot pruning
                   of the individual trees with the highest estimated risk (recent zone reports + tree history).
  chronic_XX     : fixed cycle with (1-XX%) of the budget and XX% for inspecting and correcting the trees with the highest
                   estimated chronic frailty (chronic tree program).
  chronicbase_XX : control of the program, the trees are chosen only by species, size and exposure.
  oracle         : knows the real state (upper bound).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import RESULTS
import os, sys, json
import numpy as np
import sim_madrid as S

RHO = np.exp(-1 / 12)          # monthly persistence of zone frailty (about 1 year)
SIG_TREE = float(os.environ.get("SIG_TREE", 1.0))
TREE_SETUP_H = 0.4             # stop for a spot pruning
D, CI, N, NC, W = S.D, S.CI, S.N, S.NC, S.W
TPTS = np.c_[(D.X.values - S.X0) / 1000, (D.Y.values - S.Y0) / 1000]
ORDER = np.concatenate(S.ZONES)                    # order of the sweep of the fixed cycle
INSP_H = float(os.environ.get("INSP_H", 1.5))      # hours of inspection and correction per tree
INSP_EFF = float(os.environ.get("INSP_EFF", 1.0))  # 1 = the frailty of the tree returns to the mean, 0.5 = it is halved
CHRON_H = 24                                       # months of benefit considered when prioritizing


def insertion_pts(route_pts, p):
    pts = [(0.0, 0.0)] + route_pts + [(0.0, 0.0)]
    return min(S.dist(pts[k], p) + S.dist(p, pts[k + 1]) - S.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))


def tree_gain(g_now, zfac, rate, month):
    gain = np.zeros(N)
    for h in range(1, S.HORIZON + 1):
        grow = rate * S.ssum(month, month + h)
        gain += S.hazard(g_now + grow, zfac, month + h) - S.hazard(grow, zfac, month + h)
    return gain * W[CI]


def greedy_trees(score, budget, tree_h=None):
    tree_h = S.PRUNE_H_TREE if tree_h is None else tree_h
    chosen, route, used = [], [], 0.0
    cand = list(np.argsort(-score)[:120])
    while cand:
        best, br, bc = None, 0, 0
        for k in cand:
            c = TREE_SETUP_H + tree_h[k] + insertion_pts(route, tuple(TPTS[k])) / S.SPEED_KMH
            if score[k] / c > br: best, br, bc = k, score[k] / c, c
        if best is None: break
        cand.remove(best)
        if used + bc > budget: continue
        chosen.append(best); route.append(tuple(TPTS[best])); used += bc
    return chosen


def sweep(ptr, bank):
    """Next stretch of the fixed cycle. 'bank' accumulates unspent hours so that, on average,
    the sweep uses exactly its share of the budget (as the fixed rule)."""
    sel, cost = [], 0.0
    while True:
        nxt = ORDER[ptr % NC]
        c2 = S.CELL_H[sel + [nxt]].sum() + S.tour_km(sel + [nxt]) / S.SPEED_KMH
        if c2 > bank and sel: break
        sel.append(nxt); ptr += 1; cost = c2
        if c2 > bank: break
    return sel, ptr, bank - cost


def simulate(policy, seed, sig_cell):
    rng = np.random.default_rng(seed)
    ztree = rng.lognormal(0, SIG_TREE, N)
    lzc = rng.normal(0, sig_cell, NC)
    norm = np.mean(ztree * np.exp(lzc)[CI])
    vigor = rng.lognormal(0, S.SIG_VIGOR, N) * rng.lognormal(0, S.SIG_LIGHT, NC)[CI]
    last_c = np.zeros(NC, int)
    for zi, zz in enumerate(S.ZONES): last_c[zz] = -(24 - zi)
    last_t = last_c[CI].copy()
    g = S.RATE * vigor * S.ssum(last_t, 0)
    zfun = lambda: ztree * np.exp(lzc)[CI] / norm
    c_av = (S.REPORTS_PER_TREE_YEAR / 12) / np.mean(S.hazard(g, zfun(), 6) * W[CI])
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
        av = ev.poisson(c_av * h * W[CI])
        ex = c_av * S.hazard(S.RATE * S.ssum(last_t, month + 1), np.ones(N), month) * W[CI]
        Oc = RHO * Oc + np.bincount(CI, av, NC); Ec = RHO * Ec + np.bincount(CI, ex, NC)
        Ot += av; Et += ex
    return fails_w / (S.MONTHS / 12)


def rr_calibration(sig_cell, seeds=range(5)):
    """Relative risk of a report the next year (tree with a report versus without) under the fixed cycle."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ztree = rng.lognormal(0, SIG_TREE, N); lzc = rng.normal(0, sig_cell, NC)
        vigor = rng.lognormal(0, S.SIG_VIGOR, N)
        last_c = np.zeros(NC, int)
        for zi, zz in enumerate(S.ZONES): last_c[zz] = -(24 - zi)
        last_t = last_c[CI].copy(); g = S.RATE * vigor * S.ssum(last_t, 0)
        norm = np.mean(ztree * np.exp(lzc)[CI])
        c_av = (S.REPORTS_PER_TREE_YEAR / 12) / np.mean(S.hazard(g, ztree * np.exp(lzc)[CI] / norm, 6) * W[CI])
        yrs = [np.zeros(N), np.zeros(N)]
        for month in range(24):
            m = np.isin(CI, S.ZONES[month % 24]); g[m] = 0
            g += S.RATE * vigor * S.SEASON[month % 12]
            lzc = RHO * lzc + np.sqrt(1 - RHO ** 2) * rng.normal(0, sig_cell, NC)
            h = S.hazard(g, ztree * np.exp(lzc)[CI] / norm, month)
            yrs[month // 12] += rng.poisson(c_av * h * W[CI])
        had, got = yrs[0] > 0, yrs[1] > 0
        out.append(got[had].mean() / got[~had].mean())
    return np.mean(out)


if __name__ == "__main__":
    sig = float(os.environ.get("SIGMA", 0.6))
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        print(f"SIG_TREE={SIG_TREE}: simulated RR = {rr_calibration(sig):.1f}"); sys.exit()
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
    pols = os.environ.get("POLICIES", "fixed_2_years,hybrid_0,greedy_reports,hybrid_10,hybrid_20,oracle").split(",")
    r = {p: [] for p in pols}
    print(f"{S.DISTRICT}: zone sigma {sig}, tree sigma {SIG_TREE}, reports {S.REPORTS_PER_TREE_YEAR}", flush=True)
    for sd in seeds:
        for p in pols: r[p].append(simulate(p, sd, sig))
        print(sd, {p: round(v[-1], 1) for p, v in r.items()}, flush=True)
    ref = os.environ.get("REF", "fixed_2_years"); f = np.array(r[ref]); out = dict(district=S.DISTRICT, sigma=sig, reports=S.REPORTS_PER_TREE_YEAR, haz_k=S.HAZ_K, sig_tree=SIG_TREE, n=len(seeds), ref=ref, insp_h=INSP_H, insp_eff=INSP_EFF)
    for p in [q for q in pols if q != ref]:
        d = (np.array(r[p]) - f) / f * 100
        out[p] = [round(float(d.mean()), 2), round(float(d.std(ddof=1) / np.sqrt(len(d))), 2)]
    print(out, flush=True)
    with open(os.environ.get("OUT", RESULTS + "results_hybrid.jsonl"), "a") as fh: fh.write(json.dumps(out) + "\n")
