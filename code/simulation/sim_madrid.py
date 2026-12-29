"""
Simulation of pruning policies on the real trees of a Madrid district.

Data:
  - Madrid tree inventory (datos.madrid.es, 300761): position, species and height of each tree.
  - Madrid Avisa citizen reports 2026 (212411): relative propensity by species and size,
    seasonality and exposure (density of reports not related to trees).
  - Urban Tree Database (USDA, RDS-2016-0005): relative growth between species and heterogeneity.

Monthly failure hazard of a tree:
  h = BASE * species_propensity * size_factor * seasonality * Z_cell * Z_tree * exp(K * overgrowth)
Z_cell and Z_tree are unobserved frailties (defects, condition, location). Citizen reports are generated
with the same intensity (and more where more people pass), so they carry information on Z.

Policies (same monthly budget of hours as the fixed rule):
  fixed_2_years  : 24 contiguous zones, one per month.
  greedy_basic   : prioritizes by species, size, time since the last pruning and exposure.
  greedy_reports : as the previous one, plus an estimate of Z_cell from the reports received (gamma-Poisson).
  oracle         : knows the real overgrowth and frailty (upper bound).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, RESULTS
import sys, json, os
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

U = DATA_MAD
DISTRICT = os.environ.get("DISTRICT", "CHAMBERI")
CELL = 100            # size of the work units (m)
MONTHS = 120
SPEED_KMH, SETUP_H = 12, 0.75
HAZ_BASE, HAZ_K = 1.5e-4, float(os.environ.get("HAZ_K", 1.4))
HORIZON = 6
REPORTS_PER_TREE_YEAR = float(os.environ.get("REPORTS", 0.025))  # rate observed in Madrid (about 12,855 reports / 664,672 trees in about 9 months, annualized)
SIG_CELL, SIG_TREE = 0.6, 0.5     # unobserved frailty (log sd)
SIG_VIGOR, SIG_LIGHT = 0.207, 0.071  # heterogeneity of growth (UTD)
ALPHA = 2.0                       # gamma prior for the estimate of Z_cell from reports

SEASON = np.array([0.1, 0.2, 0.8, 1.6, 2.0, 1.9, 1.5, 1.2, 0.9, 0.5, 0.2, 0.1]); SEASON /= SEASON.mean()
# seasonality of 'poor condition' reports in 2026 (February replaced by the January-March mean because of a storm; October to December assumed)
SUMMER = np.array([336, 427, 517, 562, 644, 617, 912, 861, 669, 500, 400, 350], float); SUMMER /= SUMMER.mean()
CUM = np.concatenate([[0.0], np.cumsum(np.tile(SEASON, 40))]); OFF = 288
def ssum(m0, m1): return CUM[np.asarray(m1) + OFF] - CUM[np.asarray(m0) + OFF]

RADIAL = {"PLATANUS": .131, "ULMUS PUMILA": .141, "ULMUS": .136, "CELTIS": .121, "ACER": .140, "PYRUS": .116,
          "PISTACIA": .102, "ROBINIA": .084, "KOELREUTERIA": .079, "FRAXINUS": .063, "PRUNUS": .037,
          "GLEDITSIA": .140, "CATALPA": .082, "TILIA": .148, "ZELKOVA": .142, "LAGERSTROEMIA": .050}
RADIAL_DEFAULT = 0.11
SIZE_EDGES = [0, 4, 8, 12, 16, 1000]
SIZE_REL = np.array([7.88, 7.28, 9.42, 12.58, 12.37]); SIZE_REL /= SIZE_REL.mean()


def load_district():
    t = pd.read_csv(U + "300761-8-arbolado-especies-madrid.csv", sep=";", encoding="utf-8-sig", low_memory=False, dtype=str)
    t = t[t.NUM_PARQUE.isna()]
    for c in ["X", "Y", "ALTURA_TOTAL"]:
        t[c] = pd.to_numeric(t[c].str.replace(",", "."), errors="coerce")
    city = t.dropna(subset=["X", "Y"])
    d = city[city.NBRE_DISTRITO == DISTRICT].copy()
    d["ALTURA_TOTAL"] = d.ALTURA_TOTAL.fillna(d.ALTURA_TOTAL.median()).clip(1, 40)
    # propensity by species (poor condition reports per tree, relative to the city mean)
    sp = pd.read_csv(RESULTS + "reports_by_species.csv", index_col=0)
    d["prop"] = d.ESPECIE.map(sp.condition_rel).fillna(1.0)
    d["rate"] = [next((v for k, v in RADIAL.items() if e.startswith(k)), RADIAL_DEFAULT) for e in d.ESPECIE.fillna("")]
    d["size_f"] = SIZE_REL[np.clip(np.searchsorted(SIZE_EDGES, d.ALTURA_TOTAL.values) - 1, 0, 4)]
    d["cell"] = ((d.X // CELL).astype(int).astype(str) + "_" + (d.Y // CELL).astype(int).astype(str))
    # exposure: reports not related to trees in the cell (proxy for people passing by)
    a = pd.read_csv(U + "212411-0-madrid-avisa-csv.csv", sep=";", encoding="utf-8-sig", low_memory=False,
                    usecols=["CATEGORIA_NIVEL1", "COORDENADA_REAL_X", "COORDENADA_REAL_Y"]).dropna()
    a = a[~a.CATEGORIA_NIVEL1.isin(["Arboles y parques", "Zonas verdes"])]
    a["cell"] = (a.COORDENADA_REAL_X // CELL).astype(int).astype(str) + "_" + (a.COORDENADA_REAL_Y // CELL).astype(int).astype(str)
    expo = a.groupby("cell").size()
    cells = d.groupby("cell").agg(x=("X", "mean"), y=("Y", "mean"), n=("X", "size"))
    cells["w"] = np.sqrt(expo.reindex(cells.index).fillna(0) + 1)
    cells["w"] /= cells.w.mean()
    d["ci"] = d.cell.map({c: i for i, c in enumerate(cells.index)}).astype(int)
    return d.reset_index(drop=True), cells.reset_index()


D, C = load_district()
N, NC = len(D), len(C)
CI = D.ci.values
X0, Y0 = C.x.min() - 200, C.y.min() - 200        # depot at a corner of the district
PTS = np.c_[(C.x.values - X0) / 1000, (C.y.values - Y0) / 1000]   # km
PRUNE_H_TREE = 0.2 + 0.03 * D.ALTURA_TOTAL.values
CELL_H = SETUP_H + np.bincount(CI, PRUNE_H_TREE, NC)
W = C.w.values
PROP_SZ = D.prop.values * D.size_f.values
OLD_MEAN = 0.73                                      # mean overgrowth (m/year) used in the earlier models
RATE = D.rate.values / np.average(D.rate.values) * OLD_MEAN / 12


def dist(a, b): return abs(a[0] - b[0]) + abs(a[1] - b[1])


def tour_km(idx):
    if len(idx) == 0: return 0.0
    left, cur, tot = list(idx), (0.0, 0.0), 0.0
    while left:
        k = min(range(len(left)), key=lambda j: dist(cur, PTS[left[j]]))
        tot += dist(cur, PTS[left[k]]); cur = PTS[left.pop(k)]
    return tot + dist(cur, (0.0, 0.0))


def insertion_km(route, i):
    pts = [(0.0, 0.0)] + [PTS[r] for r in route] + [(0.0, 0.0)]
    p = PTS[i]
    return min(dist(pts[k], p) + dist(p, pts[k + 1]) - dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))


def zones():
    band = 400 / 1000
    key = [(int(PTS[i, 0] // band), PTS[i, 1] * (1 if int(PTS[i, 0] // band) % 2 == 0 else -1)) for i in range(NC)]
    return np.array_split(np.array(sorted(range(NC), key=lambda i: key[i])), 24)


ZONES = zones()
BUDGET = float(np.mean([CELL_H[z].sum() + tour_km(z) / SPEED_KMH for z in ZONES]))


def hazard(g, zfac, month):
    return np.minimum(HAZ_BASE * PROP_SZ * zfac * SUMMER[month % 12] * np.exp(HAZ_K * g), 0.3)


def cell_scores(g_now, zfac, rate, month):
    """Risk (weighted by exposure) avoided in the next HORIZON months by pruning each cell."""
    gain = np.zeros(N)
    for h in range(1, HORIZON + 1):
        grow = rate * ssum(month, month + h)
        gain += hazard(g_now + grow, zfac, month + h) - hazard(grow, zfac, month + h)
    return np.bincount(CI, gain, NC) * W


def greedy(scores):
    chosen, route, used = [], [], 0.0
    cand = set(np.argsort(-scores)[:80].tolist())
    while cand:
        ratios = {k: scores[k] / (CELL_H[k] + insertion_km(route, k) / SPEED_KMH) for k in cand}
        k = max(ratios, key=ratios.get)
        cost = CELL_H[k] + insertion_km(route, k) / SPEED_KMH
        cand.remove(k)
        if ratios[k] <= 0: break
        if used + cost > BUDGET: continue
        chosen.append(k); route.append(k); used += cost
    return chosen


def simulate(policy, seed, sig_cell=SIG_CELL, sig_tree=SIG_TREE):
    rng = np.random.default_rng(seed)
    z = rng.lognormal(0, sig_cell, NC)[CI] * rng.lognormal(0, sig_tree, N)
    z /= z.mean()
    vigor = rng.lognormal(0, SIG_VIGOR, N) * rng.lognormal(0, SIG_LIGHT, NC)[CI]
    last = np.zeros(NC, int)
    for zi, zz in enumerate(ZONES): last[zz] = -(24 - zi)
    g = RATE * vigor * ssum(last[CI], 0)
    # calibrate the report rate so that its mean is the one observed in Madrid
    c_av = (REPORTS_PER_TREE_YEAR / 12) / np.mean(hazard(g, z, 6) * W[CI])
    av_obs = np.zeros(NC); av_exp = np.zeros(NC)
    ev = np.random.default_rng(seed + 999)
    fails = fails_w = km = 0.0
    for month in range(MONTHS):
        g_est = RATE * ssum(last[CI], month)
        if policy == "fixed_2_years":
            sel = list(ZONES[month % 24])
        elif policy == "oracle":
            sel = greedy(cell_scores(g, z, RATE * vigor, month))
        else:
            zhat = np.ones(N)
            if policy == "greedy_reports":
                zhat = ((ALPHA + av_obs) / (ALPHA + av_exp))[CI]
            sel = greedy(cell_scores(g_est, zhat, RATE, month))
        km += tour_km(sel)
        if sel:
            m = np.isin(CI, sel); g[m] = 0.0; last[sel] = month
        g += RATE * vigor * SEASON[month % 12] * ev.lognormal(0, 0.15, N)
        h = hazard(g, z, month)
        f = ev.random(N) < h
        fails += f.sum(); fails_w += (f * W[CI]).sum()
        # citizen reports: same risk intensity, more reports where more people pass
        lam = c_av * h * W[CI]
        av_obs += np.bincount(CI, ev.poisson(lam), NC)
        av_exp += np.bincount(CI, c_av * hazard(RATE * ssum(last[CI], month + 1), np.ones(N), month) * W[CI], NC)
    y = MONTHS / 12
    return dict(failures=fails / y, weighted_failures=fails_w / y, km=km / y)


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    sig = float(os.environ.get("SIGMA", SIG_CELL))
    print(f"{DISTRICT}: {N} trees, {NC} zones, sigma {sig}, reports/tree/year {REPORTS_PER_TREE_YEAR:.3f}", flush=True)
    r = {p: [] for p in ["fixed_2_years", "greedy_reports", "oracle"]}
    for sd in seeds:
        for p in r:
            r[p].append(simulate(p, sd, sig_cell=sig)["weighted_failures"])
        print(sd, {p: round(v[-1], 1) for p, v in r.items()}, flush=True)
    f = np.array(r["fixed_2_years"]); out = dict(district=DISTRICT, sigma=sig, reports=REPORTS_PER_TREE_YEAR)
    for p in ["greedy_reports", "oracle"]:
        d = (np.array(r[p]) - f) / f * 100
        out[p] = [round(d.mean(), 2), round(d.std(ddof=1) / np.sqrt(len(d)), 2)]
    print(out, flush=True)
    with open(RESULTS + "results_districts.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
