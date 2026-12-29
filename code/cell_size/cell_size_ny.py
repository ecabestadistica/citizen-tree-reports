"""Sensitivity to the cell size (New York). Usage: python3 cell_size_ny.py SIZE (50, 100 or 200)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY, RESULTS
import numpy as np, json, itertools, sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from scipy.special import gammaln
from scipy.stats import gamma as G
import statsmodels.api as sm
size = int(sys.argv[1])
d = np.load(WORK_NY + 'mats.npz'); R, F, grp = d['R'], d['F'], d['grp']
cell = np.load(WORK_NY + 'cells_ny.npz')[f'c{size}']
F2 = np.load(WORK_NY + 'F2.npy')
N, T = R.shape; NC = cell.max() + 1; NG = grp.max() + 1
M24, M25, M26 = d['m2024'], d['m2025'], d['m2026']   # trees at risk at the start of each year
def expected(t):
    br = np.bincount(grp, R[:, :t + 1].sum(1), NG) / np.maximum(np.bincount(grp, minlength=NG) * (t + 1), 1)
    base = br[grp]; E = np.zeros((N, t + 2))
    for s in range(t + 1): E[:, s] = base * R[:, s].sum() / base.sum()
    E[:, t + 1] = base * R[:, max(0, t - 1):t + 1].sum(0).mean() / base.sum()
    return E
def components(t, a_rho, a_phi, a_th, om):
    E = expected(t); Ri, Ei = R[:, :t + 1], E[:, :t + 1]
    Oc = np.array([np.bincount(cell, Ri[:, s], NC) for s in range(t + 1)]).T; Ec = np.array([np.bincount(cell, Ei[:, s], NC) for s in range(t + 1)]).T
    rho = (a_rho + Oc.sum(1)[cell] - Ri.sum(1)) / (a_rho + Ec.sum(1)[cell] - Ei.sum(1))
    w = om ** np.arange(t, -1, -1)
    phi = (a_phi + (Oc * w).sum(1)[cell] - (Ri * w).sum(1)) / (a_phi + ((Ec * w).sum(1)[cell] - (Ei * w).sum(1)) * rho)
    th = (a_th + Ri.sum(1)) / (a_th + Ei.sum(1) * rho)
    return E, rho, phi, th
def pll(y, lam): lam = np.maximum(lam, 1e-300); return float((y * np.log(lam / lam.sum())).sum())   # conditional on the total
best = None
for p in itertools.product([0.5, 2, 8], [0.5, 2, 8], [0.05, 0.2, 0.5, 1.0, 2.0], [0.0, 0.3, 0.6, 0.9]):
    E, rho, phi, th = components(3, *p); v = pll(R[M24, 4], (E[:, 4] * rho * phi * th)[M24])
    if best is None or v > best[-1]: best = [*p, v]
out = dict(cell_m=size, n_cells=int(NC), trees_per_cell=round(N / NC, 1), hyper=best[:4], sigma_theta=round(float(np.sqrt(np.log1p(1 / best[2]))), 2))
abl = {}
for name, p in [('tree', (best[0], best[1], 1e9, best[3])), ('transient', (best[0], 1e9, best[2], best[3])), ('propensity', (1e9, best[1], best[2], best[3]))]:
    E, rho, phi, th = components(3, *p); abl[name] = round(pll(R[M24, 4], (E[:, 4] * rho * phi * th)[M24]) - best[4])
out['ablation'] = abl
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(np.c_[d['gen'], d['dbh_c']]); X0 = enc.transform(np.c_[d['gen'], d['dbh_c']])
def feats(t):
    E, rho, phi, th = components(t, *best[:4]); pf = F[:, :t + 1].sum(1, keepdims=True) > 0
    return np.c_[X0, np.log(th), np.log(rho), np.log(phi), pf], (th, rho, phi, pf)
Xtr, _ = feats(3); Xte, raw = feats(4)
m = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(Xtr[M24], F[M24, 4]); p = m.predict_proba(Xte[M25])[:, 1]; o = np.lexsort((np.random.default_rng(0).random(len(p)), -p)); y = F[M25, 5]; Nte = int(M25.sum())
out['AUC'] = round(roc_auc_score(y, p), 3); out['top1'] = round(float(y[o[:Nte // 100]].sum() / y.sum()), 3); out['top5'] = round(float(y[o[:Nte // 20]].sum() / y.sum()), 3)
pb = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(X0[M24], F[M24, 4]).predict_proba(X0[M25])[:, 1]; off = np.log(pb / (1 - pb))
th, rho, phi, pf = [v[M25] for v in raw]; Z = np.c_[np.log(th), np.log(rho), np.log(phi)]; Z = (Z - Z.mean(0)) / Z.std(0)
for lab, yy in [('OR_all', y), ('OR_without_report', F2[M25, 5])]:
    mm = sm.Logit(yy, sm.add_constant(np.c_[off, Z, pf])).fit(disp=0); ci = mm.conf_int(0.10)
    out[lab] = {n: [round(float(np.exp(mm.params[k])), 2), round(float(np.exp(ci[k][0])), 2), round(float(np.exp(ci[k][1])), 2)] for n, k in zip(['tree', 'propensity', 'transient'], [2, 3, 4])}
E, rho, phi, th = components(5, *best[:4])
pr = G.sf(3, best[2] + R.sum(1), scale=1 / (best[2] + E[:, :6].sum(1) * rho))
np.save(f'{WORK_NY}chronic_{size}.npy', (pr > 0.8) & M26); out['chronic'] = int(((pr > 0.8) & M26).sum())   # chronic trees among the trees standing at the start of 2026
print(json.dumps(out), flush=True)
with open(RESULTS + 'cell_size.jsonl', 'a') as fh: fh.write(json.dumps({'city': 'New York', **out}) + '\n')
