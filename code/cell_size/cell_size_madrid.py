"""Sensitivity to the cell size (Madrid). Usage: python3 cell_size_madrid.py SIZE (50, 100 or 200)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_MAD, RESULTS
import numpy as np, json, itertools, sys
from scipy.special import gammaln
from scipy.stats import spearmanr, gamma as G
size = int(sys.argv[1])
d = np.load(WORK_MAD + 'mats_madrid.npz', allow_pickle=True); C = np.load(WORK_MAD + 'cells_mad.npz')
R = d['R']; grp = d['grp'].copy(); grp[grp < 0] = grp.max() + 1; cell = C[f'c{size}']; expo_c = C[f'e{size}']
N, T = R.shape; NC = cell.max() + 1; NG = grp.max() + 1
def expected(t):
    br = np.bincount(grp, R[:, :t + 1].sum(1), NG) / np.maximum(np.bincount(grp, minlength=NG) * (t + 1), 1)
    base = br[grp]; E = np.zeros((N, t + 2))
    for s in range(t + 1): E[:, s] = base * R[:, s].sum() / base.sum()
    E[:, t + 1] = base * R[:, t].sum() / base.sum() * (R[:, t].sum() / max(R[:, t - 1].sum(), 1) if t >= 1 else 1)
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
    E, rho, phi, th = components(1, *p); v = pll(R[:, 2], E[:, 2] * rho * phi * th)
    if best is None or v > best[-1]: best = [*p, v]
out = dict(cell_m=size, n_cells=int(NC), trees_per_cell=round(N / NC, 1), hyper=best[:4], sigma_theta=round(float(np.sqrt(np.log1p(1 / best[2]))), 2))
E, rho, phi, th = components(2, *best[:4]); y = R[:, 3]; full = pll(y, E[:, 3] * rho * phi * th)
abl = {}
for name, p in [('tree', (best[0], best[1], 1e9, best[3])), ('transient', (best[0], 1e9, best[2], best[3])), ('propensity', (1e9, best[1], best[2], best[3]))]:
    E2, r2, f2, t2 = components(2, *p); abl[name] = round(pll(y, E2[:, 3] * r2 * f2 * t2) - full)
out['ablation'] = abl
jit = np.random.default_rng(0).random(N) * 1e-9; s = E[:, 3] * rho * phi * th
out['top1'] = round(float(y[np.argsort(-(s + jit))[:N // 100]].sum() / y.sum()), 3); out['top5'] = round(float(y[np.argsort(-(s + jit))[:N // 20]].sum() / y.sum()), 3)
nC = np.bincount(cell, minlength=NC); rho_c = np.bincount(cell, rho, NC) / np.maximum(nC, 1); ok = nC >= 5
out['spearman_propensity_exposure'] = round(float(spearmanr(rho_c[ok], (expo_c / np.maximum(nC, 1))[ok]).correlation), 3)
E4, rho4, phi4, th4 = components(3, *best[:4])
pr = G.sf(3, best[2] + R.sum(1), scale=1 / (best[2] + E4[:, :4].sum(1) * rho4))
np.save(f'{WORK_MAD}chronic_{size}.npy', pr > 0.8); out['chronic'] = int((pr > 0.8).sum())
print(json.dumps(out), flush=True)
with open(RESULTS + 'cell_size.jsonl', 'a') as fh: fh.write(json.dumps({'city': 'Madrid', **out}) + '\n')
