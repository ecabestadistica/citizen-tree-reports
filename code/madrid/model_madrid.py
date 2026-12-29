"""Two-timescale model applied to Madrid (reports from January to September, 2023 to 2026)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_MAD, RESULTS
import numpy as np, json, itertools, pandas as pd
from scipy.special import gammaln
from scipy.stats import spearmanr, gamma as G
d = np.load(WORK_MAD + 'mats_madrid.npz', allow_pickle=True)
R, cell, grp = d['R'], d['cell'], d['grp'].copy(); grp[grp < 0] = grp.max() + 1; N, T = R.shape; NC = cell.max() + 1; NG = grp.max() + 1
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
def ll(y, lam): lam = np.maximum(lam, 1e-300); return float((y * np.log(lam / lam.sum())).sum())   # conditional on the total
out = {}
# hyperparameters: predict 2025 with 2023 and 2024
best = None
for p in itertools.product([0.5, 2, 8], [0.5, 2, 8], [0.05, 0.2, 0.5, 1.0, 2.0], [0.0, 0.3, 0.6, 0.9]):
    E, rho, phi, th = components(1, *p); v = ll(R[:, 2], E[:, 2] * rho * phi * th)
    if best is None or v > best[-1]: best = [*p, v]
print('Hyperparameters (fit 2023-24 -> 2025):', best[:4], ' implied log sigma of tree frailty =', round(float(np.sqrt(np.log1p(1 / best[2]))), 2))
out['hyper'] = best[:4]
# evaluation: 2023 to 2025 -> 2026
E, rho, phi, th = components(2, *best[:4]); y = R[:, 3]
full = ll(y, E[:, 3] * rho * phi * th); grp_only = ll(y, E[:, 3])
abl = {}
for name, p in [('without tree frailty', (best[0], best[1], 1e9, best[3])), ('without zone transient', (best[0], 1e9, best[2], best[3])), ('without zone propensity', (1e9, best[1], best[2], best[3]))]:
    E2, r2, f2, t2 = components(2, *p); abl[name] = round(ll(y, E2[:, 3] * r2 * f2 * t2) - full)
print(f'Log likelihood of the 2026 reports: group only {grp_only:.0f} | model {full:.0f}'); print('Loss when each component is removed:', abl)
out['ll'] = dict(group=grp_only, model=full, ablation=abl)
# ability to prioritize the 2026 reports (trees)
k1, k5 = N // 100, N // 20; jit = np.random.default_rng(0).random(N) * 1e-9
cap = lambda s: [round(float(y[np.argsort(-(s + jit))[:k]].sum() / y.sum()), 3) for k in (k1, k5)]
expo_t = (d['expo'][:, :3].sum(1) / np.maximum(np.bincount(cell, minlength=NC), 1))[cell]
nyr = R[:, :3].sum(1)
caps = {'group': cap(E[:, 3]), 'group + exposure': cap(E[:, 3] * np.sqrt(expo_t + 1)), 'number of years with a report (+group)': cap(nyr + E[:, 3] * 1e-3),
        'full model': cap(E[:, 3] * rho * phi * th), 'model without zone propensity': cap(E[:, 3] * phi * th), 'tree frailty only': cap(th + E[:, 3] * 1e-6)}
print('2026 reports captured by 1% / 5% of the trees:'); [print(f'  {k:<40} {v}') for k, v in caps.items()]
out['capture'] = caps
# validation of zone propensity: does it resemble the density of reports NOT related to trees?
cdf = pd.DataFrame({'cell': cell, 'rho': rho, 'phi': phi, 'expo': expo_t}).groupby('cell').mean()
out['spearman_rho_exposure'] = round(float(spearmanr(cdf.rho, cdf.expo).correlation), 3)
out['spearman_phi_exposure'] = round(float(spearmanr(cdf.phi, cdf.expo).correlation), 3)
print('Spearman correlation between zone propensity and reports of other types:', out['spearman_rho_exposure'], '| transient:', out['spearman_phi_exposure'])
# chronic trees: posterior probability that frailty exceeds 3 times the normal level (data 2023 to 2026)
E4, rho4, phi4, th4 = components(3, *best[:4])
shape = best[2] + R.sum(1); rate = best[2] + E4[:, :4].sum(1) * rho4
p3 = G.sf(3, shape, scale=1 / rate)
names = d['dnames']; dist = names[d['district']]
for thr in [0.5, 0.8, 0.9]:
    print(f'Trees with P(frailty > 3x) > {thr}: {(p3 > thr).sum()}')
flag = p3 > 0.8
tab = pd.DataFrame({'district': dist, 'flag': flag}).groupby('district').agg(trees=('flag', 'size'), chronic=('flag', 'sum'))
tab['per_1000'] = (tab.chronic / tab.trees * 1000).round(2)
print(tab.sort_values('per_1000', ascending=False).to_string())
out['chronic_total'] = int(flag.sum()); out['chronic_by_district'] = tab.reset_index().to_dict('records')
lst = pd.DataFrame({'ASSETNUM': d['assetnum'], 'district': dist, 'species': d['species'], 'height_m': d['height'], 'X': d['X'], 'Y': d['Y'],
                    'years_with_report_2023_2026': R.sum(1).astype(int), 'estimated_frailty': np.round(th4, 2), 'prob_frailty_above_3x': np.round(p3, 3)})
lst[flag].sort_values('prob_frailty_above_3x', ascending=False, kind='stable').to_csv(RESULTS + 'madrid_chronic_trees.csv', index=False)
json.dump(out, open(RESULTS + 'model_madrid.json', 'w'), indent=1, default=float)
