"""Madrid: chronic trees, ranking and capture of the 2026 reports with the exact Bernoulli posterior compared with the Poisson posterior."""
import os as _os, sys as _sys, json
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
src = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'model_madrid.py')).read()
exec(src.split('# hyperparameters')[0])
from scipy.stats import spearmanr
from bernoulli import compare, jaccard
h = [2, 8, 0.2, 0.0]; out = {'hyper': h}
# 1) chronic trees with 2023 to 2026, as in the paper
E4, rho4, phi4, th4 = components(3, *h)
Y = R[:, :4]; LAM = E4[:, :4] * rho4[:, None]
m_p, p_p, m_e, p_e, err = compare(Y, LAM, h[2]); out['grid_check'] = err
assert np.allclose(m_p, th4)
O = Y.sum(1); has = O > 0
for thr in [0.8, 0.9]:
    fp, fe = p_p > thr, p_e > thr
    out[f'chronic_{thr}'] = dict(poisson=int(fp.sum()), exact=int(fe.sum()), both=int((fp & fe).sum()), jaccard=round(jaccard(fp, fe), 3))
out['spearman_mean_with_report'] = round(float(spearmanr(m_p[has], m_e[has]).correlation), 4)
out['spearman_p3_with_report'] = round(float(spearmanr(p_p[has], p_e[has]).correlation), 4)
fp, fe = p_p > 0.8, p_e > 0.8
out['years_with_report_chronic'] = dict(poisson=np.bincount(O[fp].astype(int), minlength=5).tolist(), exact=np.bincount(O[fe].astype(int), minlength=5).tolist())
# 2) capture of the 2026 reports with data 2023 to 2025
E, rho, phi, th = components(2, *h); y = R[:, 3]
m_p2, _, m_e2, _, _ = compare(R[:, :3], E[:, :3] * rho[:, None], h[2])
k1, k5 = N // 100, N // 20; jit = np.random.default_rng(0).random(N) * 1e-9
cap = lambda s: [round(float(y[np.argsort(-(s + jit))[:k]].sum() / y.sum()), 3) for k in (k1, k5)]
out['capture_2026'] = dict(poisson=cap(E[:, 3] * rho * phi * m_p2), exact=cap(E[:, 3] * rho * phi * m_e2))
out['ll_2026'] = dict(poisson=round(ll(y, E[:, 3] * rho * phi * m_p2), 1), exact=round(ll(y, E[:, 3] * rho * phi * m_e2), 1))
print(json.dumps(out, indent=1))
json.dump(out, open(RESULTS + 'bernoulli_madrid.json', 'w'), indent=1)
