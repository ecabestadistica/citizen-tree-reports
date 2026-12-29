"""New York: chronic trees with the exact Bernoulli posterior and prediction of the 2025 failures with the exact posterior mean of theta.
Runs model_ny.py with the hyperparameters of the paper and replaces theta by its exact posterior mean in the prediction part.
Usage: FAILURE_TYPE=branch|whole|all SUFFIX=_bernoulli HYPER=8,8,1,0.6 python3 bernoulli_ny.py"""
import os as _os, sys as _sys, json
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from bernoulli import compare, jaccard
src = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'model_ny.py')).read()
patch = '''
_components_poisson = components
def components(t, a_rho, a_phi, a_th, om):
    E, rho, phi, th = _components_poisson(t, a_rho, a_phi, a_th, om)
    m_p, _, m_e, _, _ = compare(R[:, :t + 1], E[:, :t + 1] * rho[:, None], a_th)
    assert np.allclose(m_p, th)
    return E, rho, phi, m_e
'''
marker = '# 2) Prediction of real failures'
assert src.count(marker) == 1
exec(src.replace(marker, patch + marker))
# chronic trees with data 2020 to 2025 among the trees at risk in 2026, as in the paper
from scipy.stats import spearmanr
h = best[:4]; M26 = d['m2026']
E5, rho5, phi5, th5 = _components_poisson(5, *h)
Y = R[:, :6]; m_p, p_p, m_e, p_e, err = compare(Y, E5[:, :6] * rho5[:, None], h[2])
O = Y.sum(1); has = (O > 0) & M26
out = {'grid_check': err}
for thr in [0.8, 0.9]:
    fp, fe = (p_p > thr) & M26, (p_e > thr) & M26
    out[f'chronic_{thr}'] = dict(poisson=int(fp.sum()), exact=int(fe.sum()), both=int((fp & fe).sum()), jaccard=round(jaccard(fp, fe), 3))
fp, fe = (p_p > 0.8) & M26, (p_e > 0.8) & M26
out['years_with_report_chronic'] = dict(poisson=np.bincount(O[fp].astype(int), minlength=7).tolist(), exact=np.bincount(O[fe].astype(int), minlength=7).tolist())
out['spearman_mean_with_report'] = round(float(spearmanr(m_p[has], m_e[has]).correlation), 4)
out['spearman_p3_with_report'] = round(float(spearmanr(p_p[has], p_e[has]).correlation), 4)
print(json.dumps(out, indent=1))
json.dump(out, open(RESULTS + 'bernoulli_ny_chronic.json', 'w'), indent=1)
