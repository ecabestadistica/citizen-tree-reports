"""Does the list of chronic trees of the exact Bernoulli posterior coincide with the Poisson list for a somewhat lower threshold?
Usage: CITY=madrid|ny python3 bernoulli_threshold.py (with the paths of the corresponding mode)."""
import os as _os, sys as _sys, json
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
from bernoulli import compare, jaccard
C = _os.environ['CITY']; here = _os.path.dirname(_os.path.abspath(__file__))
if C == 'madrid':
    exec(open(_os.path.join(here, 'madrid', 'model_madrid.py')).read().split('# hyperparameters')[0])
    h = [2, 8, 0.2, 0.0]; E4, rho4, _, _ = components(3, *h); Y = R[:, :4]; LAM = E4[:, :4] * rho4[:, None]; M = np.ones(len(Y), bool)
else:
    exec(open(_os.path.join(here, 'new_york', 'model_ny.py')).read().split('# 1) Hyperparameters')[0])
    h = [8, 8, 1.0, 0.6]; E5, rho5, _, _ = components(5, *h); Y = R[:, :6]; LAM = E5[:, :6] * rho5[:, None]; M = d['m2026'].astype(bool)
m_p, p_p, m_e, p_e, _ = compare(Y, LAM, h[2])
fe = (p_e > 0.8) & M
out = {'exact_0.8': int(fe.sum()), 'poisson': {}}
for c in [0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]:
    fp = (p_p > c) & M
    out['poisson'][c] = dict(n=int(fp.sum()), jaccard_with_exact=round(jaccard(fp, fe), 3), exact_inside=int((fe & fp).sum()))
# Poisson list of the same size as the exact one (the K trees with the highest Poisson probability)
K = int(fe.sum()); o = np.argsort(-np.where(M, p_p, -1))[:K]; top = np.zeros(len(M), bool); top[o] = True
out['poisson_same_size'] = dict(K=K, jaccard_with_exact=round(jaccard(top, fe), 3), equivalent_threshold=round(float(p_p[o].min()), 3))
print(json.dumps(out, indent=1)); json.dump(out, open(RESULTS + f'bernoulli_threshold_{C}.json', 'w'), indent=1)
