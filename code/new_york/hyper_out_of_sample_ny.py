"""New York: out-of-sample log likelihood of the 2025 reports and chronic trees with the original and the alternative hyperparameters."""
import os as _os, sys as _sys, json
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
src = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'model_ny.py')).read()
exec(src.split('# 1) Hyperparameters')[0])
from scipy.stats import gamma as G
M26 = d['m2026']; out = {}; base = None
for lab, h in [('original', [8, 8, 1.0, 0.6]), ('extended grid', [8, 32, 1.0, 0.9]), ('continuous', [4.293, 1e9, 0.889, 0.0])]:
    E, rho, phi, th = components(4, *h); v = pois_ll(R[M25, 5], (E[:, 5] * rho * phi * th)[M25])
    E5, rho5, phi5, th5 = components(5, *h); p3 = G.sf(3, h[2] + R.sum(1), scale=1 / (h[2] + E5[:, :6].sum(1) * rho5)); cr = (p3 > 0.8) & M26
    if base is None: base = cr
    out[lab] = dict(ll2025=round(v, 1), chronic=int(cr.sum()), jaccard_with_original=round(float((cr & base).sum() / (cr | base).sum()), 3))
    print(lab, out[lab], flush=True)
json.dump(out, open(RESULTS + 'hyper_out_of_sample_ny.json', 'w'), indent=1)
