"""Madrid: out-of-sample log likelihood of the 2026 reports and chronic trees with the original and the alternative hyperparameters."""
import os as _os, sys as _sys, json
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
src = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'model_madrid.py')).read()
exec(src.split('# hyperparameters')[0])
from scipy.stats import gamma as G
out = {}; base = None
for lab, h in [('original', [2, 8, 0.2, 0.0]), ('extended grid', [2, 1e9, 0.2, 0.0]), ('continuous', [1.952, 1e9, 0.223, 0.0])]:
    E, rho, phi, th = components(2, *h); v = ll(R[:, 3], E[:, 3] * rho * phi * th)
    E4, rho4, phi4, th4 = components(3, *h); p3 = G.sf(3, h[2] + R.sum(1), scale=1 / (h[2] + E4[:, :4].sum(1) * rho4)); cr = p3 > 0.8
    if base is None: base = cr
    out[lab] = dict(ll2026=round(v, 1), chronic=int(cr.sum()), jaccard_with_original=round(float((cr & base).sum() / (cr | base).sum()), 3))
    print(lab, out[lab], flush=True)
json.dump(out, open(RESULTS + 'hyper_out_of_sample_madrid.json', 'w'), indent=1)
