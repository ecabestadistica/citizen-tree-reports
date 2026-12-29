"""Madrid: extended grid and continuous optimization of the hyperparameters. Reuses the functions of model_madrid.py."""
import os as _os, sys as _sys, json, itertools
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
src = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'model_madrid.py')).read()
exec(src.split('# hyperparameters')[0])
from scipy.optimize import minimize
INF = 1e9
def l25(a_rho, a_phi, a_th, om):
    E, rho, phi, th = components(1, a_rho, a_phi, a_th, om); return ll(R[:, 2], E[:, 2] * rho * phi * th)
base = l25(2, 8, 0.2, 0.0); print('original LL', round(base, 1), flush=True)
res = [[*p, l25(*p)] for p in itertools.product([0.5, 1, 2, 4, 8], [8, 16, 32, 64, INF], [0.1, 0.2, 0.3, 0.5], [0.0, 0.1, 0.3])]
res.sort(key=lambda r: -r[-1]); print('best of the extended grid:', [[round(x, 3) for x in r] for r in res[:5]], flush=True)
def f(x): return -l25(np.exp(x[0]), np.exp(x[1]), np.exp(x[2]), 0.0)
o = minimize(f, [np.log(2), np.log(8), np.log(0.2)], method='Nelder-Mead', options=dict(xatol=1e-2, fatol=0.5, maxiter=300))
cont = [float(np.exp(o.x[0])), float(np.exp(o.x[1])), float(np.exp(o.x[2])), 0.0, float(-o.fun)]
print('continuous optimum with omega = 0:', [round(v, 3) for v in cont], '| gain:', round(cont[-1] - base, 1), flush=True)
json.dump(dict(ll_original=base, extended_grid_top=res[:10], continuous=cont), open(RESULTS + 'hyper_madrid.json', 'w'), indent=1, default=float)
