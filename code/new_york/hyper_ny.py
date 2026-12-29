"""New York: extended grid, continuous optimization of the hyperparameters and out-of-sample ablation.
Reuses the functions of model_ny.py (everything before the selection of hyperparameters)."""
import os as _os, sys as _sys, time, json, itertools
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
src = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'model_ny.py')).read()
exec(src.split('# 1) Hyperparameters')[0])
from scipy.optimize import minimize
def ll24(a_rho, a_phi, a_th, om):
    E, rho, phi, th = components(3, a_rho, a_phi, a_th, om); return pois_ll(R[M24, 4], (E[:, 4] * rho * phi * th)[M24])
t0 = time.time(); base = ll24(8, 8, 1.0, 0.6); print('one evaluation:', round(time.time() - t0, 1), 's | original LL', round(base, 1), flush=True)
INF = 1e9
res = []
for a_rho, a_phi, a_th, om in itertools.product([8, 16, 32, 64, INF], [8, 16, 32, 64, INF], [0.5, 1.0, 2.0], [0.3, 0.6, 0.9, 1.0]):
    res.append([a_rho, a_phi, a_th, om, ll24(a_rho, a_phi, a_th, om)])
res.sort(key=lambda r: -r[-1]); print('best of the extended grid:', [[round(x, 3) for x in r] for r in res[:5]], flush=True)
# continuous optimization over log a and logit omega, starting from the original optimum
def f(x): return -ll24(np.exp(x[0]), np.exp(x[1]), np.exp(x[2]), 1 / (1 + np.exp(-x[3])))
o = minimize(f, [np.log(8), np.log(8), 0.0, np.log(0.6 / 0.4)], method='Nelder-Mead', options=dict(xatol=1e-2, fatol=0.5, maxiter=300))
cont = [float(np.exp(o.x[0])), float(np.exp(o.x[1])), float(np.exp(o.x[2])), float(1 / (1 + np.exp(-o.x[3]))), float(-o.fun)]
print('continuous optimum:', [round(v, 3) for v in cont], '| gain over the original grid:', round(cont[-1] - base, 1), flush=True)
# out-of-sample ablation: with the chosen hyperparameters (original grid), data up to 2024 and the 2025 reports
def ll25(a_rho, a_phi, a_th, om):
    E, rho, phi, th = components(4, a_rho, a_phi, a_th, om); return pois_ll(R[M25, 5], (E[:, 5] * rho * phi * th)[M25])
h = [8, 8, 1.0, 0.6]; full = ll25(*h)
E, *_ = components(4, INF, INF, INF, 0.6); g = pois_ll(R[M25, 5], E[M25, 5])
abl25 = {'model versus group only': round(full - g), 'without frailty': round(ll25(h[0], h[1], INF, h[3]) - full),
         'without propensity': round(ll25(INF, h[1], h[2], h[3]) - full), 'without transient': round(ll25(h[0], INF, h[2], h[3]) - full)}
print('ablation in 2025 (out of sample):', abl25, flush=True)
json.dump(dict(ll_original=base, extended_grid_top=res[:10], continuous=cont, ablation_2025=abl25), open(RESULTS + 'hyper_ny.json', 'w'), indent=1, default=float)
