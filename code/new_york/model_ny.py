"""Latent risk model with two timescales from citizen reports (Poisson-gamma empirical Bayes filter), New York.
Reports of tree i in year s:  R_is ~ Poisson( E_is * rho_c * phi_cs * theta_i )
  E_is   : expected count by group (genus x diameter class) and year
  rho_c  : persistent reporting propensity of the zone (people, active neighbors)  -> static gamma
  phi_cs : transient zone component (discount omega per year)                     -> dynamic gamma (Harvey-Fernandes)
  theta_i: chronic tree frailty                                                     -> static gamma
The three components are estimated with data up to year t and used to predict the reports and the REAL FAILURES of year t+1.

Environment variables:
  FAILURE_TYPE : all (default), branch (Limb Down and Hanging Limb) or whole (Tree Down), the failures to predict.
  HYPER        : a_rho,a_phi,a_theta,omega fixed from outside instead of the grid search.
  SUFFIX       : appended to the name of the result file."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY, RESULTS
import numpy as np, json, itertools
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import OneHotEncoder
from scipy.special import gammaln
FAILURE_TYPE = _os.environ.get('FAILURE_TYPE', 'all')
assert FAILURE_TYPE in ('all', 'branch', 'whole'), FAILURE_TYPE
d = np.load(WORK_NY + 'mats.npz'); R, F, cell, grp = d['R'], d['F'], d['cell'], d['grp']
N, T = R.shape; NC = cell.max() + 1; NG = grp.max() + 1
M24, M25 = d['m2024'], d['m2025']   # trees at risk at the start of 2024 and of 2025
print('Population:', N, '| at risk 2024:', int(M24.sum()), '| at risk 2025:', int(M25.sum()))

def expected(t):
    """E_is for s <= t+1: group rate (years <= t) scaled to the observed total of each year (t+1: mean of the last 2)."""
    br = np.bincount(grp, R[:, :t + 1].sum(1), NG) / np.maximum(np.bincount(grp, minlength=NG) * (t + 1), 1)
    base = br[grp]
    E = np.zeros((N, t + 2))
    for s in range(t + 1): E[:, s] = base * R[:, s].sum() / base.sum()
    E[:, t + 1] = base * R[:, max(0, t - 1):t + 1].sum(0).mean() / base.sum()
    return E

def components(t, a_rho, a_phi, a_th, om):
    E = expected(t)
    Oc = np.array([np.bincount(cell, R[:, s], NC) for s in range(t + 1)]).T      # NC x (t+1)
    Ec = np.array([np.bincount(cell, E[:, s], NC) for s in range(t + 1)]).T
    # zone components leaving the tree itself out, so that its own signal is not taken as the signal of the zone
    Ri, Ei = R[:, :t + 1], E[:, :t + 1]
    rho = (a_rho + Oc.sum(1)[cell] - Ri.sum(1)) / (a_rho + Ec.sum(1)[cell] - Ei.sum(1))
    w = om ** np.arange(t, -1, -1)
    phi = (a_phi + (Oc * w).sum(1)[cell] - (Ri * w).sum(1)) / (a_phi + ((Ec * w).sum(1)[cell] - (Ei * w).sum(1)) * rho)
    th = (a_th + Ri.sum(1)) / (a_th + Ei.sum(1) * rho)
    return E, rho, phi, th

def pois_ll(y, lam):
    lam = np.maximum(lam, 1e-300); return float((y * np.log(lam / lam.sum())).sum())   # conditional on the total

# 1) Hyperparameters: maximum predictive likelihood of the 2024 reports with data 2020 to 2023
best, grid_res = None, []
for a_rho, a_phi, a_th, om in itertools.product([0.5, 2, 8], [0.5, 2, 8], [0.05, 0.2, 0.5, 1.0, 2.0], [0.0, 0.3, 0.6, 0.9]):
    E, rho, phi, th = components(3, a_rho, a_phi, a_th, om)
    ll = pois_ll(R[M24, 4], (E[:, 4] * rho * phi * th)[M24])
    grid_res.append([a_rho, a_phi, a_th, om, ll])
    if best is None or ll > best[-1]: best = [a_rho, a_phi, a_th, om, ll]
if _os.environ.get('HYPER'):   # hyperparameters fixed from outside
    _h = [float(x) for x in _os.environ['HYPER'].split(',')]; E, rho, phi, th = components(3, *_h); best = [*_h, pois_ll(R[M24, 4], (E[:, 4] * rho * phi * th)[M24])]
E, *_ = components(3, 1e9, 1e9, 1e9, 0.5); ll0 = pois_ll(R[M24, 4], E[M24, 4])
print(f'Chosen hyperparameters: a_rho={best[0]}, a_phi={best[1]}, a_theta={best[2]}, omega={best[3]}')
print(f'Log likelihood of the 2024 reports: group only {ll0:.0f} | model {best[4]:.0f}')
# importance of each component for predicting reports (removing one at a time)
abl = {}
for name, args in [('without tree frailty', (best[0], best[1], 1e9, best[3])), ('without transient zone component', (best[0], 1e9, best[2], best[3])),
                   ('without persistent zone propensity', (1e9, best[1], best[2], best[3]))]:
    E, rho, phi, th = components(3, *args); abl[name] = round(pois_ll(R[M24, 4], (E[:, 4] * rho * phi * th)[M24]) - best[4])
print('Loss of log likelihood when each component is removed:', abl)

# 2) Prediction of real failures: train with t=2023 -> failures 2024, evaluate with t=2024 -> failures 2025
enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(np.c_[d['gen'], d['dbh_c']])
X0 = enc.transform(np.c_[d['gen'], d['dbh_c']])
def feats(t):
    E, rho, phi, th = components(t, *best[:4])
    lags = R[:, t - 2:t + 1]; nyr = lags.sum(1)
    zl = np.array([np.bincount(cell, R[:, s], NC) for s in range(t - 2, t + 1)]).T[cell]
    zn = np.bincount(cell, minlength=NC)[cell][:, None]
    pf = F[:, :t + 1].sum(1, keepdims=True) > 0
    return dict(
        base=X0,
        count=np.c_[X0, np.eye(4)[np.minimum(nyr, 3).astype(int)][:, 1:], pf],
        lags=np.c_[X0, lags, np.log1p(zl / zn), pf],
        model=np.c_[X0, np.log(th), np.log(rho), np.log(phi), pf],
    ), dict(lags=lags, zl=zl / zn, pf=pf, th=th, rho=rho, phi=phi)
tr, raw_tr = feats(3); te, raw_te = feats(4)
tr = {k: v[M24] for k, v in tr.items()}; raw_tr = {k: v[M24] for k, v in raw_tr.items()}
te = {k: v[M25] for k, v in te.items()}; raw_te = {k: v[M25] for k, v in raw_te.items()}
X0_tr, X0_te = X0[M24], X0[M25]
FT = F if FAILURE_TYPE == 'all' else np.load(WORK_NY + f'FT_{FAILURE_TYPE}.npy')
ytr, yte = FT[M24, 4], FT[M25, 5]   # target of the chosen type; previous failures of any type
Nte = int(M25.sum()); k1 = Nte // 100; k5 = Nte // 20
TIEBREAK = np.random.default_rng(0).random(Nte)   # trees with the same probability are ordered at random, with a fixed seed
def order(p): return np.lexsort((TIEBREAK, -p))
def evals(p):
    o = order(p); return dict(AUC=round(roc_auc_score(yte, p), 3), top1=round(yte[o[:k1]].sum() / yte.sum(), 3),
                                    top5=round(yte[o[:k5]].sum() / yte.sum(), 3), logloss=round(log_loss(yte, np.clip(p, 1e-6, 1)), 4))
res = {}
for name in ['base', 'count', 'lags', 'model']:
    m = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000, C=1.0).fit(tr[name], ytr)
    res[name] = evals(m.predict_proba(te[name])[:, 1])
    if name == 'model':
        nb = X0.shape[1]; coefs = m.coef_[0][nb:nb + 3]
        sd = np.array([np.log(raw_tr['th']).std(), np.log(raw_tr['rho']).std(), np.log(raw_tr['phi']).std()])
        res['OR_per_sd'] = dict(zip(['tree_frailty', 'zone_propensity', 'zone_transient'], np.round(np.exp(coefs * sd), 2).tolist()))
# gradient boosting with the raw variables (strong machine learning benchmark)
GEN_DBH = {'tr': np.c_[d['gen'], d['dbh_c']][M24], 'te': np.c_[d['gen'], d['dbh_c']][M25]}
def gb_X(r): return np.c_[GEN_DBH['tr' if r is raw_tr else 'te'], r['lags'], r['zl'], r['pf']]
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[0, 1], random_state=0).fit(gb_X(raw_tr), ytr)
res['boosting_raw'] = evals(gb.predict_proba(gb_X(raw_te))[:, 1])
gb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[0, 1], random_state=0).fit(
    np.c_[gb_X(raw_tr), np.log(raw_tr['th']), np.log(raw_tr['rho']), np.log(raw_tr['phi'])], ytr)
res['boosting_raw+model'] = evals(gb2.predict_proba(np.c_[gb_X(raw_te), np.log(raw_te['th']), np.log(raw_te['rho']), np.log(raw_te['phi'])])[:, 1])
for k, v in res.items(): print(f'{k:<24}', v)

# 3) Robustness to detection bias: 2025 failures detected WITHOUT a citizen report
F2 = np.load(WORK_NY + ('F2.npy' if FAILURE_TYPE == 'all' else f'F2T_{FAILURE_TYPE}.npy')); y2 = F2[M25, 5]
import statsmodels.api as sm
Z = np.c_[np.log(raw_te['th']), np.log(raw_te['rho']), np.log(raw_te['phi'])]
Zs = (Z - Z.mean(0)) / Z.std(0)
pb = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(tr['base'], ytr).predict_proba(te['base'])[:, 1]
off = np.log(pb / (1 - pb))
for lab, yy in [('all 2025 failures', yte), ('2025 failures detected without a report', y2)]:
    Xs = sm.add_constant(np.c_[off, Zs, raw_te['pf']])
    m = sm.Logit(yy, Xs).fit(disp=0)
    co = m.params[2:5]; ci = m.conf_int(0.10)[2:5]
    res['OR_' + lab] = {n: [round(float(np.exp(c)), 2), round(float(np.exp(l)), 2), round(float(np.exp(h)), 2)]
                        for n, c, (l, h) in zip(['tree_frailty', 'zone_propensity', 'zone_transient'], co, ci)}
    print('OR per standard deviation (90% CI),', lab, res['OR_' + lab])
nb = X0.shape[1]
tr['model_without_propensity'] = np.delete(tr['model'], nb + 1, axis=1); te['model_without_propensity'] = np.delete(te['model'], nb + 1, axis=1)
for name in ['base', 'count', 'model', 'model_without_propensity']:
    m = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(tr[name], ytr); p = m.predict_proba(te[name])[:, 1]; o = order(p)
    res['without_report_' + name] = dict(AUC=round(roc_auc_score(y2, p), 3), top1=round(float(y2[o[:k1]].sum() / y2.sum()), 3), top5=round(float(y2[o[:k5]].sum() / y2.sum()), 3))
    if name == 'model_without_propensity': res['all_' + name] = evals(p)
    print('Failures without a report,', name, res['without_report_' + name])
SUFFIX = _os.environ.get('SUFFIX', '')
name = 'model_ny' + ('' if (FAILURE_TYPE == 'all' and not SUFFIX) else '_' + FAILURE_TYPE) + SUFFIX
json.dump(dict(hyper=best, ablation=abl, ll_group=ll0, results=res), open(RESULTS + name + '.json', 'w'), indent=1, default=float)
