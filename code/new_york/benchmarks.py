"""Additional benchmarks for Table 4 and uncertainty of the differences.
1) Random forest with the same raw variables as gradient boosting, and hierarchical logistic regression with a random zone
   effect (Laplace approximation, cells of 100 m) on the report history variables of the tree ('lags' model plus a random cell intercept).
2) For every model of Table 4, PR-AUC (average precision), Brier score and calibration (intercept and slope), and differences
   from the proposed model in AUC, capture in the top 1% and 5% and log loss, with 90% intervals from a Poisson bootstrap by tree
   (1,000 replicates, the same for all models, that is, paired).
Usage (mode act): RISK_SET=act TREES_DATA=... TREES_WORK=.../work/act TREES_RESULTS=.../results/act FAILURE_TYPE=branch|whole HYPER=8,8,1,0.6 python3 benchmarks.py"""
import os as _os, sys as _sys, json, time
here = _os.path.dirname(_os.path.abspath(__file__))
src = open(_os.path.join(here, 'model_ny.py')).read()
exec(src.split('# 3) Robustness')[0])
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
import statsmodels.api as sm

P = {}
lr = lambda: LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000, C=1.0)
for name in ['base', 'count', 'lags', 'model']:
    P[name] = lr().fit(tr[name], ytr).predict_proba(te[name])[:, 1]
    assert evals(P[name]) == res[name], (name, evals(P[name]), res[name])   # reproduces Table 4
P['boosting_raw'] = gb.predict_proba(gb_X(raw_te))[:, 1]
assert evals(P['boosting_raw']) == res['boosting_raw']

# ---------- random forest: same variables as gradient boosting, with the genus one-hot encoded; minimum leaf size
# chosen on 20% of the training trees held out (without looking at 2025)
def rf_X(r, X0s): return np.c_[X0s, r['lags'], r['zl'], r['pf']]
Xtr_rf, Xte_rf = rf_X(raw_tr, X0_tr), rf_X(raw_te, X0_te)
rng = np.random.default_rng(1); val = rng.random(len(ytr)) < 0.2
sel = {}
for leaf in [20, 100, 500]:
    t0 = time.time()
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, max_features='sqrt', n_jobs=-1, random_state=0).fit(Xtr_rf[~val], ytr[~val])
    pv = m.predict_proba(Xtr_rf[val])[:, 1]; sel[leaf] = log_loss(ytr[val], np.clip(pv, 1e-6, 1 - 1e-6))
    print('RF leaf', leaf, round(sel[leaf], 5), round(time.time() - t0), 's', flush=True)
leaf = min(sel, key=sel.get)
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=leaf, max_features='sqrt', n_jobs=-1, random_state=0).fit(Xtr_rf, ytr)
P['random_forest'] = rf.predict_proba(Xte_rf)[:, 1]
print('RF', leaf, evals(P['random_forest']), flush=True)

# ---------- hierarchical logistic regression with a random cell intercept, Laplace approximation as glmer(nAGQ = 1):
# for each sigma the penalized likelihood is maximized jointly in the fixed effects and the cell effects, and sigma is chosen
# by maximizing the approximate marginal likelihood (the cell effects are independent of each other given beta).
from scipy.optimize import minimize
from scipy.special import expit
cel_tr, cel_te = cell[M24], cell[M25]
Xf_tr = sm.add_constant(tr['lags']); Xf_te = sm.add_constant(te['lags'])
keep = Xf_tr.std(0) > 0; keep[0] = True
Xf_tr, Xf_te = Xf_tr[:, keep], Xf_te[:, keep]; pf_ = Xf_tr.shape[1]
beta0 = sm.Logit(ytr, Xf_tr).fit(disp=0, method='newton', maxiter=100).params
def fit_glmm(sig, start):
    def f(th):
        b, u = th[:pf_], th[pf_:]; eta = Xf_tr @ b + u[cel_tr]; mu = expit(eta)
        ll = (ytr * eta - np.logaddexp(0, eta)).sum() - (u ** 2).sum() / (2 * sig ** 2)
        r = ytr - mu
        g = np.r_[Xf_tr.T @ r, np.bincount(cel_tr, r, NC) - u / sig ** 2]
        return -ll, -g
    o = minimize(f, start, jac=True, method='L-BFGS-B', options=dict(maxiter=3000, maxfun=6000, ftol=1e-12, gtol=1e-6))
    b, u = o.x[:pf_], o.x[pf_:]; mu = expit(Xf_tr @ b + u[cel_tr])
    Hc = np.bincount(cel_tr, mu * (1 - mu), NC) + 1 / sig ** 2
    lap = -o.fun - NC * np.log(sig) - 0.5 * np.log(Hc).sum()   # constants omitted
    return lap, o.x, o
t0 = time.time(); start = np.r_[beta0, np.zeros(NC)]; GL = {}
for sig in [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5]:
    lap, x, o = fit_glmm(sig, start); GL[sig] = (lap, x); start = x
    print('GLMM sigma', sig, 'Laplace', round(lap, 1), 'conv', o.success, o.nit, round(time.time() - t0), 's', flush=True)
sd_c = max(GL, key=lambda k: GL[k][0]); x = GL[sd_c][1]
P['glmm_zone'] = expit(Xf_te @ x[:pf_] + x[pf_:][cel_te])
print('GLMM cell sd', sd_c, evals(P['glmm_zone']), flush=True)
GLMM_LAPLACE = {str(k): float(v[0]) for k, v in GL.items()}

# ---------- point metrics
def calib(p):
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    s = sm.Logit(yte, sm.add_constant(lp)).fit(disp=0)
    i = sm.GLM(yte, np.ones((len(yte), 1)), family=sm.families.Binomial(), offset=lp).fit()
    return dict(intercept=round(float(i.params[0]), 3), slope=round(float(s.params[1]), 3),
                slope_ci90=[round(float(x), 3) for x in s.conf_int(0.10)[1]])
OUT = dict(type=FAILURE_TYPE, rf_leaf=int(leaf), rf_selection={str(k): v for k, v in sel.items()}, glmm_sd_cell=sd_c, glmm_laplace=GLMM_LAPLACE, metrics={}, differences={}, reliability={})
for k, p in P.items():
    OUT['metrics'][k] = dict(**evals(p), PR_AUC=round(float(average_precision_score(yte, p)), 4), Brier=round(float(brier_score_loss(yte, p)), 5),
                             prevalence=round(float(yte.mean()), 5), **calib(p))
    q = np.quantile(p, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, p, 'right') - 1, 0, 9)
    OUT['reliability'][k] = dict(predicted=np.bincount(b, p, 10).tolist(), observed=np.bincount(b, yte, 10).tolist(), n=np.bincount(b, minlength=10).tolist())
    print(k, OUT['metrics'][k], flush=True)

# ---------- paired Poisson bootstrap by tree
ORD = {k: order(p) for k, p in P.items()}
UNQ = {k: np.unique(p, return_inverse=True) for k, p in P.items()}
LL = {k: -(yte * np.log(np.clip(p, 1e-6, 1)) + (1 - yte) * np.log(np.clip(1 - p, 1e-6, 1))) for k, p in P.items()}
def w_auc(k, w):
    u, inv = UNQ[k]; wp = np.bincount(inv, w * yte, len(u)); wn = np.bincount(inv, w * (1 - yte), len(u))
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))
def w_cap(k, w, frac):
    o = ORD[k]; cw = np.cumsum(w[o]); top = cw <= frac * cw[-1]
    return float((w[o] * yte[o])[top].sum() / (w * yte).sum())
def stats(k, w): return np.array([w_auc(k, w), w_cap(k, w, 0.01), w_cap(k, w, 0.05), float((w * LL[k]).sum() / w.sum())])
B = 1000; br = np.random.default_rng(2026)
boot = {k: np.zeros((B, 4)) for k in P}
t0 = time.time()
for b in range(B):
    w = br.poisson(1.0, len(yte)).astype(float)
    for k in P: boot[k][b] = stats(k, w)
    if b % 100 == 0: print('bootstrap', b, round(time.time() - t0), 's', flush=True)
full = {k: stats(k, np.ones(len(yte))) for k in P}
for k in P:
    if k == 'model': continue
    d = boot['model'] - boot[k]; d0 = full['model'] - full[k]
    OUT['differences'][k] = {m: dict(diff=round(float(d0[j]), 4), ci90=[round(float(np.quantile(d[:, j], 0.05)), 4), round(float(np.quantile(d[:, j], 0.95)), 4)])
                             for j, m in enumerate(['AUC', 'top1', 'top5', 'logloss'])}
    print('model -', k, OUT['differences'][k], flush=True)
OUT['ci90_by_model'] = {k: {m: [round(float(np.quantile(boot[k][:, j], 0.05)), 4), round(float(np.quantile(boot[k][:, j], 0.95)), 4)]
                            for j, m in enumerate(['AUC', 'top1', 'top5', 'logloss'])} for k in P}
json.dump(OUT, open(RESULTS + f'benchmarks_{FAILURE_TYPE}.json', 'w'), indent=1, default=float)
print('END', FAILURE_TYPE)
