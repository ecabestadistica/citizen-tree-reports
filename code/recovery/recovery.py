"""Recovery study with simulated data.
Reports are generated with known components on the real geometry of Madrid (trees, species x height groups, cells of 100 m)
and the study checks whether the estimator recovers the tree frailty, the zone propensity, the transient component,
the spread of frailty (sigma) and the chronic trees. Failures and their detection (by citizens or by the services) are also
simulated, to check that the 'independent detection' test separates risk from reporting propensity."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_MAD, RESULTS
import numpy as np, json, itertools, sys
from scipy.stats import spearmanr, gamma as G
import statsmodels.api as sm
d = np.load(WORK_MAD + 'mats_madrid.npz', allow_pickle=True)
cell = d['cell']; grp = d['grp'].copy(); grp[grp < 0] = grp.max() + 1
N = len(cell); NC = cell.max() + 1; NG = grp.max() + 1
Rreal = d['R']
base_g = np.bincount(grp, Rreal.sum(1), NG) / np.bincount(grp, minlength=NG) / Rreal.shape[1]
BASE = base_g[grp] / base_g[grp].mean(); BASE = np.maximum(BASE, 0.1)   # real heterogeneity by species and height (with a floor)

def simulate(seed, T=6, rate=0.02, s_th=1.3, s_rho=0.6, s_phi=0.4, ar=0.6, rho_risk=0.0):
    rng = np.random.default_rng(seed)
    lth = rng.normal(-s_th**2 / 2, s_th, N)
    lrho = rng.normal(-s_rho**2 / 2, s_rho, NC)
    lphi = np.zeros((NC, T)); lphi[:, 0] = rng.normal(0, s_phi, NC)
    for s in range(1, T): lphi[:, s] = ar * lphi[:, s - 1] + np.sqrt(1 - ar**2) * rng.normal(0, s_phi, NC)
    lphi -= s_phi**2 / 2
    E = rate * BASE
    lam = E[:, None] * np.exp(lrho[cell])[:, None] * np.exp(lphi[cell]) * np.exp(lth)[:, None]
    R = (rng.poisson(lam) > 0).astype(np.float32)
    # failures of the next year: risk = tree x transient (and, in the null scenario, also zone propensity)
    risk = 0.006 * BASE * np.exp(lth) * np.exp(ar * lphi[cell, -1]) * np.exp(rho_risk * lrho[cell])
    fail = rng.random(N) < np.minimum(risk / risk.mean() * 0.0065, 0.5)
    p_cit = 1 - np.exp(-1.9 * np.exp(lrho[cell]))       # citizen detection is higher where more is reported (mean about 85%)
    cit = fail & (rng.random(N) < p_cit)
    indep = fail & ~cit & (rng.random(N) < 0.6)          # the services find part of the failures not reported
    return R, dict(lth=lth, lrho=lrho, lphi_last=lphi[:, -1]), fail | indep & False, cit, indep

def expected(R, t):
    br = np.bincount(grp, R[:, :t + 1].sum(1), NG) / np.maximum(np.bincount(grp, minlength=NG) * (t + 1), 1)
    base = br[grp]; E = np.zeros((N, t + 2))
    for s in range(t + 1): E[:, s] = base * R[:, s].sum() / base.sum()
    E[:, t + 1] = base * R[:, t].sum() / base.sum()
    return E

def components(R, t, a_rho, a_phi, a_th, om):
    E = expected(R, t); Ri, Ei = R[:, :t + 1], E[:, :t + 1]
    Oc = np.array([np.bincount(cell, Ri[:, s], NC) for s in range(t + 1)]).T; Ec = np.array([np.bincount(cell, Ei[:, s], NC) for s in range(t + 1)]).T
    rho = (a_rho + Oc.sum(1)[cell] - Ri.sum(1)) / (a_rho + Ec.sum(1)[cell] - Ei.sum(1))
    w = om ** np.arange(t, -1, -1)
    phi = (a_phi + (Oc * w).sum(1)[cell] - (Ri * w).sum(1)) / (a_phi + ((Ec * w).sum(1)[cell] - (Ei * w).sum(1)) * rho)
    th = (a_th + Ri.sum(1)) / (a_th + Ei.sum(1) * rho)
    return E, rho, phi, th

def ll(y, lam):
    lam = np.maximum(lam, 1e-300); return float((y * np.log(lam / lam.sum())).sum())   # conditional on the total

def run(seed, **kw):
    T = kw.get('T', 6)
    R, tru, _, cit, indep = simulate(seed, **kw)
    best = None
    for p in itertools.product([0.5, 2, 8], [0.5, 2, 8], [0.05, 0.2, 0.5, 1.0, 2.0], [0.0, 0.3, 0.6, 0.9]):
        E, rho, phi, th = components(R, T - 3, *p); v = ll(R[:, T - 2], E[:, T - 2] * rho * phi * th)
        if best is None or v > best[-1]: best = [*p, v]
    E, rho, phi, th = components(R, T - 1, *best[:4])
    has = R.sum(1) > 0
    # propensity: compared at cell level (mean of the leave-one-out estimates)
    nC = np.bincount(cell, minlength=NC); okc = nC >= 10
    rho_c = np.bincount(cell, rho, NC) / np.maximum(nC, 1); phi_c = np.bincount(cell, phi, NC) / np.maximum(nC, 1)
    out = dict(
        sigma_theta_true=kw.get('s_th', 1.3), sigma_theta_estimated=round(float(np.sqrt(np.log1p(1 / best[2]))), 2),
        omega=best[3], hyper=best[:4],
        corr_frailty_all=round(spearmanr(th, tru['lth']).correlation, 3),
        corr_frailty_with_report=round(spearmanr(th[has], tru['lth'][has]).correlation, 3),
        corr_zone_propensity=round(spearmanr(np.log(rho_c[okc]), tru['lrho'][okc]).correlation, 3),
        corr_zone_transient=round(spearmanr(np.log(phi_c[okc]), tru['lphi_last'][okc]).correlation, 3),
        corr_cross_frailty_vs_propensity=round(spearmanr(np.log(th), tru['lrho'][cell]).correlation, 3),
    )
    # chronic trees: P(theta > 3) > 0.8 against the truth
    shape = best[2] + R.sum(1); rate_ = best[2] + E[:, :T].sum(1) * rho
    flag = G.sf(3, shape, scale=1 / rate_) > 0.8
    truly = np.exp(tru['lth']) > 3
    out['chronic_flagged'] = int(flag.sum())
    out['precision_chronic'] = round(float(truly[flag].mean()), 3) if flag.any() else None
    out['precision_random'] = round(float(truly.mean()), 3)
    # independent detection test
    Z = np.c_[np.log(th), np.log(rho), np.log(phi)]; Z = (Z - Z.mean(0)) / Z.std(0)
    off = np.log(BASE)
    for lab, y in [('OR_all_detected', (cit | indep).astype(float)), ('OR_detected_without_report', indep.astype(float))]:
        m = sm.Logit(y, sm.add_constant(np.c_[off, Z])).fit(disp=0)
        ci = m.conf_int(0.10)
        out[lab] = {n: [round(float(np.exp(m.params[k])), 2), round(float(np.exp(ci[k][0])), 2), round(float(np.exp(ci[k][1])), 2)]
                    for n, k in zip(['frailty', 'propensity', 'transient'], [2, 3, 4])}
    return out

if __name__ == '__main__':
    scen = {
        'base (6 years, 0.02 reports/tree/year, sigma 1.3)': dict(),
        'only 4 years (as Madrid)': dict(T=4),
        'lower frailty (sigma 0.8)': dict(s_th=0.8),
        'fewer reports (0.01)': dict(rate=0.01),
        'NULL: zone propensity is also risk': dict(rho_risk=1.0),
    }
    res = {}
    for name, kw in scen.items():
        seeds = range(3) if name.startswith('base') else range(2)
        res[name] = [run(s, **kw) for s in seeds]
        print('###', name, flush=True)
        for r in res[name]: print('   ', r, flush=True)
        json.dump(res, open(RESULTS + 'recovery.json', 'w'), indent=1, default=float)
