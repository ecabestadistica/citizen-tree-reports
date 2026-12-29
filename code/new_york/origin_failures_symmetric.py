"""Origin of the failures detected without a report, symmetric version. Excluding only the FAILURES close to a report visit,
and not the trees without a failure that are equally close, selects on the outcome and biases the odds ratios. Here the criterion
is applied to all the trees at risk in 2025:
  V_i = number of inspections triggered by a report in 2025 within R meters of the tree (the tree itself included).
(a) Share of trees with V_i > 0 (how much of NYC is "close to a report visit"?).
(b) Odds ratios of Equation (14) on F^ind of 2025 only in the trees with V_i = 0.
(c) Odds ratios adjusting for log(1 + V_i) and for a report visit to the tree itself in 2025.
(d) The same counting only the visits to OTHER trees, because a visit to the tree itself in 2025 is a report about that tree, which frailty predicts."""
import os as _os, sys as _sys, json
here = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _os.path.dirname(here))
from paths import WORK_NY, DATA_NY, RESULTS
import risk_set
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
FMT = '%m/%d/%Y %I:%M:%S %p'
def xy(s):
    p = s.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
    return np.c_[p[0].values * np.cos(np.radians(40.7)) * 111320, p[1].values * 110540]
ins = pd.read_csv(DATA_NY + 'Forestry_Inspections_20261010.csv', usecols=['ServiceRequestGlobalID', 'InspectionDate', 'Location', 'TreePointGlobalID'], low_memory=False)
ins = ins[ins.ServiceRequestGlobalID.notna() & ins.Location.notna()]
ins['year'] = pd.to_datetime(ins.InspectionDate, errors='coerce', format=FMT).dt.year
v25 = ins[ins.year == 2025].reset_index(drop=True); Q = xy(v25.Location); Q = Q[~np.isnan(Q).any(1)]
t = pd.read_pickle(WORK_NY + 'trees.pkl')
a = t[t.GlobalID.isin(risk_set.population())].copy(); a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
pxy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float); a = a[pxy[0].notna().values].reset_index(drop=True)
A = xy(a.Location); KQ = cKDTree(Q)
V = {R: KQ.query_ball_point(A, R, return_length=True) for R in [50, 100, 200]}
own = a.GlobalID.isin(v25.TreePointGlobalID).values
n_own = v25.TreePointGlobalID.value_counts().reindex(a.GlobalID).fillna(0).values   # report visits to the tree itself in 2025

src = open(_os.path.join(here, 'model_ny.py')).read()
exec(src.split('# 3) Robustness')[0])
import statsmodels.api as sm
assert len(a) == len(M25)
F2 = np.load(WORK_NY + f'F2T_{FAILURE_TYPE}.npy'); y2 = F2[M25, 5]
Z = np.c_[np.log(raw_te['th']), np.log(raw_te['rho']), np.log(raw_te['phi'])]; Zs = (Z - Z.mean(0)) / Z.std(0)
pb = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(tr['base'], ytr).predict_proba(te['base'])[:, 1]
off = np.log(pb / (1 - pb))
def ors(keep, extra=None):
    X = np.c_[off, Zs, raw_te['pf']] if extra is None else np.c_[off, Zs, raw_te['pf'], extra]
    m = sm.Logit(y2[keep], sm.add_constant(X)[keep]).fit(disp=0, maxiter=200)
    co = m.params[2:5]; ci = m.conf_int(0.10)[2:5]
    return dict(trees=int(keep.sum()), failures=int(y2[keep].sum()), **{n: [round(float(np.exp(c)), 2), round(float(np.exp(l)), 2), round(float(np.exp(h)), 2)]
                for n, c, (l, h) in zip(['tree_frailty', 'zone_propensity', 'zone_transient'], co, ci)})
OUT = {'report_visits_2025': int(len(Q))}
OUT['trees_near'] = {R: round(float((v[M25] > 0).mean()), 3) for R, v in V.items()}
OUT['failures_near'] = {R: round(float((v[M25][y2 > 0] > 0).mean()), 3) for R, v in V.items()}
OUT['OR'] = {'all': ors(np.ones(len(y2), bool))}
for R, v in V.items():
    OUT['OR'][f'only_no_visit_{R}m'] = ors(v[M25] == 0)
    OUT['OR'][f'adjusted_visits_{R}m'] = ors(np.ones(len(y2), bool), np.c_[np.log1p(v[M25]), own[M25]])
OUT['OR']['no_visit_to_own_tree'] = ors(~own[M25])
for R, v in V.items():
    nbr = np.maximum(v - n_own, 0)[M25]   # visits to other trees only
    OUT['OR'][f'adjusted_neighbors_{R}m'] = ors(np.ones(len(y2), bool), np.log1p(nbr))
    OUT['OR'][f'only_no_neighbor_visit_{R}m'] = ors(nbr == 0)
print(json.dumps(OUT, indent=1))
json.dump(OUT, open(RESULTS + f'origin_failures_symmetric_{FAILURE_TYPE}.json', 'w'), indent=1)
