"""The failures detected without a report depend on where and how often the crews inspect.
Intensity of inspections not triggered by reports in the cell of each tree, leaving the tree itself out (inspections without
ServiceRequestGlobalID per tree of the cell), in 2025 and in 2024, and block pruning closed in the cell in 2025.
(a) Odds ratios of Equation (14) on F^ind of 2025 adjusting for log(1 + intensity) and for block pruning.
(b) Odds ratios in cells without inspections without a report in 2025 and in cells of low and high intensity (median of the positive values).
The inspection of the tree itself is not adjusted for, because every F^ind comes from an inspection of that tree (it would adjust for the outcome)."""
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
t = pd.read_pickle(WORK_NY + 'trees.pkl')
a = t[t.GlobalID.isin(risk_set.population())].copy(); a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
pxy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float); a = a[pxy[0].notna().values].reset_index(drop=True)
ins = pd.read_csv(DATA_NY + 'Forestry_Inspections_20261010.csv', usecols=['ServiceRequestGlobalID', 'InspectionDate', 'TreePointGlobalID'], low_memory=False)
ins = ins[ins.ServiceRequestGlobalID.isna() & ins.TreePointGlobalID.notna()]
ins['year'] = pd.to_datetime(ins.InspectionDate, errors='coerce', format=FMT).dt.year
n_ins = {y: ins[ins.year == y].TreePointGlobalID.value_counts().reindex(a.GlobalID).fillna(0).values for y in [2024, 2025]}
w = pd.read_csv(DATA_NY + 'Forestry_Work_Orders_20261010.csv', usecols=['WOType', 'WOStatus', 'ClosedDate', 'geometry'], low_memory=False)
b = w[(w.WOType == 'Block Pruning') & (w.WOStatus == 'Closed') & w.geometry.notna()].copy()
b['year'] = pd.to_datetime(b.ClosedDate, errors='coerce', format=FMT).dt.year; b = b[b.year == 2025]
B = xy(b.geometry); B = B[~np.isnan(B).any(1)]
A = xy(a.Location); near_tree = cKDTree(A).query(B)[1]

src = open(_os.path.join(here, 'model_ny.py')).read()
exec(src.split('# 3) Robustness')[0])
import statsmodels.api as sm
assert len(a) == len(M25) == len(cell)
nc = np.bincount(cell, minlength=NC)
def dens(v): return (np.bincount(cell, v, NC)[cell] - v) / np.maximum(nc[cell] - 1, 1)   # per tree of the cell, leaving the tree out
I25, I24 = dens(n_ins[2025]), dens(n_ins[2024])
pruning = np.isin(cell, np.unique(cell[near_tree]))
F2 = np.load(WORK_NY + f'F2T_{FAILURE_TYPE}.npy'); y2 = F2[M25, 5]
Z = np.c_[np.log(raw_te['th']), np.log(raw_te['rho']), np.log(raw_te['phi'])]; Zs = (Z - Z.mean(0)) / Z.std(0)
pb = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(tr['base'], ytr).predict_proba(te['base'])[:, 1]
off = np.log(pb / (1 - pb))
def ors(keep, extra=None):
    X = np.c_[off, Zs, raw_te['pf']] if extra is None else np.c_[off, Zs, raw_te['pf'], extra]
    m = sm.Logit(y2[keep], sm.add_constant(X)[keep]).fit(disp=0, maxiter=200)
    co = m.params[2:5]; ci = m.conf_int(0.10)[2:5]
    r = dict(trees=int(keep.sum()), failures=int(y2[keep].sum()), **{n: [round(float(np.exp(c)), 2), round(float(np.exp(l)), 2), round(float(np.exp(h)), 2)]
             for n, c, (l, h) in zip(['tree_frailty', 'zone_propensity', 'zone_transient'], co, ci)})
    if extra is not None:
        r['OR_extra'] = [round(float(np.exp(x)), 3) for x in m.params[6:]]
    return r
i25, i24, pd25 = I25[M25], I24[M25], pruning[M25]
everyone = np.ones(len(y2), bool)
OUT = dict(inspections_without_report={str(y): int(v.sum()) for y, v in n_ins.items()}, cells_with_pruning_2025=int(np.unique(cell[near_tree]).size),
           trees_in_cells_with_pruning=round(float(pd25.mean()), 3), mean_intensity_2025=round(float(i25.mean()), 3),
           corr_intensity_components={n: round(float(np.corrcoef(i25, Zs[:, k])[0, 1]), 3) for k, n in enumerate(['tree_frailty', 'zone_propensity', 'zone_transient'])})
OUT['OR'] = {'all': ors(everyone),
             'adjusted_intensity_2025': ors(everyone, np.log1p(i25)),
             'adjusted_intensity_2024': ors(everyone, np.log1p(i24)),
             'adjusted_intensity_2025_and_pruning': ors(everyone, np.c_[np.log1p(i25), pd25])}
med = float(np.median(i25[i25 > 0])); grp = np.where(i25 == 0, 0, np.where(i25 <= med, 1, 2))   # no inspections, low, high
OUT['intensity_groups_2025'] = dict(median_positive=round(med, 3), share=[round(float((grp == k).mean()), 3) for k in range(3)])
for k, n in enumerate(['no_inspections_in_cell', 'low_intensity', 'high_intensity']): OUT['OR'][n] = ors(grp == k)
OUT['OR']['only_cells_with_pruning'] = ors(pd25); OUT['OR']['only_cells_without_pruning'] = ors(~pd25)
print(json.dumps(OUT, indent=1))
json.dump(OUT, open(RESULTS + f'inspection_intensity_{FAILURE_TYPE}.json', 'w'), indent=1)
