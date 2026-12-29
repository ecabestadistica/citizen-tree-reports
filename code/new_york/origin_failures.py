"""Origin of the failures detected without a report (F^ind) and new estimate of Equation (14) excluding those close to report visits.
1) Classifies each F^ind of 2024 and 2025 by the linked inspection (Level 1, 2 or 3), closeness to a visit triggered by a report
   (inspection with ServiceRequestGlobalID within R meters and the D days before the failure, same day included) and closeness to a
   closed block pruning (Block Pruning within 100 m and 30 days before or after).
2) Repeats the odds ratios of Equation (14) on the F^ind of 2025, removing the trees whose 2025 F^ind is close to a report visit.
Usage (mode act): RISK_SET=act TREES_DATA=... TREES_WORK=... TREES_RESULTS=... FAILURE_TYPE=all HYPER=8,8,1,0.6 python3 origin_failures.py"""
import os as _os, sys as _sys, json
here = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _os.path.dirname(here))
from paths import WORK_NY, DATA_NY, RESULTS
import risk_set
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

FMT = '%m/%d/%Y %I:%M:%S %p'
def xy(s):
    p = s.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
    return np.c_[p[0].values * np.cos(np.radians(40.7)) * 111320, p[1].values * 110540]   # approximate meters in NYC

# ---------- failures without a report
i = pd.read_pickle(WORK_NY + 'insp.pkl'); fw = pd.read_pickle(WORK_NY + 'failure_wo.pkl')
link = i[['GlobalID', 'TreePointGlobalID', 'ServiceRequestGlobalID', 'InspectionType']].rename(columns={'GlobalID': 'InspectionGlobalID', 'TreePointGlobalID': 'tid'})
fw = fw[fw.WOStatus != 'Cancel'].copy(); fw['date'] = pd.to_datetime(fw.CreatedDate, errors='coerce', format=FMT); fw['year'] = fw.date.dt.year
fw = fw.merge(link, on='InspectionGlobalID')
f = fw[fw.ServiceRequestGlobalID.isna() & fw.year.isin([2024, 2025]) & fw.geometry.notna()].reset_index(drop=True)
P = xy(f.geometry); ok = ~np.isnan(P).any(1); f, P = f[ok].reset_index(drop=True), P[ok]
print('F^ind 2024-2025 with a location:', len(f), f.year.value_counts().to_dict(), flush=True)

# ---------- visits triggered by a report
ins = pd.read_csv(DATA_NY + 'Forestry_Inspections_20261010.csv', usecols=['ServiceRequestGlobalID', 'InspectionDate', 'Location'], low_memory=False)
ins = ins[ins.ServiceRequestGlobalID.notna() & ins.Location.notna()]
ins['date'] = pd.to_datetime(ins.InspectionDate, errors='coerce', format=FMT); ins = ins[ins.date.notna()].reset_index(drop=True)
Q = xy(ins.Location); ok = ~np.isnan(Q).any(1); ins, Q = ins[ok].reset_index(drop=True), Q[ok]
KQ = cKDTree(Q); fq = ins.date.values
def near_report(R, D):
    out = np.zeros(len(f), bool)
    for k, idx in enumerate(KQ.query_ball_point(P, R)):
        if idx:
            dt = (f.date.values[k] - fq[idx]) / np.timedelta64(1, 'D')
            out[k] = ((dt >= 0) & (dt <= D)).any()
    return out

# ---------- closed block pruning
w = pd.read_csv(DATA_NY + 'Forestry_Work_Orders_20261010.csv', usecols=['WOType', 'WOStatus', 'ClosedDate', 'geometry'], low_memory=False)
b = w[(w.WOType == 'Block Pruning') & (w.WOStatus == 'Closed') & w.geometry.notna()].copy()
b['date'] = pd.to_datetime(b.ClosedDate, errors='coerce', format=FMT); b = b[b.date.notna()].reset_index(drop=True)
B = xy(b.geometry); ok = ~np.isnan(B).any(1); b, B = b[ok].reset_index(drop=True), B[ok]
KB = cKDTree(B); fb = b.date.values
pruning = np.zeros(len(f), bool)
for k, idx in enumerate(KB.query_ball_point(P, 100)):
    if idx:
        pruning[k] = (np.abs((f.date.values[k] - fb[idx]) / np.timedelta64(1, 'D')) <= 30).any()

cases = {'12m_100m': (100, 365), '6m_50m': (50, 182), '12m_200m': (200, 365), '1m_100m': (100, 30)}
near = {k: near_report(*v) for k, v in cases.items()}
f['near_report'] = near['12m_100m']; f['pruning'] = pruning
f['origin'] = np.where(f.near_report, 'near a report visit', np.where(f.pruning, 'block pruning', 'unrelated inspection'))
RES = {'n': f.year.value_counts().to_dict(),
       'inspection_type': pd.crosstab(f.InspectionType, f.year).to_dict(),
       'origin': pd.crosstab(f.origin, f.year).to_dict(),
       'near_report_by_window': {k: {int(y): int(v[(f.year == y).values].sum()) for y in [2024, 2025]} for k, v in near.items()},
       'near_report_same_tree': int((f.tid.isin(i[i.ServiceRequestGlobalID.notna()].TreePointGlobalID)).sum())}
print(json.dumps(RES, indent=1, default=str), flush=True)

# ---------- trees to exclude (order of mats.npz, as in prep_by_type.py)
t = pd.read_pickle(WORK_NY + 'trees.pkl')
a = t[t.GlobalID.isin(risk_set.population())].copy(); a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
pxy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float); a = a[pxy[0].notna().values].reset_index(drop=True)
f25 = f[f.year == 2025]
def excl(mask): return a.GlobalID.isin(f25.tid[mask[(f.year == 2025).values]]).values
EXCL = {f'near_{k}': excl(v) for k, v in near.items()}
EXCL['near_or_pruning'] = excl(near['12m_100m'] | pruning)

# ---------- Equation (14) with the exclusions
src = open(_os.path.join(here, 'model_ny.py')).read()
exec(src.split('# 3) Robustness')[0])
import statsmodels.api as sm
F2 = np.load(WORK_NY + f'F2T_{FAILURE_TYPE}.npy'); y2 = F2[M25, 5]
Z = np.c_[np.log(raw_te['th']), np.log(raw_te['rho']), np.log(raw_te['phi'])]; Zs = (Z - Z.mean(0)) / Z.std(0)
pb = LogisticRegression(solver='newton-cg', tol=1e-8, max_iter=2000).fit(tr['base'], ytr).predict_proba(te['base'])[:, 1]
off = np.log(pb / (1 - pb))
def ors(keep):
    Xs = sm.add_constant(np.c_[off, Zs, raw_te['pf']])[keep]; m = sm.Logit(y2[keep], Xs).fit(disp=0)
    co = m.params[2:5]; ci = m.conf_int(0.10)[2:5]
    return dict(failures=int(y2[keep].sum()), **{n: [round(float(np.exp(c)), 2), round(float(np.exp(l)), 2), round(float(np.exp(h)), 2)]
                for n, c, (l, h) in zip(['tree_frailty', 'zone_propensity', 'zone_transient'], co, ci)})
RES['OR'] = {'all': ors(np.ones(len(y2), bool))}
for k, v in EXCL.items():
    RES['OR']['excl_' + k] = ors(~v[M25])
for k, v in RES['OR'].items(): print(k, v, flush=True)
json.dump(RES, open(RESULTS + f'origin_failures_{FAILURE_TYPE}.json', 'w'), indent=1, default=str)
