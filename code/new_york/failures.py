"""Does the report history predict the real failures (branches or trees down verified by crews) of the next year?
And comparison with the risk rating of the inspectors."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY, RESULTS
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np, json
import statsmodels.formula.api as smf
i = pd.read_pickle(WORK_NY + 'insp.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl'); w = pd.read_pickle(WORK_NY + 'wo.pkl')
w['d'] = pd.to_datetime(w.CreatedDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p')
w = w[w.WOStatus != 'Cancel'].dropna(subset=['TreePointGlobalID', 'd'])
w['year'] = w.d.dt.year
FAIL = ['Limb Down', 'Tree Down', 'Hanging Limb']
fw = pd.read_pickle(WORK_NY + 'failure_wo.pkl'); fw = fw[fw.WOStatus != 'Cancel']
fw['year'] = pd.to_datetime(fw.CreatedDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p').dt.year
fw = fw.merge(i[['GlobalID', 'TreePointGlobalID']].rename(columns={'GlobalID': 'InspectionGlobalID', 'TreePointGlobalID': 'tid'}), on='InspectionGlobalID', how='inner')
print('Failure orders linked to a tree:', len(fw), fw.year.value_counts().sort_index().to_dict())
fail = fw.groupby(['tid', 'year']).size().unstack(fill_value=0) > 0
prune = w[w.WOType.isin(['Block Pruning', 'Pruning', 'Canopy Reduction', 'Prune-Traffic 10 Day', 'Prune-Traffic 20 Day'])]
prune_last = prune[prune.year <= 2024].groupby('TreePointGlobalID').year.max()
i['year'] = i.d.dt.year
srty = i[i.ServiceRequestGlobalID.notna()].groupby(['TreePointGlobalID', 'year']).size().unstack(fill_value=0) > 0
a = t[t.GlobalID.isin(risk_set.at_risk(2025))].copy()
a = a.join(srty[[2022, 2023, 2024]], on='GlobalID').fillna({y: False for y in [2022, 2023, 2024]})
a = a.join(fail.add_prefix('f'), on='GlobalID')
for c in ['f2022', 'f2023', 'f2024', 'f2025']: a[c] = a[c].fillna(False).astype(bool)
a['prev'] = a[[2022, 2023, 2024]].sum(axis=1).clip(upper=3).astype(int)
a['prev_fail'] = a[['f2022', 'f2023', 'f2024']].any(axis=1).astype(int)
a['y'] = a.f2025.astype(int)
a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].copy()
a['dbh_c'] = pd.cut(a.dbh, [0, 6, 12, 18, 24, 30, 80]).astype(str)
a['gen'] = a.GenusSpecies.fillna('NA').str.split().str[0]
top = a.gen.value_counts().index[:25]; a['gen'] = np.where(a.gen.isin(top), a.gen, 'Other')
a['rr'] = pd.to_numeric(a.RiskRating, errors='coerce')
a['rr_c'] = pd.cut(a.rr, [-1, 4, 6, 8, 12], labels=['0-4', '5-6', '7-8', '9-12']).astype(str).where(a.rr.notna(), 'nan')   # 'nan' = no rating, with any pandas version
a['pruned_since22'] = a.GlobalID.map(prune_last).fillna(0) >= 2022
print(f'Trees at risk: {len(a)}; with a verified failure in 2025: {a.y.sum()} ({a.y.mean():.2%})')
print('\nP(failure 2025) by years with a report in 2022 to 2024:')
print(a.groupby('prev').y.agg(['size', 'mean']).round(4).to_string())
print('\nP(failure 2025) by inspector risk rating (last record):')
print(a.groupby('rr_c').y.agg(['size', 'mean']).round(4).to_string())
out = {}
for lab, f in [('raw', 'y ~ C(prev)'), ('adjusted', 'y ~ C(prev) + C(dbh_c) + C(gen)'),
               ('adjusted + no previous failures', None), ('adjusted + inspector risk', 'y ~ C(prev) + C(dbh_c) + C(gen) + C(rr_c)')]:
    d = a if f else a[a.prev_fail == 0]
    f = f or 'y ~ C(prev) + C(dbh_c) + C(gen)'
    m = smf.logit(f, data=d).fit(disp=0)
    ci = np.exp(m.conf_int(0.10))
    out[lab] = {k: [round(float(np.exp(m.params[f'C(prev)[T.{k}]'])), 2)] + [round(float(x), 2) for x in ci.loc[f'C(prev)[T.{k}]']] for k in [1, 2, 3]}
    print(f'OR failure 2025 ({lab}):', out[lab])
m = smf.logit('y ~ C(rr_c) + C(dbh_c) + C(gen)', data=a[a.rr_c != 'nan']).fit(disp=0)
out['OR inspector risk (ref 0-4)'] = {k: round(float(np.exp(m.params[f'C(rr_c)[T.{k}]'])), 2) for k in ['5-6', '7-8', '9-12']}
print('OR failure 2025 by inspector risk (adjusted):', out['OR inspector risk (ref 0-4)'])
# ability to prioritize: % of the 2025 failures in the 1% of trees chosen by each criterion
k = len(a) // 100; rng = np.random.default_rng(0); jit = rng.random(len(a)) * 1e-6
base = smf.logit('y ~ C(dbh_c) + C(gen)', data=a).fit(disp=0).predict(a)
full = smf.logit('y ~ C(prev) + C(dbh_c) + C(gen)', data=a).fit(disp=0).predict(a)
cap = lambda s: a.y.values[np.argsort(-(np.asarray(s) + jit))[:k]].sum() / a.y.sum()
out['capture_top1%'] = {'diameter+genus': round(cap(base), 3), '+ report history': round(cap(full), 3)}
sub = a.rr_c != 'nan'
if sub.any():
    rr_s = a.rr.fillna(-1) + base * 1e-3
    out['capture_top1%']['inspector risk'] = round(cap(rr_s), 3)
print('2025 failures captured by 1% of the trees:', out['capture_top1%'])
json.dump(out, open(RESULTS + 'failures_ny.json', 'w'))

# comparison on the same sample (trees with an inspector rating)
b = a[a.rr_c != 'nan'].copy(); k = len(b) // 100; jit = np.random.default_rng(1).random(len(b)) * 1e-6
capb = lambda s: b.y.values[np.argsort(-(np.asarray(s) + jit))[:k]].sum() / b.y.sum()
res = {}
for lab, f in [('diameter+genus', 'y ~ C(dbh_c) + C(gen)'), ('+ report history', 'y ~ C(prev) + C(dbh_c) + C(gen)'),
               ('+ inspector risk', 'y ~ C(rr_c) + C(dbh_c) + C(gen)'), ('+ inspector risk + history', 'y ~ C(prev) + C(rr_c) + C(dbh_c) + C(gen)')]:
    res[lab] = round(capb(smf.logit(f, data=b).fit(disp=0).predict(b)), 3)
print(f'Same sample ({len(b)} trees with a rating): 2025 failures captured by 1%:', res)
out['capture_same_sample'] = res
json.dump(out, open(RESULTS + 'failures_ny.json', 'w'), default=float)
