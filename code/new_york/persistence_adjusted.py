"""New York: odds ratios of a report in 2025 by years with a report in 2022 to 2024, raw and adjusted for diameter, genus and zone reports."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY, RESULTS
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np, json
import statsmodels.formula.api as smf
i = pd.read_pickle(WORK_NY + 'insp.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl')
i['year'] = i.d.dt.year
srty = i[i.ServiceRequestGlobalID.notna()].groupby(['TreePointGlobalID', 'year']).size().unstack(fill_value=0) > 0
a = t[t.GlobalID.isin(risk_set.at_risk(2025))].copy()
a = a.join(srty, on='GlobalID').fillna({y: False for y in srty.columns})
a['prev'] = a[[2022, 2023, 2024]].sum(axis=1).clip(upper=3).astype(int)
a['y25'] = a[2025].astype(int)
a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)]
a['dbh_c'] = pd.cut(a.dbh, [0, 6, 12, 18, 24, 30, 80]).astype(str)
a['gen'] = a.GenusSpecies.fillna('NA').str.split().str[0]
top = a.gen.value_counts().index[:25]; a['gen'] = np.where(a.gen.isin(top), a.gen, 'Other')
# cell of about 100 m as zone effect (lon/lat -> approximate meters)
xy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
a['cell'] = ((xy[0] * 84000) // 100).astype('Int64').astype(str) + '_' + ((xy[1] * 111000) // 100).astype('Int64').astype(str)
a['own'] = a[[2022, 2023, 2024]].astype(float).sum(axis=1)
g = a.groupby('cell')['own']
a['cell_rate'] = ((g.transform('sum') - a.own) / (g.transform('size') - 1).clip(lower=1)).astype(float)   # reports of the neighbors in the zone
m0 = smf.logit('y25 ~ C(prev)', data=a).fit(disp=0)
m1 = smf.logit('y25 ~ C(prev) + C(dbh_c) + C(gen)', data=a).fit(disp=0)
m2 = smf.logit('y25 ~ C(prev) + C(dbh_c) + C(gen) + cell_rate', data=a).fit(disp=0)
out = {}
for lab, m in [('raw', m0), ('adjusted diameter+genus', m1), ('+ zone reports', m2)]:
    out[lab] = {k: round(float(np.exp(m.params[f'C(prev)[T.{k}]'])), 2) for k in [1, 2, 3]}
    print(lab, out[lab])
json.dump(out, open(RESULTS + 'persistence_adjusted_ny.json', 'w'))
