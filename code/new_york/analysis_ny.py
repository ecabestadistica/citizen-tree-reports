"""New York (NYC Parks, ForMS 2.0): do repeated 311 reports point to trees that inspectors rate as riskier?"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY, RESULTS
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np, json
import statsmodels.formula.api as smf
i = pd.read_pickle(WORK_NY + 'insp.pkl'); ra = pd.read_pickle(WORK_NY + 'ra.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl')
i['year'] = i.d.dt.year
OUT = {}
# report history by tree and year (inspections triggered by a 311 report)
srty = i[i.ServiceRequestGlobalID.notna()].groupby(['TreePointGlobalID', 'year']).size().unstack(fill_value=0) > 0
active = pd.Series(sorted(risk_set.at_risk(2025)))
srty_all = srty.copy()
srty = srty.reindex(active, fill_value=False)
print('Trees at risk:', len(active), '| with a report in 2020 to 2025:', int(srty[[y for y in range(2020, 2026) if y in srty]].any(axis=1).sum()))

# ---------- A) Persistence (as in Madrid)
prev = srty[[2022, 2023, 2024]].sum(axis=1); got = srty[2025]
print('\nA) P(report in 2025) by number of years with a report in 2022 to 2024:')
A = {}
for k in range(4):
    m = prev == k; A[k] = [int(m.sum()), float(got[m].mean())]
    print(f'   {k} years: n = {m.sum():>7}  P = {got[m].mean():.2%}')
OUT['persistence'] = A
for y in [2024, 2023, 2022]:
    only = srty[y] & (srty[[z for z in [2022, 2023, 2024] if z != y]].sum(axis=1) == 0)
    print(f'   RR of a report in 2025 if there was a report only in {y}: {got[only].mean() / got[prev == 0].mean():.1f}')

# ---------- B) Validation with risk inspections (level 2)
agg = ra.groupby('InspectionGlobalID').agg(risk_max=('RiskRating', 'max'), fail_max=('Failure', 'max'),
        structural=('RADefect', lambda s: s.isin(['Decay', 'Cracks', 'Weak Branch Unions', 'Root Problems', 'Cankers']).any()))
L2 = i[(i.InspectionType == 'Level 2') & (i.year >= 2024)].merge(agg, left_on='GlobalID', right_index=True)
L2 = L2.sort_values('d').drop_duplicates('TreePointGlobalID')            # first level 2 inspection since 2024
L2['sr_trigger'] = L2.ServiceRequestGlobalID.notna()
hist = (srty if risk_set.MODE == 'full' else srty_all).reindex(L2.TreePointGlobalID.values, fill_value=False)
L2['prev_years'] = [int(hist.loc[tid, [y for y in range(2020, yr) if y in hist.columns]].sum()) for tid, yr in zip(L2.TreePointGlobalID, L2.year)]
L2['prev_cat'] = L2.prev_years.clip(upper=3)
L2['dbh'] = pd.to_numeric(L2.TreePointDBH, errors='coerce')
L2 = L2[L2.dbh.between(1, 80)]
L2['dbh_c'] = pd.cut(L2.dbh, [0, 6, 12, 18, 24, 30, 80]).astype(str)
L2 = L2.merge(t[['GlobalID', 'GenusSpecies']], left_on='TreePointGlobalID', right_on='GlobalID', how='left', suffixes=('', '_t'))
L2['gen'] = L2.GenusSpecies.fillna('NA').str.split().str[0]
top = L2.gen.value_counts().index[:25]; L2['gen'] = np.where(L2.gen.isin(top), L2.gen, 'Other')
L2['high'] = (L2.risk_max >= 8).astype(int)
L2['poor'] = L2.InspectionTPCondition.isin(['Poor', 'Critical', 'Dead']).astype(int)
L2['struct'] = L2.structural.astype(int)
print(f'\nB) First level 2 inspections since 2024 with a risk assessment: {len(L2)} '
      f'({L2.sr_trigger.mean():.0%} triggered by a report)')
B = {}
for lab, sub in [('triggered by a report', L2[L2.sr_trigger]), ('proactive (no report)', L2[~L2.sr_trigger])]:
    tab = sub.groupby('prev_cat').agg(n=('high', 'size'), mean_risk=('risk_max', 'mean'), high=('high', 'mean'), poor=('poor', 'mean'), structural=('struct', 'mean'))
    print(f'\n  Inspection {lab}: by number of previous years with a report'); print(tab.round(3).to_string())
    res = {}
    for y in ['high', 'poor', 'struct']:
        try:
            m = smf.logit(f'{y} ~ C(prev_cat) + C(dbh_c) + C(gen)', data=sub).fit(disp=0)
            ors = {k: (float(np.exp(m.params.get(f'C(prev_cat)[T.{k}]', np.nan))),
                       [float(x) for x in np.exp(m.conf_int(0.10).loc[f'C(prev_cat)[T.{k}]'])]) for k in [1, 2, 3] if f'C(prev_cat)[T.{k}]' in m.params}
            res[y] = ors
            print(f'   OR adjusted for diameter and genus ({y}): ' + ', '.join(f'{k} year(s): {v[0]:.2f} [{v[1][0]:.2f}-{v[1][1]:.2f}]' for k, v in ors.items()))
        except Exception as e:
            print('   model', y, 'failed:', e)
    B[lab] = dict(table=tab.reset_index().to_dict('records'), OR=res)
OUT['validation'] = B
json.dump(OUT, open(RESULTS + 'results_ny.json', 'w'), indent=1, default=float)
