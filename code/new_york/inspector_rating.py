"""Diagnosis: why the odds ratio of the inspector risk rating changes in the Level 2 inspections without a report
when the report history of removed trees is counted."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY
import pandas as pd, numpy as np, statsmodels.formula.api as smf
i = pd.read_pickle(WORK_NY + 'insp.pkl'); ra = pd.read_pickle(WORK_NY + 'ra.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl')
i['year'] = i.d.dt.year
srty = i[i.ServiceRequestGlobalID.notna()].groupby(['TreePointGlobalID', 'year']).size().unstack(fill_value=0) > 0
full = set(t[t.TPStructure == 'Full'].GlobalID)
agg = ra.groupby('InspectionGlobalID').agg(risk_max=('RiskRating', 'max'),
        structural=('RADefect', lambda s: s.isin(['Decay', 'Cracks', 'Weak Branch Unions', 'Root Problems', 'Cankers']).any()))
L2 = i[(i.InspectionType == 'Level 2') & (i.year >= 2024)].merge(agg, left_on='GlobalID', right_index=True)
L2 = L2.sort_values('d').drop_duplicates('TreePointGlobalID')
L2 = L2[L2.ServiceRequestGlobalID.isna()]                       # proactive inspections only
L2['dbh'] = pd.to_numeric(L2.TreePointDBH, errors='coerce'); L2 = L2[L2.dbh.between(1, 80)]
L2['dbh_c'] = pd.cut(L2.dbh, [0, 6, 12, 18, 24, 30, 80]).astype(str)
L2 = L2.merge(t[['GlobalID', 'GenusSpecies', 'TPStructure']], left_on='TreePointGlobalID', right_on='GlobalID', how='left', suffixes=('', '_t'))
L2['gen'] = L2.GenusSpecies.fillna('NA').str.split().str[0]
top = L2.gen.value_counts().index[:25]; L2['gen'] = np.where(L2.gen.isin(top), L2.gen, 'Other')
L2['high'] = (L2.risk_max >= 8).astype(int); L2['struct'] = L2.structural.astype(int)
L2['full'] = L2.TreePointGlobalID.isin(full)
def prev(h): return [int(h.loc[tid, [y for y in range(2020, yr) if y in h.columns]].sum()) for tid, yr in zip(L2.TreePointGlobalID, L2.year)]
L2['prev_full'] = np.clip(prev(srty.reindex(sorted(full), fill_value=False).reindex(L2.TreePointGlobalID.values, fill_value=False)), 0, 3)
L2['prev_all'] = np.clip(prev(srty.reindex(L2.TreePointGlobalID.values, fill_value=False)), 0, 3)
print('Proactive L2 inspections:', len(L2), '| on trees not Full today:', int((~L2.full).sum()))
print('Status today:', L2.TPStructure.value_counts().to_dict())
print('Trees not Full with previous reports whose history is zero when only Full trees are kept:', int(((~L2.full) & (L2.prev_all > 0)).sum()))
print('\nHigh risk (8 or more) by status and previous reports (complete history):')
print(L2.groupby(['full', 'prev_all']).high.agg(['size', 'mean']).round(3).to_string())
def orr(sub, col, y='high'):
    m = smf.logit(f'{y} ~ C({col}) + C(dbh_c) + C(gen)', data=sub).fit(disp=0); ci = np.exp(m.conf_int(0.10))
    return {k: f"{np.exp(m.params[f'C({col})[T.{k}]']):.2f} [{ci.loc[f'C({col})[T.{k}]', 0]:.2f}-{ci.loc[f'C({col})[T.{k}]', 1]:.2f}]" for k in [1, 2, 3]}
for y in ['high', 'struct']:
    print(f'\n== {y}')
    print('a) all, history of trees active today only:  ', orr(L2, 'prev_full', y))
    print('b) all, complete history (act):               ', orr(L2, 'prev_all', y))
    print('c) only trees Full today, complete history:   ', orr(L2[L2.full], 'prev_all', y))
