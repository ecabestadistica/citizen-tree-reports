"""Table 'P(failure 2025) by years with a report in 2022 to 2024' of failures.py (Figure 2a), saved as a file.
Same code as failures.py up to that table (the pruning orders, which play no role, are left out).
Data: DATA_NY (NYC Parks Forestry, see data/README.md)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_NY, RESULTS
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np, json
P = DATA_NY
i = pd.read_csv(P + 'Forestry_Inspections_20261010.csv', usecols=['InspectionType', 'InspectionTPCondition', 'TreePointDBH', 'TreePointGlobalID', 'ServiceRequestGlobalID', 'GlobalID', 'InspectionDate'], low_memory=False)
i['d'] = pd.to_datetime(i.InspectionDate, format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
i = i.dropna(subset=['TreePointGlobalID', 'd']).drop(columns='InspectionDate')
t = pd.read_csv(P + 'Forestry_Tree_Points_20261010.csv', usecols=['GlobalID', 'DBH', 'TPStructure', 'TPCondition', 'GenusSpecies', 'RiskRating', 'Location'], low_memory=False)
w = pd.read_csv(P + 'Forestry_Work_Orders_20261010.csv', usecols=['WOType', 'WOStatus', 'PlantingSpaceGlobalID', 'InspectionGlobalID', 'TreePointGlobalID', 'Latitude', 'Longitude', 'geometry', 'CreatedDate'], low_memory=False)
fw = w[w.WOType.isin(['Limb Down', 'Tree Down', 'Hanging Limb'])]
fw = fw[fw.WOStatus != 'Cancel'].copy()
fw['year'] = pd.to_datetime(fw.CreatedDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p').dt.year
fw = fw.merge(i[['GlobalID', 'TreePointGlobalID']].rename(columns={'GlobalID': 'InspectionGlobalID', 'TreePointGlobalID': 'tid'}), on='InspectionGlobalID', how='inner')
fail = fw.groupby(['tid', 'year']).size().unstack(fill_value=0) > 0
i['year'] = i.d.dt.year
srty = i[i.ServiceRequestGlobalID.notna()].groupby(['TreePointGlobalID', 'year']).size().unstack(fill_value=0) > 0
a = t[t.GlobalID.isin(risk_set.at_risk(2025))].copy()
a = a.join(srty[[2022, 2023, 2024]], on='GlobalID').fillna({y: False for y in [2022, 2023, 2024]})
a = a.join(fail.add_prefix('f'), on='GlobalID')
for c in ['f2022', 'f2023', 'f2024', 'f2025']: a[c] = a[c].fillna(False).astype(bool)
a['prev'] = a[[2022, 2023, 2024]].sum(axis=1).clip(upper=3).astype(int)
a['y'] = a.f2025.astype(int)
a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].copy()
tab = a.groupby('prev').y.agg(['size', 'sum', 'mean'])
print(tab.to_string())
json.dump({'description': 'Trees at risk at the start of 2025 (DBH 1-80): n, trees with a verified failure in 2025 and share, by years with a report in 2022-2024',
           'by_years_with_report': {int(k): dict(n=int(r['size']), with_failure=int(r['sum']), p=float(r['mean'])) for k, r in tab.iterrows()},
           'total_with_failure_2025': int(a.y.sum()), 'n_trees': int(len(a))},
          open(RESULTS + 'failures_by_report_years_ny.json', 'w'), indent=1, ensure_ascii=False)
