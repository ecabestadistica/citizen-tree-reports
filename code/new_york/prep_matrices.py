"""Tree x year matrices (2020 to 2025) for New York: reports, failures, diameter, genus and cell (mats.npz)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np
i = pd.read_pickle(WORK_NY + 'insp.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl'); fw = pd.read_pickle(WORK_NY + 'failure_wo.pkl')
i['year'] = i.d.dt.year
link = i[['GlobalID', 'TreePointGlobalID']].rename(columns={'GlobalID': 'InspectionGlobalID', 'TreePointGlobalID': 'tid'})
fw = fw[fw.WOStatus != 'Cancel'].copy(); fw['year'] = pd.to_datetime(fw.CreatedDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p').dt.year
fw = fw.merge(link, on='InspectionGlobalID')
Y = list(range(2020, 2026))
a = t[t.GlobalID.isin(risk_set.population())].copy()
a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
xy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
a = a[xy[0].notna().values].reset_index(drop=True); xy = xy.dropna().reset_index(drop=True)
a['cell'] = pd.factorize(((xy[0] * 84000) // 100).astype(int).astype(str) + '_' + ((xy[1] * 111000) // 100).astype(int).astype(str))[0]
a['gen'] = a.GenusSpecies.fillna('NA').str.split().str[0]
top = a.gen.value_counts().index[:25]; a['gen'] = np.where(a.gen.isin(top), a.gen, 'Other')
a['dbh_c'] = pd.cut(a.dbh, [0, 6, 12, 18, 24, 30, 80], labels=False)
a['grp'] = pd.factorize(a.gen + '_' + a.dbh_c.astype(str))[0]
a['rr'] = pd.to_numeric(a.RiskRating, errors='coerce')
sr = i[i.ServiceRequestGlobalID.notna()].groupby(['TreePointGlobalID', 'year']).size().unstack(fill_value=0)
fl = fw.groupby(['tid', 'year']).size().unstack(fill_value=0)
R = (sr.reindex(a.GlobalID).reindex(columns=Y).fillna(0).values > 0).astype(np.float32)
F = (fl.reindex(a.GlobalID).reindex(columns=Y).fillna(0).values > 0).astype(np.float32)
np.savez_compressed(WORK_NY + 'mats.npz', R=R, F=F, cell=a.cell.values, grp=a.grp.values, dbh_c=a.dbh_c.values,
                    gen=pd.factorize(a.gen)[0], rr=a.rr.values, years=np.array(Y),
                    **{f'm{y}': risk_set.mask(a.GlobalID.values, y) for y in range(2020, 2027)})
print(a.shape, R.sum(0), F.sum(0), a.cell.nunique(), a.grp.nunique())
