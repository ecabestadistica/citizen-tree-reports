"""Tree x year matrix of the failures detected without a citizen report (F2.npy), in the order of mats.npz."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np
i = pd.read_pickle(WORK_NY + 'insp.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl'); fw = pd.read_pickle(WORK_NY + 'failure_wo.pkl')
link = i[['GlobalID', 'TreePointGlobalID', 'ServiceRequestGlobalID']].rename(columns={'GlobalID': 'InspectionGlobalID', 'TreePointGlobalID': 'tid'})
fw = fw[fw.WOStatus != 'Cancel'].copy(); fw['year'] = pd.to_datetime(fw.CreatedDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p').dt.year
fw = fw.merge(link, on='InspectionGlobalID')
print('Failures with a linked citizen report:', round(fw.ServiceRequestGlobalID.notna().mean(), 3))
a = t[t.GlobalID.isin(risk_set.population())].copy(); a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
xy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float); a = a[xy[0].notna().values].reset_index(drop=True)
Y = list(range(2020, 2026))
f2 = fw[fw.ServiceRequestGlobalID.isna()].groupby(['tid', 'year']).size().unstack(fill_value=0)
F2 = (f2.reindex(a.GlobalID).reindex(columns=Y).fillna(0).values > 0).astype(np.float32)
np.save(WORK_NY + 'F2.npy', F2); print('Failures without a report by year:', F2.sum(0))
