"""Failure matrices by type, in the same tree order as mats.npz (prep_matrices.py).
branch = Limb Down and Hanging Limb, whole = Tree Down. Saves FT_<type>.npy (all failures) and F2T_<type>.npy (without a report)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY
import risk_set
import pandas as pd, numpy as np
i = pd.read_pickle(WORK_NY + 'insp.pkl'); t = pd.read_pickle(WORK_NY + 'trees.pkl'); fw = pd.read_pickle(WORK_NY + 'failure_wo.pkl')
link = i[['GlobalID', 'TreePointGlobalID', 'ServiceRequestGlobalID']].rename(columns={'GlobalID': 'InspectionGlobalID', 'TreePointGlobalID': 'tid'})
fw = fw[fw.WOStatus != 'Cancel'].copy(); fw['year'] = pd.to_datetime(fw.CreatedDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p').dt.year
fw = fw.merge(link, on='InspectionGlobalID')
Y = list(range(2020, 2026))
# same filters and order as prep_matrices.py
a = t[t.GlobalID.isin(risk_set.population())].copy()
a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
xy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
a = a[xy[0].notna().values].reset_index(drop=True)
d = np.load(WORK_NY + 'mats.npz'); assert len(a) == d['F'].shape[0]
def mat(f): return (f.groupby(['tid', 'year']).size().unstack(fill_value=0).reindex(a.GlobalID).reindex(columns=Y).fillna(0).values > 0).astype(np.float32)
assert (mat(fw) == d['F']).all()   # check of the order
for ftype, tt in [('branch', ['Limb Down', 'Hanging Limb']), ('whole', ['Tree Down'])]:
    f = fw[fw.WOType.isin(tt)]
    np.save(WORK_NY + f'FT_{ftype}.npy', mat(f)); np.save(WORK_NY + f'F2T_{ftype}.npy', mat(f[f.ServiceRequestGlobalID.isna()]))
    print(ftype, 'at risk 2025:', int(mat(f)[d['m2025'], 5].sum()), '| without a report:', int(mat(f[f.ServiceRequestGlobalID.isna()])[d['m2025'], 5].sum()))
# all types together (FAILURE_TYPE=all): the same matrices as prep_matrices.py (F) and prep_f2.py (F2)
np.save(WORK_NY + 'FT_all.npy', np.load(WORK_NY + 'mats.npz')['F']); np.save(WORK_NY + 'F2T_all.npy', np.load(WORK_NY + 'F2.npy'))
