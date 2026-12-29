"""New York cells of 50, 100 and 200 m in the same order as mats.npz."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_NY
import risk_set   # trees at risk at the start of each year
import pandas as pd, numpy as np
t = pd.read_pickle(WORK_NY + 'trees.pkl')
a = t[t.GlobalID.isin(risk_set.population())].copy()
a['dbh'] = risk_set.dbh(a); a = a[a.dbh.between(1, 80)].reset_index(drop=True)
xy = a.Location.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
xy = xy[xy[0].notna().values].reset_index(drop=True)
X, Y = xy[0].values * 84000, xy[1].values * 111000
d = np.load(WORK_NY + 'mats.npz')
assert len(X) == len(d['cell']), (len(X), len(d['cell']))
out = {}
for s in [50, 100, 200]:
    out[f'c{s}'] = pd.factorize(pd.Series((X // s).astype(int)).astype(str) + '_' + pd.Series((Y // s).astype(int)).astype(str))[0]
print('cells:', {k: v.max() + 1 for k, v in out.items()}, '| same as mats.npz (100 m):', (pd.factorize(d['cell'])[0] == out['c100']).mean())
np.savez_compressed(WORK_NY + 'cells_ny.npz', **out)
