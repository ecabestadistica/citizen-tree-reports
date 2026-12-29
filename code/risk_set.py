"""Trees at risk in New York at the start of each year.

The environment variable RISK_SET chooses the rule:
  full : only the trees active today (TPStructure == 'Full'), as downloaded in October 2026.
  act  : main rule. A tree is at risk on 1 January of year y if
         (1) its record was created before that date (CreatedDate < y-01-01), which excludes trees planted later, and
         (2) it is standing today (Full) or, if it has been removed (Retired, Stump, Shaft...), it has an inspection
             or a work order in year y or later.
  upd  : sensitivity. As act, but (2) is also met when UpdatedDate is in year y or later.

Diameter: in modes act and upd, when the inventory has no valid diameter (common in stumps),
the TreePointDBH of the last inspection of the tree is used.
"""
import os
import numpy as np, pandas as pd
from paths import DATA_NY, WORK_NY

MODE = os.environ.get('RISK_SET', 'act')
assert MODE in ('full', 'act', 'upd'), MODE
YEARS = range(2020, 2027)
FMT = '%m/%d/%Y %I:%M:%S %p'


def table():
    """One row per tree of the inventory with the columns full, act_<y>, upd_<y> and dbh_insp."""
    path = WORK_NY + 'risk_set.pkl'
    if os.path.exists(path):
        return pd.read_pickle(path)
    t = pd.read_csv(DATA_NY + 'Forestry_Tree_Points_20261010.csv',
                    usecols=['GlobalID', 'TPStructure', 'CreatedDate', 'UpdatedDate'], low_memory=False)
    t['cr'] = pd.to_datetime(t.CreatedDate, errors='coerce')
    t['upd'] = pd.to_datetime(t.UpdatedDate, errors='coerce')
    i = pd.read_csv(DATA_NY + 'Forestry_Inspections_20261010.csv',
                    usecols=['GlobalID', 'TreePointGlobalID', 'InspectionDate', 'TreePointDBH'], low_memory=False)
    i['d'] = pd.to_datetime(i.InspectionDate, format=FMT, errors='coerce')
    w = pd.read_csv(DATA_NY + 'Forestry_Work_Orders_20261010.csv',
                    usecols=['WOStatus', 'InspectionGlobalID', 'CreatedDate'], low_memory=False)
    w = w[w.WOStatus != 'Cancel'].copy()
    w['d'] = pd.to_datetime(w.CreatedDate, format=FMT, errors='coerce')
    w = w.merge(i[['GlobalID', 'TreePointGlobalID']].rename(columns={'GlobalID': 'InspectionGlobalID'}), on='InspectionGlobalID')
    last = pd.concat([i.groupby('TreePointGlobalID').d.max(), w.groupby('TreePointGlobalID').d.max()], axis=1).max(axis=1)
    t['act'] = t.GlobalID.map(last)
    full = t.TPStructure == 'Full'
    out = pd.DataFrame({'GlobalID': t.GlobalID, 'full': full})
    for y in YEARS:
        c = pd.Timestamp(f'{y}-01-01')
        created = t.cr.isna() | (t.cr < c)          # a tree without a creation date is taken as old
        out[f'act_{y}'] = created & (full | (t.act >= c))
        out[f'upd_{y}'] = out[f'act_{y}'] | (created & ~full & (t.upd >= c))
    i['dbh'] = pd.to_numeric(i.TreePointDBH, errors='coerce')
    di = i[i.dbh.between(1, 80)].sort_values('d').groupby('TreePointGlobalID').dbh.last()
    out['dbh_insp'] = t.GlobalID.map(di).values
    out = out.drop_duplicates('GlobalID').reset_index(drop=True)
    out.to_pickle(path)
    return out


def at_risk(y):
    """Set of GlobalID at risk at the start of year y under MODE."""
    r = table()
    col = 'full' if MODE == 'full' else f'{MODE}_{y}'
    return set(r.GlobalID[r[col]])


def population(years=(2024, 2025)):
    """Union of the sets at risk in the given years (population of the tree x year matrices)."""
    s = set()
    for y in years:
        s |= at_risk(y)
    return s


def mask(ids, y):
    """Boolean vector, in the order of ids, of the trees at risk at the start of y."""
    s = at_risk(y)
    return np.array([g in s for g in ids])


def dbh(a):
    """Inventory diameter and, in modes act and upd, the diameter of the last inspection when it is missing."""
    x = pd.to_numeric(a.DBH, errors='coerce')
    if MODE == 'full':
        return x
    r = table().set_index('GlobalID').dbh_insp
    alt = a.GlobalID.map(r)
    return x.where(x.between(1, 80), alt)
