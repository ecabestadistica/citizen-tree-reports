"""Reads the NYC Parks work orders and saves wo.pkl (all) and failure_wo.pkl (Limb Down, Tree Down and Hanging Limb).
Runs after prep.py and before prep_f2.py, prep_matrices.py and failures.py."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_NY, WORK_NY
import pandas as pd
w = pd.read_csv(DATA_NY + 'Forestry_Work_Orders_20261010.csv', low_memory=False,
                usecols=['WOType', 'WOStatus', 'PlantingSpaceGlobalID', 'InspectionGlobalID', 'TreePointGlobalID',
                         'ActualFinishDate', 'ClosedDate', 'CreatedDate', 'Latitude', 'Longitude', 'geometry'])
w.to_pickle(WORK_NY + 'wo.pkl')
f = w[w.WOType.isin(['Limb Down', 'Tree Down', 'Hanging Limb'])]
f.to_pickle(WORK_NY + 'failure_wo.pkl')
print('Work orders:', len(w), '| failure orders:', len(f))
