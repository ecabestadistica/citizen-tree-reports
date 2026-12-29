"""Reads the NYC Parks inspections, risk assessments and tree points and saves them as insp.pkl, ra.pkl and trees.pkl."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_NY, WORK_NY
import pandas as pd, numpy as np
P = DATA_NY
i = pd.read_csv(P + 'Forestry_Inspections_20261010.csv', usecols=['InspectionType', 'InspectionTPCondition', 'TreePointDBH', 'TreePointGlobalID', 'ServiceRequestGlobalID', 'GlobalID', 'InspectionDate'], low_memory=False)
i['d'] = pd.to_datetime(i.InspectionDate, format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
i = i.dropna(subset=['TreePointGlobalID', 'd']).drop(columns='InspectionDate')
i.to_pickle(WORK_NY + 'insp.pkl')
ra = pd.read_csv(P + 'Forestry_Risk_Assessments_20261010.csv', usecols=['RADefect', 'RADefectLocation', 'Failure', 'ImpactTarget', 'Consequence', 'RiskRating', 'InspectionGlobalID'], low_memory=False)
for c in ['Failure', 'ImpactTarget', 'Consequence', 'RiskRating']:
    ra[c] = pd.to_numeric(ra[c].astype(str).str.replace(',', ''), errors='coerce')
print(ra.shape); print(ra.RADefect.value_counts().head(15)); print(ra.RiskRating.describe())
ra.to_pickle(WORK_NY + 'ra.pkl')
t = pd.read_csv(P + 'Forestry_Tree_Points_20261010.csv', usecols=['GlobalID', 'DBH', 'TPStructure', 'TPCondition', 'GenusSpecies', 'RiskRating', 'Location'], low_memory=False)
t.to_pickle(WORK_NY + 'trees.pkl')
print(i.shape, ra.shape, t.shape)
