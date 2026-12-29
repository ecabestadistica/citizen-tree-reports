"""Converts the technical record (ARBOLADO_DETALLE_12_1_26.xlsx) to WORK_MAD/technical_record.pkl (first sheet, all columns as text)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, WORK_MAD
import pandas as pd
d = pd.read_excel(DATA_MAD + 'ARBOLADO_DETALLE_12_1_26.xlsx', sheet_name=0, dtype=str)
print(d.shape); d.to_pickle(WORK_MAD + 'technical_record.pkl')
