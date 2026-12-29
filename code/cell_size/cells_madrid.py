"""Madrid cells of 50, 100 and 200 m and exposure (reports not related to trees, 2023 to 2025) by cell."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, WORK_MAD
import pandas as pd, numpy as np
U = DATA_MAD
d = np.load(WORK_MAD + 'mats_madrid.npz', allow_pickle=True)
X, Y = d['X'], d['Y']
F = {2023: ('212411-22-madrid-avisa-csv-2023.csv', 'latin1'), 2024: ('212411-19-madrid-avisa-csv-2024.csv', 'utf-8-sig'), 2025: ('212411-45-madrid-avisa-csv-2025.csv', 'utf-8-sig')}
pts = []
for y, (f, enc) in F.items():
    a = pd.read_csv(U + f, sep=';', encoding=enc, low_memory=False, usecols=['CATEGORIA_NIVEL1', 'FECHA_DE_RECEPCION', 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y']).dropna(subset=['COORDENADA_REAL_X'])
    a = a[(pd.to_datetime(a.FECHA_DE_RECEPCION, dayfirst=True).dt.month <= 9) & ~a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])]
    pts.append(a[['COORDENADA_REAL_X', 'COORDENADA_REAL_Y']].values)
P = np.vstack(pts)
out = {}
for s in [50, 100, 200]:
    keys = pd.Series((X // s).astype(int)).astype(str) + '_' + pd.Series((Y // s).astype(int)).astype(str)
    cell, uniq = pd.factorize(keys)
    pk = pd.Series((P[:, 0] // s).astype(int)).astype(str) + '_' + pd.Series((P[:, 1] // s).astype(int)).astype(str)
    cnt = pk.map(dict(zip(uniq, range(len(uniq))))).dropna().astype(int).values
    out[f'c{s}'] = cell; out[f'e{s}'] = np.bincount(cnt, minlength=len(uniq))
print({k: v.max() + 1 for k, v in out.items() if k.startswith('c')})
np.savez_compressed(WORK_MAD + 'cells_mad.npz', **out)
