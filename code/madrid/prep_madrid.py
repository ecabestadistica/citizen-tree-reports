"""Madrid: tree x year matrices (January to September, 2023 to 2026) of tree reports, species x height group, cell and exposure."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, WORK_MAD
import pandas as pd, numpy as np
from scipy.spatial import cKDTree
FULL_YEAR = _os.environ.get('FULL_YEAR') == '1'   # 1: reports of the whole year in 2023 to 2025 (2026 stays January to September)
U = DATA_MAD
t = pd.read_csv(U + '300761-8-arbolado-especies-madrid.csv', sep=';', encoding='utf-8-sig', low_memory=False, dtype=str)
t = t[t.NUM_PARQUE.isna()].copy()
for c in ['X', 'Y', 'ALTURA_TOTAL']: t[c] = pd.to_numeric(t[c].str.replace(',', '.'), errors='coerce')
t = t.dropna(subset=['X', 'Y']).reset_index(drop=True)
t['cellk'] = (t.X // 100).astype(int).astype(str) + '_' + (t.Y // 100).astype(int).astype(str)
t['cell'] = pd.factorize(t.cellk)[0]
t['gen'] = t.ESPECIE.fillna('NA').str.split().str[0]
top = t.gen.value_counts().index[:25]; t['gen'] = np.where(t.gen.isin(top), t.gen, 'Other')
t['alt_c'] = pd.cut(t.ALTURA_TOTAL.fillna(t.ALTURA_TOTAL.median()), [0, 4, 8, 12, 16, 1000], labels=False)
t['grp'] = pd.factorize((t.gen + '_' + t.alt_c.astype(str)).where(t.alt_c.notna()))[0]   # no height (0 m): -1, a separate group in the model
KD = cKDTree(t[['X', 'Y']].values)
TYPE = ['Arbol en mal estado', 'Árbol', 'Poda de árbol']
F = {2023: ('212411-22-madrid-avisa-csv-2023.csv', 'latin1'), 2024: ('212411-19-madrid-avisa-csv-2024.csv', 'utf-8-sig'),
     2025: ('212411-45-madrid-avisa-csv-2025.csv', 'utf-8-sig'), 2026: ('212411-0-madrid-avisa-csv.csv', 'utf-8-sig')}
R = np.zeros((len(t), 4), np.float32); EXP = np.zeros((t.cell.max() + 1, 4))
for j, (y, (f, enc)) in enumerate(F.items()):
    a = pd.read_csv(U + f, sep=';', encoding=enc, low_memory=False,
                    usecols=['CATEGORIA_NIVEL1', 'CATEGORIA_NIVEL2', 'FECHA_DE_RECEPCION', 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y']).dropna(subset=['COORDENADA_REAL_X'])
    if y == 2026 or not FULL_YEAR:
        a = a[pd.to_datetime(a.FECHA_DE_RECEPCION, dayfirst=True).dt.month <= 9]
    rep = a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes']) & a.CATEGORIA_NIVEL2.isin(TYPE)
    d, i = KD.query(a.loc[rep, ['COORDENADA_REAL_X', 'COORDENADA_REAL_Y']].values)
    np.add.at(R[:, j], i[d <= 15], 1)
    o = a[~a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])]
    ok = (o.COORDENADA_REAL_X // 100).astype(int).astype(str) + '_' + (o.COORDENADA_REAL_Y // 100).astype(int).astype(str)
    cmap = dict(zip(t.cellk, t.cell)); ci = ok.map(cmap).dropna().astype(int)
    np.add.at(EXP[:, j], ci.values, 1)
    print(y, 'reports matched', int((d <= 15).sum()), flush=True)
R = (R > 0).astype(np.float32)
np.savez_compressed(WORK_MAD + 'mats_madrid.npz', R=R, cell=t.cell.values, grp=t.grp.values, gen=pd.factorize(t.gen)[0],
                    alt_c=t.alt_c.values, expo=EXP, district=pd.factorize(t.NBRE_DISTRITO)[0], dnames=pd.factorize(t.NBRE_DISTRITO)[1].values.astype(str),
                    assetnum=t.ASSETNUM.values.astype(str), species=t.ESPECIE.fillna('').values.astype(str), height=t.ALTURA_TOTAL.values,
                    X=t.X.values, Y=t.Y.values)
print(R.sum(0), len(t))
