"""Concentration of tree reports by district (whole of 2025).
Estimates the unexplained heterogeneity (zone frailty, log sigma) by the method of moments,
var(Z) = sum[(y - mu)^2 - y] / sum(mu^2), with mu the expected count from species, size and exposure."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, WORK_MAD, RESULTS
import pandas as pd, numpy as np
from scipy.spatial import cKDTree
U = DATA_MAD
t = pd.read_csv(U + '300761-8-arbolado-especies-madrid.csv', sep=';', encoding='utf-8-sig', low_memory=False, dtype=str)
t = t[t.NUM_PARQUE.isna()].copy()
for c in ['X', 'Y', 'ALTURA_TOTAL']: t[c] = pd.to_numeric(t[c].str.replace(',', '.'), errors='coerce')
t = t.dropna(subset=['X', 'Y']); t = t[t.NBRE_DISTRITO != 'OTROS MUNICIPIOS'].reset_index(drop=True)
t['cell'] = (t.X // 100).astype(int).astype(str) + '_' + (t.Y // 100).astype(int).astype(str)
t['alt_c'] = pd.cut(t.ALTURA_TOTAL, [0, 4, 8, 12, 16, 1000]).astype(str).where(lambda s: s != 'nan')   # no height: NaN with any pandas version
TYPE = ['Arbol en mal estado', 'Árbol', 'Poda de árbol']
a = pd.read_csv(U + '212411-45-madrid-avisa-csv-2025.csv', sep=';', encoding='utf-8-sig', low_memory=False,
                usecols=['CATEGORIA_NIVEL1', 'CATEGORIA_NIVEL2', 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y']).dropna()
a['cell'] = (a.COORDENADA_REAL_X // 100).astype(int).astype(str) + '_' + (a.COORDENADA_REAL_Y // 100).astype(int).astype(str)
rep = a[a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes']) & a.CATEGORIA_NIVEL2.isin(TYPE)]
d, i = cKDTree(t[['X', 'Y']].values).query(rep[['COORDENADA_REAL_X', 'COORDENADA_REAL_Y']].values)
tr = i[d <= 15]
others = a[~a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])].groupby('cell').size()
sp = (pd.Series(t.ESPECIE.values[tr]).value_counts() / t.ESPECIE.value_counts()).reindex(t.ESPECIE).fillna(len(tr) / len(t)).values
sz = (pd.Series(t.alt_c.values[tr]).value_counts() / t.alt_c.value_counts()).reindex(t.alt_c).values
t['r'] = sp * sz * np.sqrt(others.reindex(t.cell).fillna(0).values + 1)
t['y'] = np.bincount(tr, minlength=len(t))
C = t.groupby(['NBRE_DISTRITO', 'cell']).agg(n=('r', 'size'), mu=('r', 'sum'), y=('y', 'sum'), x=('X', 'mean'), yy=('Y', 'mean')).reset_index()
C = C[C.n >= 10]
rows = []
for dist, g in C.groupby('NBRE_DISTRITO'):
    mu = g.mu * g.y.sum() / g.mu.sum()
    def est(mu, y):
        v = max(((y - mu) ** 2 - y).sum() / (mu ** 2).sum(), 0)
        return np.sqrt(np.log1p(v))
    s = est(mu, g.y)
    # bootstrap interval over zones
    rng = np.random.default_rng(0); bs = []
    for _ in range(300):
        k = rng.integers(0, len(g), len(g)); bs.append(est(mu.values[k], g.y.values[k]))
    n_tree = (t.NBRE_DISTRITO == dist).sum()
    rows.append(dict(district=dist, trees=n_tree, zones=len(g), reports=int(g.y.sum()),
                     reports_per_tree_year=g.y.sum() / g.n.sum(), sigma_zone=s,
                     ci_low=np.percentile(bs, 5), ci_high=np.percentile(bs, 95)))
R = pd.DataFrame(rows).sort_values('sigma_zone', ascending=False)
pd.set_option('display.width', 200)
print(R.round(3).to_string(index=False))
R.to_csv(RESULTS + 'district_concentration.csv', index=False)
C.merge(R[['district', 'sigma_zone']], left_on='NBRE_DISTRITO', right_on='district').to_csv(WORK_MAD + 'cells.csv', index=False)
