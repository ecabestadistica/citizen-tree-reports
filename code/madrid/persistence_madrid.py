"""Validation over several years in Madrid: how much report history is needed to predict the 2026 reports (January to September)?
Usage: python3 persistence_madrid.py [jan_sep]
  without argument: whole years 2023 to 2025 and January to September 2026 -> persistence_madrid.json
  jan_sep         : January to September in every year, as the model uses (Figure 1) -> persistence_madrid_jan_sep.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, RESULTS
import pandas as pd, numpy as np, json
from scipy.spatial import cKDTree
JAN_SEP = len(_sys.argv) > 1 and _sys.argv[1] == 'jan_sep'
CAPS = {}
U = DATA_MAD
t = pd.read_csv(U + '300761-8-arbolado-especies-madrid.csv', sep=';', encoding='utf-8-sig', low_memory=False, dtype=str)
t = t[t.NUM_PARQUE.isna()].copy()
for c in ['X', 'Y', 'ALTURA_TOTAL']: t[c] = pd.to_numeric(t[c].str.replace(',', '.'), errors='coerce')
t = t.dropna(subset=['X', 'Y']).reset_index(drop=True)
t['cell'] = (t.X // 100).astype(int).astype(str) + '_' + (t.Y // 100).astype(int).astype(str)
t['alt_c'] = pd.cut(t.ALTURA_TOTAL, [0, 4, 8, 12, 16, 1000]).astype(str).where(lambda s: s != 'nan')   # no height: NaN with any pandas version
KD = cKDTree(t[['X', 'Y']].values)
TYPE = ['Arbol en mal estado', 'Árbol', 'Poda de árbol']
F = {2023: ('212411-22-madrid-avisa-csv-2023.csv', 'latin1'), 2024: ('212411-19-madrid-avisa-csv-2024.csv', 'utf-8-sig'),
     2025: ('212411-45-madrid-avisa-csv-2025.csv', 'utf-8-sig'), 2026: ('212411-0-madrid-avisa-csv.csv', 'utf-8-sig')}
TR, OT = {}, {}
for y, (f, enc) in F.items():
    a = pd.read_csv(U + f, sep=';', encoding=enc, low_memory=False,
                    usecols=['CATEGORIA_NIVEL1', 'CATEGORIA_NIVEL2', 'FECHA_DE_RECEPCION', 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y'])
    a = a.dropna(subset=['COORDENADA_REAL_X'])
    if JAN_SEP or y == 2026:
        a = a[pd.to_datetime(a.FECHA_DE_RECEPCION, dayfirst=True).dt.month <= 9]
    a['cell'] = (a.COORDENADA_REAL_X // 100).astype(int).astype(str) + '_' + (a.COORDENADA_REAL_Y // 100).astype(int).astype(str)
    rep = a[a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes']) & a.CATEGORIA_NIVEL2.isin(TYPE)]
    d, i = KD.query(rep[['COORDENADA_REAL_X', 'COORDENADA_REAL_Y']].values)
    TR[y] = i[d <= 15]
    OT[y] = a[~a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])].groupby('cell').size()
    print(y, 'tree reports matched:', len(TR[y]), f'({(d <= 15).mean():.0%})', flush=True)

# base model with 2025 (species, size, exposure)
tr = TR[2025]
sp = (pd.Series(t.ESPECIE.values[tr]).value_counts() / t.ESPECIE.value_counts()).reindex(t.ESPECIE).fillna(len(tr) / len(t)).values
sz = (pd.Series(t.alt_c.values[tr]).value_counts() / t.alt_c.value_counts()).reindex(t.alt_c).values
base_tree = sp * sz * np.sqrt(OT[2025].reindex(t.cell).fillna(0).values + 1)
cnt = {y: np.bincount(TR[y], minlength=len(t)) for y in TR}
C = pd.DataFrame({'cell': t.cell, 'base': base_tree, **{f'y{y}': cnt[y] for y in cnt}}).groupby('cell').agg(
    n=('base', 'size'), base=('base', 'sum'), **{f'y{y}': (f'y{y}', 'sum') for y in cnt})
C = C[C.n >= 10]
k = len(C) // 10
rng = np.random.default_rng(0); jit = rng.random(len(C)) * 1e-9
def cap(score): return C.y2026.iloc[np.argsort(-(score + jit))[:k]].sum() / C.y2026.sum()
def eb(years):
    h = sum(C[f'y{y}'] for y in years)
    e = C.base * h.sum() / C.base.sum()
    return C.base * (2 + h) / (2 + e)
print(f'\nZones: {len(C)}. 2026 reports captured by choosing 10% of the zones:')
CAPS['Base model'] = cap(C.base.values); print(f'  base model (species, size, exposure): {CAPS["Base model"]:.1%}')
for ys in [[2025], [2024, 2025], [2023, 2024, 2025], [2024], [2023]]:
    key = '+ reports ' + '-'.join(map(str, ys)); CAPS[key] = cap(eb(ys).values); print(f'  base + reports {"+".join(map(str, ys)):<15}: {CAPS[key]:.1%}')

# persistence by tree with different lags
print('\nRelative risk of a report in 2026 for trees with a report in the given year:')
got = cnt[2026] > 0
for y in [2025, 2024, 2023]:
    had = cnt[y] > 0
    only = had & (sum(cnt[z] for z in [2023, 2024, 2025] if z != y) == 0)
    print(f'  {y}: RR = {got[had].mean() / got[~had].mean():.1f}   (only in that year, no reports in the others: RR = {got[only].mean() / got[~had].mean():.1f})')
n_years = sum((cnt[y] > 0).astype(int) for y in [2023, 2024, 2025])
print('\nProbability of a report in 2026 by number of previous years with a report (2023 to 2025):')
for k_ in range(4):
    m = n_years == k_
    CAPS[f'tree_{k_}'] = [int(m.sum()), float(got[m].mean())]; print(f'  {k_} years: {m.sum():>7} trees, P(report 2026) = {got[m].mean():.2%}')

CAPS['n_zones'] = int(len(C)); CAPS['k_10pct'] = int(k)
json.dump(CAPS, open(RESULTS + ('persistence_madrid_jan_sep.json' if JAN_SEP else 'persistence_madrid.json'), 'w'), indent=1)
