"""Citizen tree reports (Madrid Avisa, January to August 2026) matched with the tree inventory.
Writes the relative report rate by species used by the simulator."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, RESULTS
import pandas as pd, numpy as np
from scipy.spatial import cKDTree
U = DATA_MAD
t = pd.read_csv(U + '300761-8-arbolado-especies-madrid.csv', sep=';', encoding='utf-8-sig', decimal=',', low_memory=False)
t['X'] = pd.to_numeric(t.X.astype(str).str.replace(',', '.'), errors='coerce'); t['Y'] = pd.to_numeric(t.Y.astype(str).str.replace(',', '.'), errors='coerce')
t = t[t.NUM_PARQUE.isna() & t.X.notna()].copy()           # street trees and district green areas (no historic or forest parks)
a = pd.read_csv(U + '212411-0-madrid-avisa-csv.csv', sep=';', encoding='utf-8-sig', low_memory=False)
a = a[a.COORDENADA_REAL_X.notna()]
TYPE = {'Arbol en mal estado': 'condition', 'Árbol': 'condition', 'Poda de árbol': 'pruning'}
rep = a[a.CATEGORIA_NIVEL2.isin(TYPE) & a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])].copy()
rep['type'] = rep.CATEGORIA_NIVEL2.map(TYPE)
rep['month'] = pd.to_datetime(rep.FECHA_DE_RECEPCION, dayfirst=True).dt.month
tree = cKDTree(t[['X', 'Y']].values)
d, idx = tree.query(rep[['COORDENADA_REAL_X', 'COORDENADA_REAL_Y']].values)
rep['dist'] = d; rep['tree_i'] = idx
print('Tree reports:', len(rep), rep.type.value_counts().to_dict())
print('Distance to the nearest tree (m): percentiles 50/75/90 =', np.percentile(d, [50, 75, 90]).round(1))
M = rep[rep.dist <= 15].copy()
print(f'Matched to a tree within 15 m: {len(M)} ({len(M)/len(rep):.0%})')
M['ESPECIE'] = t.ESPECIE.values[M.tree_i]; M['ALT'] = t.ALTURA_TOTAL.values[M.tree_i]

# 1) Seasonality
print('\nReports by month:'); print(rep.groupby(['month', 'type']).size().unstack().to_string())

# 2) Rate by species (reports per 1,000 trees, 8 months)
n_sp = t.ESPECIE.value_counts()
sp = M.groupby(['ESPECIE', 'type']).size().unstack(fill_value=0)
sp = sp.join(n_sp.rename('trees'), how='right').fillna(0)
sp = sp[sp.trees >= 5000]
tot = M.type.value_counts() / len(t) * 1000
for k in ['condition', 'pruning']:
    sp[f'{k}_x1000'] = sp[k] / sp.trees * 1000
    sp[f'{k}_rel'] = sp[f'{k}_x1000'] / tot[k]
print('\nBy species (5,000 trees or more). rel = rate relative to the city mean:')
print(sp.sort_values('condition_rel', ascending=False)[['trees', 'condition', 'condition_rel', 'pruning', 'pruning_rel']].round(2).to_string())

# 3) By size
t['alt_c'] = pd.cut(t.ALTURA_TOTAL, [0, 4, 8, 12, 16, 100])
M['alt_c'] = pd.cut(M.ALT, [0, 4, 8, 12, 16, 100])
sz = M.groupby(['alt_c', 'type'], observed=True).size().unstack().join(t.alt_c.value_counts().rename('trees'))
for k in ['condition', 'pruning']: sz[k + '_x1000'] = sz[k] / sz.trees * 1000
print('\nBy height (m):'); print(sz.round(2).to_string())

# 4) Spatial concentration: cells of 100 m, expected count from species, size and the reporting propensity of the zone
t['cell'] = (t.X // 100).astype(int).astype(str) + '_' + (t.Y // 100).astype(int).astype(str)
for df, xc, yc in [(M, 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y'), (a, 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y')]:
    df['cell'] = (df[xc] // 100).astype(int).astype(str) + '_' + (df[yc] // 100).astype(int).astype(str)
others = a[~a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])].groupby('cell').size()  # reporting propensity
for k in ['condition', 'pruning']:
    m_ = M[M.type == k]
    r_sp = (m_.groupby('ESPECIE').size() / n_sp).fillna(0)
    t['r'] = t.ESPECIE.map(r_sp).fillna(len(m_) / len(t))
    r_sz = (m_.groupby('alt_c', observed=True).size() / t.alt_c.value_counts()).fillna(0)
    t['r'] *= (t.alt_c.map(r_sz).astype(float).fillna(len(m_) / len(t)) / (len(m_) / len(t)))
    C = t.groupby('cell').agg(n=('r', 'size'), base=('r', 'sum'))
    C = C[C.n >= 10]
    C['others'] = others.reindex(C.index).fillna(0) + 1
    C['exp'] = C.base * C.others ** 0.5                      # exposure: more people, more reports
    C['obs'] = m_.groupby('cell').size().reindex(C.index).fillna(0)
    C['exp'] *= C.obs.sum() / C.exp.sum()
    # overdispersion: var/mean of (obs - exp) relative to Poisson
    disp = ((C.obs - C.exp) ** 2 / C.exp).sum() / (len(C) - 1)
    # share of reports in the 5% of cells with most reports, observed and simulated under Poisson
    rng = np.random.default_rng(0)
    top = lambda v: np.sort(v)[::-1][:max(1, len(v) // 20)].sum() / v.sum()
    sim = np.mean([top(rng.poisson(C.exp.values)) for _ in range(200)])
    print(f'\n[{k}] cells: {len(C)}  dispersion (1 = Poisson): {disp:.2f}  '
          f'share of the top 5% of cells: observed {top(C.obs.values):.0%}, expected if random {sim:.0%}')

# 5) Repetition: trees with more than one report
rep_t = M.groupby('tree_i').size()
print(f'\nTrees with a report: {len(rep_t)}; with 2 or more reports: {(rep_t >= 2).sum()} ({(rep_t >= 2).mean():.0%})')
sp.rename_axis('species').to_csv(RESULTS + 'reports_by_species.csv')
