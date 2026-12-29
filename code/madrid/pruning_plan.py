"""Madrid pruning plan 2025-2026 and citizen reports.
(A) Which streets and species does the plan target? (B) Do reports fall after pruning? (difference in differences)
(C) Control for regression to the mean."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD
import pandas as pd, numpy as np, re, unicodedata
U = DATA_MAD
def norm(s):
    s = str(s).replace('\xa0', ' ')
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'\(.*?\)', ' ', s)
    s = re.sub(r'^\s*\d+\.?', ' ', s)
    # Spanish street types and articles removed from street names
    s = re.sub(r'\b(calle|avenida|avda|av|paseo|pº|po|plaza|pza|ronda|glorieta|camino|carretera|travesia|via|c/|de la|de los|de las|del|de|la|el|los|las)\b', ' ', s)
    s = re.sub(r'[^a-z ]', ' ', s)
    return ' '.join(s.split())
def ndist(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z]', '', s)
p = pd.read_csv(U + '300142-1-poda-arbolado-plan2025-2026.csv', sep=';', encoding='utf-8-sig').iloc[:, :7]
p.columns = ['dnum', 'district', 'type', 'loc', 'species', 'action', 'units']
p['units'] = pd.to_numeric(p.units, errors='coerce').fillna(0)
p['act'] = p.action.str.lower().str.strip()
print('Plan 2025-2026:', int(p.units.sum()), 'trees in', len(p), 'lines;', p.groupby('type').units.sum().to_dict())
print((p.groupby('act').units.sum() / p.units.sum()).round(3).sort_values(ascending=False).to_string())
# species of the plan and of the inventory
t = pd.read_csv(U + '300761-8-arbolado-especies-madrid.csv', sep=';', encoding='utf-8-sig', usecols=['NUM_PARQUE', 'ESPECIE'], dtype=str)
t = t[t.NUM_PARQUE.isna()]
genus = lambda s: str(s).replace('UPU', '').strip(' -').split('(')[-1].split()[0].capitalize() if s == s else ''
p['gen'] = [('Ulmus pumila' if 'pumila' in str(e).lower() else genus(e)) for e in p.species]
t['gen'] = [('Ulmus pumila' if 'pumila' in str(e).lower() else str(e).split()[0].capitalize()) for e in t.ESPECIE]
sp = pd.DataFrame({'plan': p.groupby('gen').units.sum() / p.units.sum(), 'inventory': t.gen.value_counts(normalize=True)}).fillna(0)
sp['ratio'] = sp.plan / sp.inventory
print('\nSpecies most present in the plan (share in the plan / share in the inventory):')
print(sp.sort_values('plan', ascending=False).head(10).round(3).to_string())

# reports by street
def load(f, y):
    a = pd.read_csv(U + f, sep=';', encoding='utf-8-sig', low_memory=False,
                    usecols=['FECHA_DE_RECEPCION', 'CATEGORIA_NIVEL1', 'CATEGORIA_NIVEL2', 'NOMBRE_DE_VIAL', 'DISTRITO'])
    a['month'] = pd.to_datetime(a.FECHA_DE_RECEPCION, dayfirst=True).dt.month
    a = a[a.month <= 9]
    a['tree'] = a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes']) & a.CATEGORIA_NIVEL2.isin(['Arbol en mal estado', 'Árbol', 'Poda de árbol'])
    a['key'] = a.DISTRITO.map(ndist) + '|' + a.NOMBRE_DE_VIAL.map(norm)
    g = a.groupby('key').agg(tree=('tree', 'sum'), tot=('tree', 'size'))
    g.columns = [f'tree{y}', f'tot{y}']
    return g
G = load('212411-45-madrid-avisa-csv-2025.csv', 2025).join(load('212411-0-madrid-avisa-csv.csv', 2026), how='outer').fillna(0)
st = p[p.type == 'AV'].copy()   # street trees
st['key'] = st.district.map(ndist) + '|' + st['loc'].map(norm)
fix = {'puentevallecas': 'puentedevallecas', 'moncloaaravaca': 'moncloaaravaca', 'fuencarralelpardo': 'fuencarralelpardo'}
st['key'] = st.key.str.replace(r'^[a-z]+', lambda m: fix.get(m.group(0), m.group(0)), regex=True)
plan_keys = set(st.key)
G['plan'] = G.index.isin(plan_keys)
print(f'\nStreets in the plan: {len(plan_keys)}; found in the reports: {G.plan.sum()} ({G.plan.sum()/len(plan_keys):.0%})')
# (A) targeting: previous tree reports (January to September 2025) by street, controlling for all reports
H = G[G.tot2025 >= 20].copy()
H['rate25'] = H.tree2025 / H.tot2025
print('\n(A) Streets with 20 or more reports of any type in January to September 2025:')
print(H.groupby('plan').agg(streets=('rate25', 'size'), with_tree_report=('tree2025', lambda x: (x > 0).mean()),
                            tree_reports_per_100=('rate25', lambda x: 100 * x.mean())).round(3).to_string())
# (B) difference in differences: tree reports 2026 versus 2025 (January to September), plan streets versus the rest
for lab, sub in [('all (20 or more reports in total)', H)]:
    r = sub.groupby('plan')[['tree2025', 'tree2026', 'tot2025', 'tot2026']].sum()
    r['change_tree'] = r.tree2026 / r.tree2025 - 1
    r['change_tot'] = r.tot2026 / r.tot2025 - 1
    print(f'\n(B) {lab}:'); print(r.round(3).to_string())
    did = (r.loc[True, 'tree2026'] / r.loc[True, 'tree2025']) / (r.loc[False, 'tree2026'] / r.loc[False, 'tree2025'])
    rng = np.random.default_rng(0); bs = []
    pl, npl = sub[sub.plan], sub[~sub.plan]
    for _ in range(1000):
        a_ = pl.sample(len(pl), replace=True, random_state=rng.integers(1e9)); b_ = npl.sample(len(npl), replace=True, random_state=rng.integers(1e9))
        bs.append((a_.tree2026.sum() / a_.tree2025.sum()) / (b_.tree2026.sum() / b_.tree2025.sum()))
    print(f'DiD ratio (plan versus rest) = {did:.2f}  90% CI [{np.percentile(bs,5):.2f}, {np.percentile(bs,95):.2f}]')

# (C) control for regression to the mean: compare with streets outside the plan with the same level of reports in 2025
H['b_tree'] = pd.cut(H.tree2025, [-1, 0, 1, 2, 4, 9, 1e9]).astype(str)
H['b_tot'] = pd.qcut(H.tot2025, 4, labels=False, duplicates='drop').astype(str)
H['stratum'] = H.b_tree + '|' + H.b_tot
def matched(Hs):
    ctrl = Hs[~Hs.plan].groupby('stratum').agg(a25=('tree2025', 'sum'), a26=('tree2026', 'sum'))
    ctrl['r'] = (ctrl.a26 + 0.5) / (ctrl.a25 + 0.5)
    pl = Hs[Hs.plan].copy()
    # expected 2026 reports in plan streets: 2025 reports x change in the control streets of the same stratum
    m = ctrl.r.reindex(pl.stratum).values
    pl['exp26'] = pl.tree2025 * m
    # strata with 0 reports in 2025: use the 2026 rate per street of the controls
    z = Hs[~Hs.plan].groupby('stratum').tree2026.mean().reindex(pl.stratum).values
    pl.loc[pl.tree2025 == 0, 'exp26'] = z[pl.tree2025.values == 0]
    return pl.tree2026.sum() / pl.exp26.sum()
est = matched(H)
rng = np.random.default_rng(1); bs = []
for _ in range(500):
    bs.append(matched(H.sample(len(H), replace=True, random_state=rng.integers(1e9))))
print(f'\n(C) 2026 reports in plan streets / expected from control streets with the same level of reports in 2025: '
      f'{est:.2f}  90% CI [{np.percentile(bs,5):.2f}, {np.percentile(bs,95):.2f}]')
