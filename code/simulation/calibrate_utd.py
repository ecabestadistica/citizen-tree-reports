"""Calibration of crown growth and heterogeneity with the Urban Tree Database (USDA).
Regions with a climate similar to Madrid: Inland Valleys, Sacramento Valley, Interior West, Temperate Interior West."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_UTD, RESULTS
import pandas as pd, numpy as np
d = pd.read_csv(DATA_UTD + 'TS3_Raw_tree_data.csv', encoding='latin1')
R = ['InlVal', 'SacVal', 'InterW', 'TpIntW']
d = d[d.Region.isin(R) & (d.Age >= 3) & (d['AvgCdia (m)'] > 0)].copy()
d['genus_sp'] = d.ScientificName.str.split().str[:2].str.join(' ')
MAP = {  # UTD species -> group of the simulator
 'Platanus x': 'Platanus', 'Ulmus pumila': 'Ulmus pumila', 'Robinia pseudoacacia': 'Robinia',
 'Celtis sinensis': 'Celtis', 'Celtis occidentalis': 'Celtis', 'Pyrus calleryana': 'Pyrus',
 'Fraxinus angustifolia': 'Fraxinus', 'Gleditsia triacanthos': 'Gleditsia', 'Koelreuteria paniculata': 'Koelreuteria',
 'Pistacia chinensis': 'Pistacia', 'Prunus cerasifera': 'Prunus', 'Acer saccharinum': 'Acer', 'Acer platanoides': 'Acer',
 'Quercus ilex': 'Quercus ilex', 'Zelkova serrata': 'Zelkova', 'Ulmus parvifolia': 'Ulmus parvifolia',
 'Lagerstroemia indica': 'Lagerstroemia', 'Catalpa speciosa': 'Catalpa', 'Tilia americana': 'Tilia',
}
d['group'] = d.genus_sp.map(MAP)
d = d[d.group.notna()]
rows, resid = [], []
for (g, r), s in d.groupby(['group', 'Region']):
    if len(s) < 20: continue
    x = np.log(s.Age.values + 1.0); y = np.log(s['AvgCdia (m)'].values)
    X = np.c_[np.ones_like(x), x, x**2]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    sig = 1.4826 * np.median(np.abs(e - np.median(e)))       # robust SD
    def cdia(a): t = np.log(a + 1); return np.exp(beta[0] + beta[1]*t + beta[2]*t*t)
    rad = {a: (cdia(a + 1) - cdia(a)) / 2 for a in (10, 20, 30)}  # radial growth, m/year
    rows.append(dict(group=g, region=r, n=len(s), sigma_log=sig,
                     radial_10=rad[10], radial_20=rad[20], radial_30=rad[30], cdia_20=cdia(20)))
    t = s[['Region', 'City', 'street', 'Park/Street']].copy(); t['e'] = e / sig; t['e_raw'] = e
    resid.append(t)
res = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(res.round(3).to_string(index=False))
agg = res.groupby('group').apply(lambda t: pd.Series(dict(
    n=t.n.sum(), sigma=np.average(t.sigma_log, weights=t.n), radial_20=np.average(t.radial_20, weights=t.n))))
print('\nBy group (weighted mean over regions):'); print(agg.sort_values('radial_20', ascending=False).round(3))
print('\nGlobal sigma (median over species and regions):', round(res.sigma_log.median(), 3),
      ' interquartile range:', res.sigma_log.quantile([.25, .75]).round(3).tolist())
# decomposition of the residuals within and between streets (street trees with a street name only)
E = pd.concat(resid)
E = E[(E['Park/Street'] == 'Street') & (E.street.astype(str) != '-1')]
E['key'] = E.City + '|' + E.street.astype(str)
cnt = E.key.value_counts(); E = E[E.key.isin(cnt[cnt >= 2].index)]
k = E.groupby('key').e_raw
n_i = k.size(); m_i = k.mean(); N = len(E); G = len(n_i)
ssw = ((E.e_raw - E.key.map(m_i))**2).sum(); msw = ssw / (N - G)
ssb = (n_i * (m_i - E.e_raw.mean())**2).sum(); msb = ssb / (G - 1)
n0 = (N - (n_i**2).sum() / N) / (G - 1)
var_b = max((msb - msw) / n0, 0)
print(f'\nResiduals in streets with 2 or more trees: {N} trees in {G} streets')
print(f'Variance between streets {var_b:.3f}, within streets {msw:.3f}, ICC = {var_b/(var_b+msw):.2f}')
res.to_csv(RESULTS + 'utd_by_species_region.csv', index=False)
agg.to_csv(RESULTS + 'utd_by_group.csv')
