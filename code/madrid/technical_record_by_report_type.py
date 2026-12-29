"""Are reports of a tree in poor condition (and not pruning requests) related to the technical assessment?"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_MAD, WORK_MAD, RESULTS
import numpy as np, pandas as pd, json
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf, statsmodels.api as sm

def fit_logit(formula, data, maxiter):
    """Logit by Newton. If Newton fails or does not converge, which happens when a group has very few events,
    the same logit is fitted as a binomial GLM by IRLS, which converges in these cases."""
    try:
        m = smf.logit(formula, data=data).fit(disp=0, maxiter=maxiter)
        if m.mle_retvals['converged']:
            return m
    except np.linalg.LinAlgError:
        pass
    return smf.glm(formula, data=data, family=sm.families.Binomial()).fit(maxiter=maxiter)
U = DATA_MAD
d = np.load(WORK_MAD + 'mats_madrid.npz', allow_pickle=True)
KD = cKDTree(np.c_[d['X'], d['Y']]); N = len(d['X'])
F = {2023: ('212411-22-madrid-avisa-csv-2023.csv', 'latin1'), 2024: ('212411-19-madrid-avisa-csv-2024.csv', 'utf-8-sig'), 2025: ('212411-45-madrid-avisa-csv-2025.csv', 'utf-8-sig')}
CON = np.zeros((N, 3)); PRU = np.zeros((N, 3))
for j, (y, (f, enc)) in enumerate(F.items()):
    a = pd.read_csv(U + f, sep=';', encoding=enc, low_memory=False, usecols=['CATEGORIA_NIVEL1', 'CATEGORIA_NIVEL2', 'FECHA_DE_RECEPCION', 'COORDENADA_REAL_X', 'COORDENADA_REAL_Y']).dropna(subset=['COORDENADA_REAL_X'])
    a = a[(pd.to_datetime(a.FECHA_DE_RECEPCION, dayfirst=True).dt.month <= 9) & a.CATEGORIA_NIVEL1.isin(['Arboles y parques', 'Zonas verdes'])]
    for lab, M, cats in [('condition', CON, ['Arbol en mal estado', 'Árbol']), ('pruning', PRU, ['Poda de árbol'])]:
        s = a[a.CATEGORIA_NIVEL2.isin(cats)]
        dd, ii = KD.query(s[['COORDENADA_REAL_X', 'COORDENADA_REAL_Y']].values)
        M[np.unique(ii[dd <= 15]), j] = 1
    print(y, 'ok', flush=True)
det = pd.read_pickle(WORK_MAD + 'technical_record.pkl').drop_duplicates('ASSETNUM').set_index('ASSETNUM')
a = pd.DataFrame({'asset': d['assetnum'], 'gen': d['gen'], 'alt_c': d['alt_c'], 'dist': d['district']}).join(det[['VITALIDAD', 'ESTADO_GENERAL', 'EDAD_RELATIVA']], on='asset')
a['age'] = a.EDAD_RELATIVA.fillna('NA')
a['n_cond'] = np.minimum(CON.sum(1), 2).astype(int); a['n_prun'] = np.minimum(PRU.sum(1), 2).astype(int)
a = a.dropna(subset=['ESTADO_GENERAL', 'VITALIDAD'])
a['deteriorated'] = a.ESTADO_GENERAL.isin(['ENFERMO', 'MORIBUNDO', 'MUERTO']).astype(int)
a['dead_dying'] = a.ESTADO_GENERAL.isin(['MORIBUNDO', 'MUERTO']).astype(int)
a['low_vit'] = (a.VITALIDAD == 'BAJA').astype(int)
print('\nRaw percentages by years with a report of POOR CONDITION (0/1/2+):')
print((a.groupby('n_cond')[['deteriorated', 'dead_dying', 'low_vit']].mean() * 100).round(2).to_string())
print('Raw percentages by years with a PRUNING request (0/1/2+):')
print((a.groupby('n_prun')[['deteriorated', 'dead_dying', 'low_vit']].mean() * 100).round(2).to_string())
out = {}
for y in ['deteriorated', 'dead_dying', 'low_vit']:
    m = fit_logit(f'{y} ~ C(n_cond) + C(n_prun) + C(gen) + C(alt_c) + C(age)', a, 300)
    ci = m.conf_int(0.10)
    out[y] = {k: [round(float(np.exp(m.params[k])), 2), round(float(np.exp(ci.loc[k, 0])), 2), round(float(np.exp(ci.loc[k, 1])), 2)] for k in ['C(n_cond)[T.1]', 'C(n_cond)[T.2]', 'C(n_prun)[T.1]', 'C(n_prun)[T.2]']}
    print(y, out[y], flush=True)
json.dump(out, open(RESULTS + 'technical_record_by_report_type.json', 'w'), indent=1)
