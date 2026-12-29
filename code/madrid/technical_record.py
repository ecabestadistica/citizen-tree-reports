"""Validation in Madrid with the municipal technical assessment (VITALIDAD and ESTADO_GENERAL, record of 12/01/2026)
against the report history 2023 to 2025 and the model components estimated with 2023 to 2025.
Saves 90% intervals of the analysis by report year, the number of trees of each analysis and unrounded values for the chronic trees."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_MAD, RESULTS
import numpy as np, pandas as pd, json
import statsmodels.formula.api as smf, statsmodels.api as sm
from scipy.stats import gamma as G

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
d = np.load(WORK_MAD + 'mats_madrid.npz', allow_pickle=True)
R = d['R']; grp = d['grp'].copy(); grp[grp < 0] = grp.max() + 1
cell = np.load(WORK_MAD + 'cells_mad.npz')['c100']; expo = np.load(WORK_MAD + 'cells_mad.npz')['e100']
N = len(R); NC = cell.max() + 1; NG = grp.max() + 1
det = pd.read_pickle(WORK_MAD + 'technical_record.pkl')
det = det.drop_duplicates('ASSETNUM').set_index('ASSETNUM')
a = pd.DataFrame({'asset': d['assetnum'], 'gen': d['gen'], 'alt_c': d['alt_c'], 'dist': d['district']})
a = a.join(det[['VITALIDAD', 'ESTADO_GENERAL', 'EDAD_RELATIVA']], on='asset')
print(f'Trees in the model: {N}; with a technical record: {a.VITALIDAD.notna().mean():.1%} (vitality), {a.ESTADO_GENERAL.notna().mean():.1%} (condition)')
OUT = {'coverage_vitality': float(a.VITALIDAD.notna().mean()), 'coverage_condition': float(a.ESTADO_GENERAL.notna().mean())}
a['low_vit'] = (a.VITALIDAD == 'BAJA').astype(float)
a['deteriorated'] = a.ESTADO_GENERAL.isin(['ENFERMO', 'MORIBUNDO', 'MUERTO']).astype(float)
a['not_healthy'] = (a.ESTADO_GENERAL != 'SANO').astype(float)
a.loc[a.VITALIDAD.isna(), 'low_vit'] = np.nan; a.loc[a.ESTADO_GENERAL.isna(), ['deteriorated', 'not_healthy']] = np.nan
a['n_rep'] = R[:, :3].sum(1).astype(int)                     # years with a report 2023 to 2025 (before the record)
a['age'] = a.EDAD_RELATIVA.fillna('NA')
a['expo'] = np.log1p(expo[cell] / np.bincount(cell, minlength=NC)[cell])
a['cell'] = cell
# ---------- 1) descriptive
tab = a.groupby('n_rep').agg(trees=('low_vit', 'size'), low_vit=('low_vit', 'mean'), not_healthy=('not_healthy', 'mean'), deteriorated=('deteriorated', 'mean'))
print('\n1) Condition by years with a report in 2023 to 2025:'); print((tab.assign(low_vit=tab.low_vit * 100, not_healthy=tab.not_healthy * 100, deteriorated=tab.deteriorated * 100)).round(2).to_string())
OUT['descriptive'] = tab.reset_index().to_dict('records')
# ---------- 2) adjusted for species, height, relative age, exposure and district
OUT['OR_years'] = {}
for y in ['low_vit', 'deteriorated', 'not_healthy']:
    m = fit_logit(f'{y} ~ C(n_rep) + C(gen) + C(alt_c) + C(age) + expo + C(dist)', a.dropna(subset=[y]), 200)
    ci = m.conf_int(0.10)
    OUT['OR_years'][y] = {k: [round(float(np.exp(m.params[f'C(n_rep)[T.{k}]'])), 2), round(float(np.exp(ci.loc[f'C(n_rep)[T.{k}]', 0])), 2), round(float(np.exp(ci.loc[f'C(n_rep)[T.{k}]', 1])), 2)] for k in [1, 2, 3]}
    print(f'2) Adjusted OR ({y}) by years with a report 1/2/3:', OUT['OR_years'][y])
# ---------- 3) model components with data 2023 to 2025 (Madrid hyperparameters)
a_rho, a_phi, a_th, om = 2, 8, 0.2, 0.0
t = 2
br = np.bincount(grp, R[:, :t + 1].sum(1), NG) / np.maximum(np.bincount(grp, minlength=NG) * (t + 1), 1); base = br[grp]
E = np.stack([base * R[:, s].sum() / base.sum() for s in range(t + 1)], 1); Ri = R[:, :t + 1]
Oc = np.array([np.bincount(cell, Ri[:, s], NC) for s in range(t + 1)]).T; Ec = np.array([np.bincount(cell, E[:, s], NC) for s in range(t + 1)]).T
rho = (a_rho + Oc.sum(1)[cell] - Ri.sum(1)) / (a_rho + Ec.sum(1)[cell] - E.sum(1))
w = om ** np.arange(t, -1, -1)
phi = (a_phi + (Oc * w).sum(1)[cell] - (Ri * w).sum(1)) / (a_phi + ((Ec * w).sum(1)[cell] - (E * w).sum(1)) * rho)
th = (a_th + Ri.sum(1)) / (a_th + E.sum(1) * rho)
for k, v in [('z_tree', np.log(th)), ('z_prop', np.log(rho)), ('z_trans', np.log(phi))]: a[k] = (v - v.mean()) / v.std()
OUT['OR_components'] = {}
for y in ['low_vit', 'deteriorated', 'not_healthy']:
    m = fit_logit(f'{y} ~ z_tree + z_prop + z_trans + C(gen) + C(alt_c) + C(age) + C(dist)', a.dropna(subset=[y]), 200)
    ci = m.conf_int(0.10)
    OUT['OR_components'][y] = {k: [round(float(np.exp(m.params[k])), 2), round(float(np.exp(ci.loc[k, 0])), 2), round(float(np.exp(ci.loc[k, 1])), 2)] for k in ['z_tree', 'z_prop', 'z_trans']}
    print(f'3) OR per standard deviation ({y}):', OUT['OR_components'][y])
# ---------- 4) chronic trees estimated ONLY with 2023 to 2025 (before the record)
p3 = G.sf(3, a_th + Ri.sum(1), scale=1 / (a_th + E.sum(1) * rho)); a['chronic'] = (p3 > 0.8).astype(int)
OUT['n_chronic_2023_2025'] = int(a.chronic.sum())
c = a.groupby('chronic')[['low_vit', 'deteriorated', 'not_healthy']].mean() * 100
print(f'\n4) Chronic trees (2023 to 2025): {a.chronic.sum()}'); print(c.round(2).to_string())
# comparison with trees of the same species, height and age (direct standardization)
a['stratum'] = a.gen.astype(str) + '_' + a.alt_c.astype(str) + '_' + a.age
ref = a[a.chronic == 0].groupby('stratum')[['low_vit', 'deteriorated', 'not_healthy']].mean()
exp_ = ref.reindex(a.loc[a.chronic == 1, 'stratum']).mean() * 100
print('   expected in comparable trees (same species, height and age):', exp_.round(2).to_dict())
OUT['chronic'] = {'observed': c.loc[1].round(2).to_dict(), 'expected_comparable': exp_.round(2).to_dict()}
OUT['chronic_unrounded'] = {'observed_pct': c.loc[1].to_dict(), 'expected_comparable_pct': exp_.to_dict(),
    'n_with_record': {k: int(a.loc[a.chronic == 1, k].notna().sum()) for k in ['low_vit', 'deteriorated', 'not_healthy']}}
# ---------- 5) an artifact of record updates? reports only in 2023 versus only in 2025
only = {y: (R[:, y - 2023] > 0) & (R[:, :3].sum(1) == 1) for y in [2023, 2024, 2025]}
OUT['by_report_year'] = {}
for y, msk in only.items():
    sub = a[msk | (a.n_rep == 0)].copy(); sub['has'] = msk[msk | (a.n_rep == 0)].astype(int)
    res = {}
    for yy in ['low_vit', 'deteriorated']:
        m = fit_logit(f'{yy} ~ has + C(gen) + C(alt_c) + C(age) + expo + C(dist)', sub.dropna(subset=[yy]), 200)
        ci_ = m.conf_int(0.10)
        res[yy] = round(float(np.exp(m.params['has'])), 2)
        res[yy + '_CI90'] = [round(float(np.exp(ci_.loc['has', 0])), 2), round(float(np.exp(ci_.loc['has', 1])), 2)]
        res[yy + '_n_with_report'] = int(sub.dropna(subset=[yy]).has.sum()); res[yy + '_n_total'] = int(len(sub.dropna(subset=[yy])))
    OUT['by_report_year'][y] = res
    print(f'5) Report ONLY in {y} (versus none): adjusted OR', res)
json.dump(OUT, open(RESULTS + 'technical_record.json', 'w'), indent=1, default=float)
