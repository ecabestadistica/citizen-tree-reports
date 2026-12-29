"""Builds the tables of the paper (pruning rescheduling, chronic tree program and sensitivity in Moratalaz) from
results/original/simulation_summary.csv and, for Hortaleza (pruning policies), from results/original/hortaleza_replicates.jsonl
(earlier replicates of the same simulator). It also checks that the recomputed replicates reproduce the original summaries
in results/original/original_summaries/. No rounding."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import RESULTS
import json, numpy as np, pandas as pd
B = RESULTS
S = pd.read_csv(B + 'simulation_summary.csv'); R = pd.read_csv(B + 'simulation_replicates.csv')
base = (S.sig_tree == 1.3) & (S.haz_k == 1.4) & (S.insp_h == 1.5) & (S.insp_eff == 1.0)
def get(d, pol, ref='hybrid_0', mask=base):
    r = S[mask & (S.district == d) & (S.policy == pol) & (S.reference == ref)]
    return None if r.empty else dict(mean=float(r['mean'].iloc[0]), se=float(r.se.iloc[0]), n=int(r.n.iloc[0]))
# Hortaleza: earlier pruning replicates + recomputed hybrid_0 and fixed cycle (checks that hybrid_0 coincides)
H = pd.DataFrame([json.loads(l) for l in open(B + 'hortaleza_replicates.jsonl')]).pivot_table(index='seed', columns='policy', values='weighted_failures')
h0_new = R[(R.district == 'HORTALEZA') & (R.policy == 'hybrid_0') & (R.sig_tree == 1.3) & (R.haz_k == 1.4) & (R.insp_h == 1.5) & (R.insp_eff == 1.0)].set_index('seed').weighted_failures
chk_h = float(np.abs(H['hybrid_0'] - h0_new.reindex(H.index)).max())
def hort(pol):
    d = (H[pol] - H['hybrid_0']) / H['hybrid_0'] * 100
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), n=int(len(d)), source='hortaleza_replicates.jsonl')
POL = ['greedy_reports', 'hybrid_10', 'hybrid_20', 'oracle', 'fixed_2_years']
pruning = []
for d in ['MORATALAZ', 'SALAMANCA', 'CARABANCHEL', 'HORTALEZA', 'CHAMBERI']:
    for p in POL:
        v = hort(p) if (d == 'HORTALEZA' and p != 'fixed_2_years') else {**get(d, p), 'source': 'simulation_summary.csv'}
        pruning.append(dict(district=d, policy=p, reference='hybrid_0', **v))
pruning = pd.DataFrame(pruning); pruning.to_csv(B + 'table_pruning.csv', index=False)
chron = []
for d, pols in [('MORATALAZ', ['chronic_5', 'chronicbase_5', 'chronic_10', 'chronicbase_10']), ('SALAMANCA', ['chronic_5', 'chronicbase_5']),
                ('HORTALEZA', ['chronic_5', 'chronicbase_5']), ('CARABANCHEL', ['chronic_10', 'chronicbase_10']),
                ('CHAMBERI', ['chronic_5', 'chronicbase_5', 'chronic_10', 'chronicbase_10'])]:
    for p in pols: chron.append(dict(district=d, policy=p, reference='hybrid_0', **get(d, p)))
chron = pd.DataFrame(chron); chron.to_csv(B + 'table_chronic_program.csv', index=False)
sens = []
for lab, m, pol in [('K=0.8', (S.haz_k == 0.8), 'chronic_5'), ('K=1.4', base, 'chronic_5'), ('K=2.0', (S.haz_k == 2.0), 'chronic_5'),
                    ('sigma=1.0', (S.sig_tree == 1.0), 'chronic_5'), ('sigma=1.3', base, 'chronic_5'), ('sigma=1.5', (S.sig_tree == 1.5), 'chronic_5'),
                    ('INSP_H=1.5 (program 10%)', base, 'chronic_10'), ('INSP_H=3.0 (program 10%)', (S.insp_h == 3.0), 'chronic_10'),
                    ('INSP_EFF=1.0 (program 10%)', base, 'chronic_10'), ('INSP_EFF=0.5 (program 10%)', (S.insp_eff == 0.5), 'chronic_10')]:
    sens.append(dict(assumption=lab, policy=pol, **get('MORATALAZ', pol, mask=m)))
sens = pd.DataFrame(sens); sens.to_csv(B + 'table_sensitivity_moratalaz.csv', index=False)
# check against the original summaries (values rounded to 2 decimals by sim_madrid_v2.py)
chk = []
for f, ref in [('results_hybrid.jsonl', 'fixed_2_years'), ('results_chronic.jsonl', 'hybrid_0'), ('results_robustness.jsonl', 'hybrid_0')]:
    for l in open(B + 'original_summaries/' + f):
        o = json.loads(l)
        m = (S.district == o['district']) & (S.sig_tree == o.get('sig_tree', 1.3)) & (S.haz_k == o.get('haz_k', 1.4)) & (S.insp_h == o.get('insp_h', 1.5)) & (S.insp_eff == o.get('insp_eff', 1.0)) & (S.reference == ref)
        for p, v in o.items():
            if not isinstance(v, list): continue
            r = S[m & (S.policy == p)]
            # the original summaries with n=5 use seeds 0 to 4; if the recomputed one has 10 seeds, it is recomputed with 0 to 4
            n_orig = o.get('n', 5)
            if r.empty: chk.append(dict(file=f, district=o['district'], policy=p, original=v, recomputed=None)); continue
            ps = json.loads(r.by_seed.iloc[0]); sd = json.loads(r.seeds.iloc[0])
            dd = np.array([x for x, s in zip(ps, sd) if s < n_orig])
            rec = [round(float(dd.mean()), 2), round(float(dd.std(ddof=1) / np.sqrt(len(dd))), 2)]
            chk.append(dict(file=f, district=o['district'], config={k: o.get(k) for k in ['sig_tree', 'haz_k', 'insp_h', 'insp_eff', 'n']}, policy=p, original=v, recomputed=rec, matches=rec == v))
json.dump(dict(max_diff_hybrid0_hortaleza_original_vs_recomputed=chk_h, comparison=chk), open(B + 'simulator_reproducibility_check.json', 'w'), indent=1, default=str)
print('Hortaleza hybrid_0 maximum difference:', chk_h)
print(pd.DataFrame(chk)[['file', 'district', 'policy', 'original', 'recomputed', 'matches']].to_string())
print(pruning.to_string()); print(chron.to_string()); print(sens.to_string())
