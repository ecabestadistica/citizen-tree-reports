"""Recovery table from results/original/recovery.json (output of recovery.py).
Simple means over replicates, without rounding, and the number of replicates by scenario. It does not simulate again."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import RESULTS
import json, numpy as np, pandas as pd
r = json.load(open(RESULTS + 'recovery.json'))
F = {'sigma_theta_true': lambda x: x['sigma_theta_true'], 'sigma_theta_estimated': lambda x: x['sigma_theta_estimated'],
     'corr_frailty_all': lambda x: x['corr_frailty_all'], 'corr_frailty_with_report': lambda x: x['corr_frailty_with_report'],
     'corr_zone_propensity': lambda x: x['corr_zone_propensity'], 'corr_zone_transient': lambda x: x['corr_zone_transient'],
     'chronic_flagged': lambda x: x['chronic_flagged'], 'precision_chronic': lambda x: x['precision_chronic'], 'precision_random': lambda x: x['precision_random']}
for lab in ['OR_all_detected', 'OR_detected_without_report']:
    for c in ['frailty', 'propensity', 'transient']:
        F[f'{lab}_{c}'] = (lambda lab, c: lambda x: x[lab][c][0])(lab, c)
rows = []
for sc, reps in r.items():
    row = {'scenario': sc, 'n_replicates': len(reps), 'hyper_by_replicate': json.dumps([x['hyper'] for x in reps])}
    for k, f in F.items():
        v = [f(x) for x in reps]; row[k] = float(np.mean(v)); row[k + '_by_replicate'] = json.dumps(v)
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(RESULTS + 'table_recovery.csv', index=False)
print(T[['scenario', 'n_replicates'] + list(F)].T.to_string())
