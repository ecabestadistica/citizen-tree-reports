"""Simulation tables from the individual replicates (results/original/sim_replicates_*.jsonl, written by run_replicates.py
and sim_madrid_v2.py). For each policy: percentage change of the weighted failures relative to the reference, paired by seed,
d = (p - ref) / ref * 100, with the mean, standard error = sd(ddof=1)/sqrt(n) and n, as in sim_madrid_v2.py.
No rounding in the CSV files."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import RESULTS
import json, glob, numpy as np, pandas as pd
rows = []
for f in sorted(glob.glob(RESULTS + 'sim_replicates_*.jsonl')):
    rows += [json.loads(l) for l in open(f)]
R = pd.DataFrame(rows).drop_duplicates(['district', 'sig_tree', 'haz_k', 'insp_h', 'insp_eff', 'seed', 'policy'])
CFG = ['district', 'sigma', 'reports', 'sig_tree', 'haz_k', 'insp_h', 'insp_eff']
def summary(sub, ref, pols, seeds=None):
    w = sub.pivot_table(index='seed', columns='policy', values='weighted_failures')
    if seeds is not None: w = w.loc[[s for s in seeds if s in w.index]]
    out = {}
    for p in pols:
        if p not in w or ref not in w: continue
        ok = w[[p, ref]].dropna()
        d = (ok[p] - ok[ref]) / ok[ref] * 100
        out[p] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None, n=int(len(d)),
                      seeds=[int(s) for s in ok.index], by_seed=[float(x) for x in d])
    return out
res = []
for cfg, sub in R.groupby(CFG):
    c = dict(zip(CFG, cfg))
    for ref in ['hybrid_0', 'fixed_2_years']:
        pols = sorted(set(sub.policy) - {ref})
        for p, v in summary(sub, ref, pols).items():
            res.append({**c, 'reference': ref, 'policy': p, **{k: v[k] for k in ['mean', 'se', 'n']}, 'seeds': v['seeds'], 'by_seed': v['by_seed']})
T = pd.DataFrame(res)
T.to_csv(RESULTS + 'simulation_summary.csv', index=False)
R.sort_values(CFG + ['policy', 'seed']).to_csv(RESULTS + 'simulation_replicates.csv', index=False)
print(T[T.reference == 'hybrid_0'].drop(columns=['seeds', 'by_seed']).round(3).to_string())
