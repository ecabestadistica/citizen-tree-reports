"""Summarizes the replicates of the two additional simulations: percentage change of the weighted failures of each policy relative to
the budget-balanced fixed cycle (hybrid_0), mean and standard error over the paired seeds.
  results/sim_transient_zone/*.jsonl    -> results/sim_transient_zone/summary.csv    (Table S8, zone frailty with sigma_c = 0.34)
  results/sim_report_scenarios/*.jsonl  -> results/sim_report_scenarios/summary.csv  (Table S13, reports that depart from risk)"""
import os as _os, sys as _sys, glob, json
import numpy as np, pandas as pd
ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
RES = _os.environ.get('TREES_RESULTS', _os.path.join(ROOT, 'results'))
for sub, keys in [('sim_transient_zone', ['district']), ('sim_report_scenarios', ['district', 'scenario'])]:
    files = glob.glob(_os.path.join(RES, sub, '*.jsonl'))
    if not files: continue
    R = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
    W = R.pivot_table(index=keys + ['seed'], columns='policy', values='weighted_failures')
    out = []
    for k, g in W.groupby(level=list(range(len(keys)))):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for p in g.columns:
            if p == 'hybrid_0' or g[p].isna().all(): continue
            x = (g[p] - g['hybrid_0']) / g['hybrid_0'] * 100
            row[p] = round(float(x.mean()), 1); row[p + '_se'] = round(float(x.std(ddof=1) / np.sqrt(len(x))), 1)
        out.append(row)
    T = pd.DataFrame(out); T.to_csv(_os.path.join(RES, sub, 'summary.csv'), index=False)
    print(T.to_string())
