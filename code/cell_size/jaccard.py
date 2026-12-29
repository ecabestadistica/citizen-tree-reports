"""Jaccard index between the list of chronic trees with cells of 50 or 200 m and the list with cells of 100 m (Table S1).
Runs after cell_size_madrid.py and cell_size_ny.py with the three sizes.
With NY_ONLY=1 it computes New York only and writes jaccard_ny.jsonl."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import WORK_MAD, WORK_NY, RESULTS
import json, numpy as np
out = []
NY_ONLY = _os.environ.get('NY_ONLY') == '1'
for city, w in ((('New York', WORK_NY),) if NY_ONLY else (('Madrid', WORK_MAD), ('New York', WORK_NY))):
    b = np.load(w + 'chronic_100.npy')
    for s in (50, 200):
        a = np.load(w + f'chronic_{s}.npy')
        out.append(dict(city=city, cell_m=s, chronic=int(a.sum()), chronic_100=int(b.sum()),
                        jaccard_with_100=round(float((a & b).sum() / (a | b).sum()), 3)))
        print(out[-1])
with open(RESULTS + ('jaccard_ny.jsonl' if NY_ONLY else 'jaccard_cells.jsonl'), 'w') as fh:
    for o in out: fh.write(json.dumps(o, ensure_ascii=False) + '\n')
