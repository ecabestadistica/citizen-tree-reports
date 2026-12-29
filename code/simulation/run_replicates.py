"""Runs the simulator replicate by replicate and appends each result (exposure-weighted failures per year) as soon as it finishes.
Usage: python3 run_replicates.py QUEUE.txt OUTPUT.jsonl [scenarios]
Each line of QUEUE.txt: DISTRICT SIGMA REPORTS SIG_TREE HAZ_K INSP_H INSP_EFF SEED POLICY [SCENARIO]
Without the word 'scenarios' it runs sim_madrid_v2.py. With it, it runs sim_report_scenarios.py and each line ends with the SCENARIO.
Each different configuration runs in a subprocess because the simulator reads the environment variables when it is imported."""
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
queue, out = sys.argv[1], sys.argv[2]
SCEN = len(sys.argv) > 3 and sys.argv[3] == 'scenarios'
if len(sys.argv) > 4:   # worker mode: one configuration, several (seed, policy)
    sys.path.insert(0, HERE)
    import sim_madrid as S
    V = __import__('sim_report_scenarios' if SCEN else 'sim_madrid_v2')
    cfg = json.loads(sys.argv[4])
    for seed, pol in cfg["jobs"]:
        t = time.time(); v = V.simulate(pol, seed, float(os.environ["SIGMA"]))
        rec = dict(district=S.DISTRICT, sigma=float(os.environ["SIGMA"]), reports=S.REPORTS_PER_TREE_YEAR, sig_tree=V.SIG_TREE,
                   haz_k=S.HAZ_K, insp_h=V.INSP_H, insp_eff=V.INSP_EFF)
        if SCEN: rec['scenario'] = V.SCENARIO
        rec.update(seed=seed, policy=pol, weighted_failures=float(v), seconds=round(time.time() - t, 1))
        with open(out, "a") as fh: fh.write(json.dumps(rec) + "\n")
        print(rec, flush=True)
    sys.exit()
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l)
        done.add((r["district"], r["scenario"], r["seed"], r["policy"]) if SCEN else
                 (r["district"], r["sig_tree"], r["haz_k"], r["insp_h"], r["insp_eff"], r["seed"], r["policy"]))
groups = {}
for l in open(queue):
    if not l.strip() or l.startswith("#"): continue
    if SCEN:
        d, sg, av, st, hk, ih, ie, seed, pol, sc = l.split()
        if (d, sc, int(seed), pol) in done: continue
    else:
        d, sg, av, st, hk, ih, ie, seed, pol = l.split(); sc = None
        if (d, float(st), float(hk), float(ih), float(ie), int(seed), pol) in done: continue
    groups.setdefault((d, sg, av, st, hk, ih, ie, sc), []).append((int(seed), pol))
for (d, sg, av, st, hk, ih, ie, sc), jobs in groups.items():
    env = dict(os.environ, DISTRICT=d, SIGMA=sg, REPORTS=av, SIG_TREE=st, HAZ_K=hk, INSP_H=ih, INSP_EFF=ie)
    if SCEN: env['SCENARIO'] = sc
    subprocess.run([sys.executable, os.path.abspath(__file__), queue, out, 'scenarios' if SCEN else 'v2', json.dumps({"jobs": jobs})], env=env, check=True)
