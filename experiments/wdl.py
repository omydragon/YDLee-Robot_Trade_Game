"""Win/draw/loss counts and two-level bootstrap intervals (training runs, then evaluation games).
Run from the repository root:  python experiments/wdl.py   ->  results/wdl.json
Uses only the stored per-game evaluation results; no games are re-played."""
import json, numpy as np

def load(f):
    rows, seen = [], set()
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if (r['N'], r['k']) in seen: continue
        seen.add((r['N'], r['k'])); rows.append(r)
    rows.sort(key=lambda r: (r['N'], r['k']))
    return rows

EV, REP = 'results/eval_games/', 'results/reproduction/'
M = {'bc': [f'bc_s{i}' for i in range(5)], 'ippo': [f'ippo_s{i}' for i in range(5)],
     'mappo': [f'mappo_s{i}' for i in range(5)], 'clonalg': [f'ais_s{i}' for i in (1, 2, 3)]}
D = {m: [load(EV + s + '.jsonl') for s in ss] for m, ss in M.items()}
D['rule'] = [load(REP + 'rule_g0.jsonl')]; D['random'] = [load(EV + 'rand.jsonl')]
rng = np.random.default_rng(20261224); B = 20000
def W(m): return np.array([[r['win'] for r in run] for run in D[m]])
out = {'methods': {}, 'pairs': {}}
for m in D:
    X = W(m); S, G = X.shape
    bs = [X[rng.integers(0, S, S)][:, rng.integers(0, G, G)].mean() for _ in range(B)]
    out['methods'][m] = dict(W=int((X == 1).sum()), D=int((X == 0.5).sum()), L=int((X == 0).sum()), n=int(X.size),
                             score=100 * X.mean(), ci=list(100 * np.percentile(bs, [2.5, 97.5])))
for a, b in [('mappo', 'ippo'), ('mappo', 'bc'), ('ippo', 'bc')]:
    X = W(a) - W(b); S, G = X.shape
    bs = [X[rng.integers(0, S, S)][:, rng.integers(0, G, G)].mean() for _ in range(B)]
    out['pairs'][a + '-' + b] = dict(d=100 * X.mean(), ci=list(100 * np.percentile(bs, [2.5, 97.5])))
json.dump(out, open('results/wdl.json', 'w'), indent=1)
for k, v in out['methods'].items(): print(k, v['W'], v['D'], v['L'], round(v['score'], 1), [round(c, 1) for c in v['ci']])
for k, v in out['pairs'].items(): print(k, round(v['d'], 2), [round(c, 1) for c in v['ci']])
