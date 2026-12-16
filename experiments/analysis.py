"""Statistics for the evaluation games (paper Section V-B).
Unit of pairing: evaluation seed (N, k). Two-sided paired sign-flip permutation test, B = 100,000.
"""
import json, glob, os, sys
import numpy as np

B = 100_000
RNG = np.random.default_rng(12345)


def load(f):
    rows, seen = [], set()
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if (r['N'], r['k']) in seen: continue
        seen.add((r['N'], r['k'])); rows.append(r)
    rows.sort(key=lambda r: (r['N'], r['k']))
    return rows


def arr(rows, key):
    return np.array([r[key] for r in rows], float)


def wilson(p, n, z=1.96):
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def signflip(d, B=B):
    d = np.asarray(d, float); obs = abs(d.mean())
    if np.allclose(d, 0): return 1.0
    cnt = 0; done = 0
    while done < B:
        b = min(20000, B - done)
        s = RNG.choice([-1.0, 1.0], size=(b, len(d)))
        cnt += (np.abs((s * d).mean(1)) >= obs - 1e-12).sum(); done += b
    return (cnt + 1) / (B + 1)


def exact_signflip(d):
    """exact two-sided sign-flip over all 2^n sign patterns (small n, e.g. training seeds)."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    import itertools
    c = 0
    for s in itertools.product([-1, 1], repeat=n):
        if abs((np.array(s) * d).mean()) >= obs - 1e-12: c += 1
    return c / 2 ** n


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps)
    adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj


def summary(rows):
    w = arr(rows, 'win'); mg = arr(rows, 'margin'); n = len(w)
    lo, hi = wilson(w.mean(), n)
    sizes = sorted(set(r['N'] for r in rows))
    return {'n': n, 'win': 100 * w.mean(), 'ci': (100 * lo, 100 * hi), 'margin': mg.mean(),
            'margin_ci': 1.96 * mg.std(ddof=1) / np.sqrt(n) if n > 1 else 0,
            'by_size': {N: 100 * np.mean([r['win'] for r in rows if r['N'] == N]) for N in sizes}}


if __name__ == '__main__':
    pass


ACTS = ['SEND', 'RETURN', 'BUY', 'OFFER', 'GUARD_HOME', 'GUARD_GOLD', 'WAIT']


def run_all(outjson='results.json'):
    ref = load('repro/rule_g0.jsonl')
    R = {'rule': ref}
    runs = {}
    for f in sorted(glob.glob('ev/*.jsonl')):
        tag = os.path.basename(f)[:-6]
        rows = load(f)
        if tag.startswith(('mappo_s', 'ippo_s', 'bc_s', 'ais_s')) and len(rows) == 120: runs[tag] = rows
        elif tag == 'rand' and len(rows) == 36: runs[tag] = rows
    res = {'runs': {}, 'methods': {}, 'pairs': {}}
    # ---- per-run confirmatory comparisons vs rule team
    tags = [t for t in runs]
    pw, pm = [], []
    for t in tags:
        rows = runs[t]
        if t == 'rand':
            keys = {(r['N'], r['k']) for r in rows}; rr = [r for r in ref if (r['N'], r['k']) in keys]
        else: rr = ref
        dw = arr(rows, 'win') - arr(rr, 'win'); dm = arr(rows, 'margin') - arr(rr, 'margin')
        s = summary(rows); s['p_win'] = signflip(dw); s['p_margin'] = signflip(dm)
        res['runs'][t] = s; pw.append(s['p_win']); pm.append(s['p_margin'])
    for t, a, b in zip(tags, holm(pw), holm(pm)):
        res['runs'][t]['p_win_holm'] = a; res['runs'][t]['p_margin_holm'] = b
    res['ref'] = summary(ref)
    # ---- method level (training seeds as units)
    for meth in ['bc', 'mappo', 'ippo', 'ais']:
        ts = sorted(t for t in runs if t.startswith(meth + '_s'))
        if not ts: continue
        wins = np.array([res['runs'][t]['win'] for t in ts]); mgs = np.array([res['runs'][t]['margin'] for t in ts])
        allrows = [r for t in ts for r in runs[t]]
        bys = {N: float(np.mean([res['runs'][t]['by_size'][N] for t in ts])) for N in range(1, 7)}
        res['methods'][meth] = {'seeds': ts, 'win_mean': wins.mean(), 'win_sd': wins.std(ddof=1) if len(ts) > 1 else 0,
                                'win_min': wins.min(), 'win_max': wins.max(), 'margin_mean': mgs.mean(),
                                'margin_sd': mgs.std(ddof=1) if len(ts) > 1 else 0, 'by_size': bys, 'n_games': len(allrows)}
    # ---- method comparisons
    def seedwise(a, b):
        sa = sorted(t for t in runs if t.startswith(a + '_s')); sb = sorted(t for t in runs if t.startswith(b + '_s'))
        common = sorted(set(x.split('_s')[1] for x in sa) & set(x.split('_s')[1] for x in sb))
        if not common: return None
        dw = np.array([res['runs']['%s_s%s' % (a, c)]['win'] - res['runs']['%s_s%s' % (b, c)]['win'] for c in common])
        dm = np.array([res['runs']['%s_s%s' % (a, c)]['margin'] - res['runs']['%s_s%s' % (b, c)]['margin'] for c in common])
        from scipy import stats as st
        out = {'seeds': common, 'd_win': dw.mean(), 'd_win_sd': dw.std(ddof=1) if len(dw) > 1 else 0,
               'd_margin': dm.mean(), 'd_margin_sd': dm.std(ddof=1) if len(dm) > 1 else 0,
               'p_win_seed_exact': exact_signflip(dw), 'p_margin_seed_exact': exact_signflip(dm),
               'p_win_seed_t': float(st.ttest_1samp(dw, 0).pvalue) if len(dw) > 1 else None,
               'p_margin_seed_t': float(st.ttest_1samp(dm, 0).pvalue) if len(dm) > 1 else None,
               'n_better': int((dw > 0).sum())}
        # cluster test: average over training seeds per evaluation seed, sign-flip over 120 evaluation seeds
        A = np.mean([arr(runs['%s_s%s' % (a, c)], 'win') for c in common], 0)
        Bv = np.mean([arr(runs['%s_s%s' % (b, c)], 'win') for c in common], 0)
        Am = np.mean([arr(runs['%s_s%s' % (a, c)], 'margin') for c in common], 0)
        Bm = np.mean([arr(runs['%s_s%s' % (b, c)], 'margin') for c in common], 0)
        out['p_win_evalcluster'] = signflip(A - Bv); out['p_margin_evalcluster'] = signflip(Am - Bm)
        return out
    for a, b in [('mappo', 'ippo'), ('mappo', 'bc'), ('ippo', 'bc')]:
        o = seedwise(a, b)
        if o: res['pairs']['%s-%s' % (a, b)] = o
    # method vs rule (cluster over evaluation seeds)
    for meth in ['bc', 'mappo', 'ippo', 'ais']:
        ts = sorted(t for t in runs if t.startswith(meth + '_s'))
        if not ts: continue
        A = np.mean([arr(runs[t], 'win') for t in ts], 0); Am = np.mean([arr(runs[t], 'margin') for t in ts], 0)
        res['methods'][meth]['p_win_vs_rule_evalcluster'] = signflip(A - arr(ref, 'win'))
        res['methods'][meth]['p_margin_vs_rule_evalcluster'] = signflip(Am - arr(ref, 'margin'))
    # ---- behaviour (3:3-6:6)
    beh = {}
    for t, rows in list(runs.items()) + [('rule', ref)]:
        big = [r for r in rows if r['N'] >= 3]
        if not big: continue
        acts = {N: np.sum([r['acts'] for r in rows if r['N'] == N], 0) for N in range(1, 7) if any(r['N'] == N for r in rows)}
        beh[t] = {k: float(np.mean([r[k] for r in big])) for k in ['sent', 'ret', 'gold', 'offered', 'blocks', 'dblk', 'dist', 'fails']}
        beh[t]['wait_share'] = {N: float(a[6] / max(1, a.sum())) for N, a in acts.items()}
        beh[t]['act_share'] = {N: (a / max(1, a.sum())).tolist() for N, a in acts.items()}
    res['behaviour'] = beh
    json.dump(res, open(outjson, 'w'), indent=1, default=float)
    return res


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'all':
    r = run_all()
    for t, s in r['runs'].items():
        print('%-10s win %5.1f [%4.1f,%4.1f] margin %6.1f  pw %.4f/%.4f  pm %.4f/%.4f' % (t, s['win'], *s['ci'], s['margin'], s['p_win'], s['p_win_holm'], s['p_margin'], s['p_margin_holm']))
    for m, s in r['methods'].items(): print(m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k != 'by_size'})
    for k, v in r['pairs'].items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
