"""CLONALG baseline (Section IV-F): linear scorer over six observation features, greedy over valid actions.
usage: python3 clonalg.py <seed> <outdir>
"""
import json, os, sys, time
import numpy as np
from train import run_worker, OFFER

NPOP, NS, BETA_C, SIGMA, RHO, NAG, GENS = 12, 4, 0.35, 0.6, 2.0, 8, 10
BASE = np.zeros((7, 7))
BASE[:, 0] = [2.0, 1.0, 3.0, 0.0, -1.0, -1.0, -2.0]   # BUY > SEND > RETURN > OFFER > guards > WAIT


def evaluate(abs_, seed, gen, tag):
    """affinity = mean result + margin/100 over NAG games vs the rule team (same antigen set for all)."""
    eps, owner = [], []
    for a_i in range(len(abs_)):
        for i in range(NAG):
            n = 1 + i % 6
            side = 'b' if i % 2 == 0 else 'r'; opp = 'r' if side == 'b' else 'b'
            eps.append({'seed': 30000 + 1000 * seed + 10 * gen + i, 'n': n, 'minutes': 10, 'offer': OFFER,
                        'ctrl': {side: 'pi', opp: 'rule'}, 'policy': {side: 'ab%d' % a_i}, '_side': side})
            owner.append(a_i)
    pols = {'ab%d' % i: {'lin': w.tolist()} for i, w in enumerate(abs_)}
    res = run_worker({'policies': pols, 'episodes': [{k: v for k, v in e.items() if k != '_side'} for e in eps]})
    win = np.zeros(len(abs_)); mar = np.zeros(len(abs_))
    for e, r, o in zip(eps, res, owner):
        s = e['_side']; op = 'r' if s == 'b' else 'b'
        win[o] += (0.5 if r['win'] is None else float(r['win'] == s)) / NAG
        mar[o] += (r['total'][s] - r['total'][op]) / NAG
    return win + mar / 100, win, len(eps)


def main(seed, outdir):
    rng = np.random.default_rng(500 + seed)
    pop = [BASE + rng.normal(0, SIGMA, (7, 7)) for _ in range(NPOP)]
    aff, win, ng = evaluate(pop, seed, 0, 'init'); games = ng
    log = []
    t0 = time.time()
    for g in range(1, GENS + 1):
        order = np.argsort(-aff)
        surv = [pop[i] for i in order[:NS]]
        # re-evaluate survivors on this generation's new antigen set
        clones = []
        wn = np.clip(win[order[:NS]], 0, 1)
        for r in range(1, NS + 1):
            nc = int(round(BETA_C * NPOP / r))
            for _ in range(nc):
                clones.append(surv[r - 1] + SIGMA * np.exp(-RHO * wn[r - 1]) * rng.normal(size=(7, 7)))
        rand = [rng.normal(0, 1.0, (7, 7)) for _ in range(2)]
        batch = surv + clones + rand
        a2, w2, ng = evaluate(batch, seed, g, 'gen'); games += ng
        # population: previous non-survivors keep their (older) affinity; survivors get new affinity
        cand = [(a2[i], w2[i], batch[i]) for i in range(NS + len(clones))]
        cand += [(aff[i], win[i], pop[i]) for i in order[NS:]]
        cand.sort(key=lambda t: -t[0])
        keep = cand[:NPOP - 2]
        newr = [(a2[NS + len(clones) + j], w2[NS + len(clones) + j], rand[j]) for j in range(2)]
        allc = keep + newr
        pop = [c[2] for c in allc]; aff = np.array([c[0] for c in allc]); win = np.array([c[1] for c in allc])
        log.append({'gen': g, 'best_aff': float(aff.max()), 'mean_aff': float(aff.mean()), 'games': games,
                    'sec': round(time.time() - t0, 1)})
        print(log[-1], flush=True)
    best = pop[int(np.argmax(aff))]
    os.makedirs(outdir, exist_ok=True)
    json.dump({'lin': best.tolist()}, open(os.path.join(outdir, 'ais_seed%d.json' % seed), 'w'))
    json.dump({'log': log, 'games': games}, open(os.path.join(outdir, 'ais_seed%d_info.json' % seed), 'w'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
