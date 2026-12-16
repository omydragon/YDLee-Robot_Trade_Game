"""BC warm start + MAPPO / IPPO fine-tuning for the Robot Trade Game strategy layer.
Re-implementation of the procedure described in the paper (Section IV, Algorithm 1).
usage: python3 train.py bc   <seed> <outdir>
       python3 train.py ppo  <mappo|ippo> <seed> <bc.json> <outdir> [iters]
"""
import json, os, sys, subprocess, time, tempfile
import numpy as np
from nets import MLP, Adam, masked_softmax, actor_loss_grad, critic_loss_grad

HERE = os.path.dirname(os.path.abspath(__file__))
OFFER = 4
GAMMA, LAM, TAU0, CLIP, ENT, WT = 0.97, 0.95, 10.0, 0.2, 0.01, 2.0
EPOCHS, MB, LR_A, LR_C = 5, 256, 3e-4, 1e-3


def run_worker(spec):
    fd, sp = tempfile.mkstemp(suffix='.json'); os.close(fd)
    fo = sp.replace('.json', '_o.json')
    json.dump(spec, open(sp, 'w'))
    subprocess.run(['node', os.path.join(HERE, 'worker.js'), sp, fo], check=True)
    out = json.load(open(fo)); os.remove(sp); os.remove(fo)
    return out


def to_js(net, mu, sd):
    d = {k: v.tolist() for k, v in net.p.items()}
    d['mu'] = mu.tolist(); d['sd'] = sd.tolist()
    return d


def norm(x, mu, sd):
    return np.clip((x - mu) / sd, -5, 5)


# ------------------------------------------------------------------ BC
def train_bc(seed, outdir):
    rng = np.random.default_rng(seed)
    eps = []
    for i in range(48):
        n = 1 + i % 6
        eps.append({'seed': 20000 + 1000 * seed + i, 'n': n, 'minutes': 10, 'offer': OFFER,
                    'ctrl': {'b': 'rule', 'r': 'rule'}, 'bc': True})
    data = []
    for chunk in range(0, 48, 12):
        for r in run_worker({'episodes': eps[chunk:chunk + 12]}):
            data += r['bc']
    O = np.array([d['o'] for d in data]); A = np.array([d['a'] for d in data]); Mk = np.array([d['m'] for d in data], float)
    mu = O.mean(0); sd = O.std(0) + 1e-3
    X = norm(O, mu, sd)
    idx = rng.permutation(len(X)); nv = len(X) // 10
    va, tr = idx[:nv], idx[nv:]
    net = MLP([52, 64, 64, 7], rng, out_scale=0.01)
    opt = Adam(net.p, 1e-3)
    best = (-1, None)
    for ep in range(60):
        perm = rng.permutation(tr)
        for b in range(0, len(perm), MB):
            j = perm[b:b + MB]
            z = net.forward(X[j]); p = masked_softmax(z, Mk[j])
            oh = np.zeros_like(p); oh[np.arange(len(j)), A[j]] = 1
            g = net.backward((p - oh) / len(j))
            opt.step(net.p, g)
        acc = (masked_softmax(net.forward(X[va]), Mk[va]).argmax(1) == A[va]).mean()
        if acc > best[0]:
            best = (acc, {k: v.copy() for k, v in net.p.items()})
    net.p = best[1]
    js = to_js(net, mu, sd)
    os.makedirs(outdir, exist_ok=True)
    json.dump(js, open(os.path.join(outdir, 'bc_seed%d.json' % seed), 'w'))
    info = {'seed': seed, 'decisions': int(len(X)), 'heldout_acc': float(best[0])}
    json.dump(info, open(os.path.join(outdir, 'bc_seed%d_info.json' % seed), 'w'))
    print(info)


# ------------------------------------------------------------------ PPO
def ppo(variant, seed, bcfile, outdir, iters=150):
    rng = np.random.default_rng(1000 + seed)
    bc = json.load(open(bcfile))
    mu = np.array(bc['mu']); sd = np.array(bc['sd'])
    actor = MLP([52, 64, 64, 7], rng)
    for k in actor.p: actor.p[k] = np.array(bc[k], float)
    cin = 72 if variant == 'mappo' else 52
    critic = MLP([cin, 128, 128, 1], rng, out_scale=0.01)
    oa, oc = Adam(actor.p, LR_A), Adam(critic.p, LR_C)
    smu = ssd = None
    os.makedirs(outdir, exist_ok=True)
    tag = '%s_seed%d' % (variant, seed)
    import pickle
    ck = os.path.join(outdir, tag + '_ckpt.pkl'); start = 1
    if os.path.exists(ck):
        C = pickle.load(open(ck, 'rb'))
        actor.p, critic.p, oa, oc, smu, ssd = C['ap'], C['cp'], C['oa'], C['oc'], C['smu'], C['ssd']
        rng.bit_generator.state = C['rng']; start = C['it'] + 1
        lines = open(os.path.join(outdir, tag + '_log.jsonl')).read().splitlines()[:C['it']]
        open(os.path.join(outdir, tag + '_log.jsonl'), 'w').write(''.join(l + '\n' for l in lines))
    log = open(os.path.join(outdir, tag + '_log.jsonl'), 'a' if start > 1 else 'w')
    t0 = time.time()
    for it in range(start, iters + 1):
        eps = []
        for k in range(8):
            n = int(rng.integers(1, 7))
            selfplay = it > 50 and rng.random() < 0.5
            side = 'b' if (it + k) % 2 == 0 else 'r'; opp = 'r' if side == 'b' else 'b'
            ctrl = {side: 'pi', opp: 'pi' if selfplay else 'rule'}
            pol = {side: 'cur'}
            if selfplay: pol[opp] = 'cur'
            eps.append({'seed': 10000 + 97 * it + k, 'n': n, 'minutes': 10, 'offer': OFFER,
                        'ctrl': ctrl, 'policy': pol, '_side': side, '_sp': bool(selfplay)})
        res = run_worker({'policies': {'cur': to_js(actor, mu, sd)}, 'episodes': eps, 'record': True})
        # ---- assemble per-robot sequences
        O, S, M, A, LP, ADV, RET = [], [], [], [], [], [], []
        wins, margins = [], []
        seqs = []
        for ep, r in zip(eps, res):
            side = ep['_side']
            if not ep['_sp']:
                w = 0.5 if r['win'] is None else float(r['win'] == side)
                wins.append(w); margins.append(r['total'][side] - r['total']['r' if side == 'b' else 'b'])
            by = {}
            for d in r['rec']:
                by.setdefault((d['team'], d['rid']), []).append(d)
            seqs += [sorted(v, key=lambda d: d['t']) for v in by.values()]
        allo = np.array([d['o'] for s in seqs for d in s]); alls = np.array([d['s'] for s in seqs for d in s])
        if smu is None:
            smu = alls.mean(0); ssd = alls.std(0) + 1e-3
        for sq in seqs:
            o = norm(np.array([d['o'] for d in sq]), mu, sd)
            s = norm(np.array([d['s'] for d in sq]), smu, ssd) if variant == 'mappo' else o
            v = critic.forward(s)[:, 0]
            r = np.array([d['rew'] + (WT * d['term'] if d['last'] else 0.0) for d in sq])
            g = GAMMA ** (np.array([d['dt'] for d in sq]) / TAU0)
            vn = np.append(v[1:], 0.0)
            delta = r + g * vn - v
            adv = np.zeros(len(sq)); acc = 0.0
            for j in range(len(sq) - 1, -1, -1):
                acc = delta[j] + (LAM * g[j] * acc if j < len(sq) - 1 else 0.0)
                adv[j] = acc
            O.append(o); S.append(s); M.append(np.array([d['m'] for d in sq], float))
            A.append(np.array([d['a'] for d in sq])); LP.append(np.array([d['lp'] for d in sq]))
            ADV.append(adv); RET.append(adv + v)
        O, S, M, A, LP, ADV, RET = map(np.concatenate, (O, S, M, A, LP, ADV, RET))
        ADVn = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        st = {}
        for e in range(EPOCHS):
            perm = rng.permutation(len(O))
            for b in range(0, len(perm), MB):
                j = perm[b:b + MB]
                la, dz, st = actor_loss_grad(actor, O[j], M[j], A[j], LP[j], ADVn[j], CLIP, ENT)
                oa.step(actor.p, actor.backward(dz), max_norm=0.5)
                lc, dv = critic_loss_grad(critic, S[j], RET[j])
                oc.step(critic.p, critic.backward(dv), max_norm=0.5)
        rec = {'it': it, 'decisions': int(len(O)), 'win_vs_rule': float(np.mean(wins)) if wins else None,
               'margin_vs_rule': float(np.mean(margins)) if margins else None, 'n_rule_games': len(wins),
               'wait_share': float((A == 6).mean()), 'entropy': st.get('entropy'), 'clipfrac': st.get('clipfrac'),
               'critic_loss': float(lc), 'sec': round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + '\n'); log.flush()
        if it % 10 == 0:
            pickle.dump({'ap': actor.p, 'cp': critic.p, 'oa': oa, 'oc': oc, 'smu': smu, 'ssd': ssd,
                         'rng': rng.bit_generator.state, 'it': it}, open(ck + '.tmp', 'wb'))
            os.replace(ck + '.tmp', ck)
        if it in (75, iters):
            json.dump(to_js(actor, mu, sd), open(os.path.join(outdir, '%s_it%d.json' % (tag, it)), 'w'))
    log.close()


if __name__ == '__main__':
    if sys.argv[1] == 'bc':
        train_bc(int(sys.argv[2]), sys.argv[3])
    else:
        ppo(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 150)
