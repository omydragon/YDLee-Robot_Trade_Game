"""Central finite-difference check of the manual gradients of (8) and (9)."""
import numpy as np, json
from nets import MLP, actor_loss_grad, critic_loss_grad
rng = np.random.default_rng(0)
res = {}
def rel(a, b): return abs(a - b) / max(1e-8, abs(a) + abs(b))
for trial in range(3):
    actor = MLP([52, 64, 64, 7], rng, out_scale=0.5)
    critic = MLP([72, 128, 128, 1], rng, out_scale=0.5)
    n = 64
    x = rng.normal(size=(n, 52)); s = rng.normal(size=(n, 72))
    m = (rng.random((n, 7)) < 0.7).astype(float); m[np.arange(n), rng.integers(0, 7, n)] = 1
    a = np.array([rng.choice(np.flatnonzero(r)) for r in m])
    adv = rng.normal(size=n); tgt = rng.normal(size=n)
    from nets import masked_softmax
    p0 = masked_softmax(actor.forward(x), m)
    oldlp = np.log(p0[np.arange(n), a]) + rng.normal(0, 0.1, n)   # ratios != 1, some clipped
    _, dz, _ = actor_loss_grad(actor, x, m, a, oldlp, adv)
    ga = actor.backward(dz)
    _, dv = critic_loss_grad(critic, s, tgt); gc = critic.backward(dv)
    errs = []
    for net, g, f in [(actor, ga, lambda: actor_loss_grad(actor, x, m, a, oldlp, adv)[0]),
                      (critic, gc, lambda: critic_loss_grad(critic, s, tgt)[0])]:
        for k in net.p:
            idx = [tuple(rng.integers(0, d) for d in net.p[k].shape) for _ in range(20)]
            for i in idx:
                old = net.p[k][i]; h = 1e-5
                net.p[k][i] = old + h; lp_ = f(); net.p[k][i] = old - h; lm = f(); net.p[k][i] = old
                num = (lp_ - lm) / (2 * h)
                if abs(num) + abs(g[k][i]) > 1e-9: errs.append(rel(num, g[k][i]))
    res['trial%d' % trial] = {'max_rel_err': float(max(errs)), 'median_rel_err': float(np.median(errs)), 'n': len(errs)}
print(json.dumps(res, indent=1))
json.dump(res, open('gradcheck.json', 'w'))
