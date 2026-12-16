"""NumPy MLPs with manual back-propagation and Adam (as described in the paper)."""
import numpy as np


class MLP:
    """in -> h -> h -> out, tanh hidden units."""

    def __init__(self, sizes, rng, out_scale=0.01):
        self.p = {}
        L = len(sizes) - 1
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            std = out_scale if i == L - 1 else 1.0 / np.sqrt(a)
            self.p['W%d' % (i + 1)] = rng.normal(0, std, (b, a))
            self.p['b%d' % (i + 1)] = np.zeros(b)
        self.n = len(sizes) - 1

    def forward(self, x):
        cache = [x]
        h = x
        for i in range(1, self.n + 1):
            z = h @ self.p['W%d' % i].T + self.p['b%d' % i]
            h = np.tanh(z) if i < self.n else z
            cache.append(h)
        self.cache = cache
        return h

    def backward(self, gout):
        g = {}
        d = gout
        for i in range(self.n, 0, -1):
            hin = self.cache[i - 1]
            g['W%d' % i] = d.T @ hin
            g['b%d' % i] = d.sum(0)
            if i > 1:
                d = (d @ self.p['W%d' % i]) * (1 - self.cache[i - 1] ** 2)
        return g


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, max_norm=None):
        if max_norm is not None:
            tot = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
            if tot > max_norm:
                grads = {k: g * (max_norm / tot) for k, g in grads.items()}
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def masked_softmax(z, m):
    z = np.where(m > 0, z, -1e9)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z) * (m > 0)
    return e / e.sum(1, keepdims=True)


def actor_loss_grad(net, x, m, a, oldlp, adv, clip=0.2, ent_coef=0.01):
    """Negative of objective (8): returns loss, dlogits and stats."""
    z = net.forward(x)
    p = masked_softmax(z, m)
    n = len(a)
    lp = np.log(np.maximum(p[np.arange(n), a], 1e-12))
    ratio = np.exp(lp - oldlp)
    s1 = ratio * adv
    s2 = np.clip(ratio, 1 - clip, 1 + clip) * adv
    surr = np.minimum(s1, s2)
    logp = np.where(m > 0, np.log(np.maximum(p, 1e-12)), 0.0)
    ent = -(p * logp).sum(1)
    loss = -(surr.mean() + ent_coef * ent.mean())
    # d(-surr)/dlp: active only where unclipped branch is the min
    use1 = (s1 <= s2)
    dsurr_dlp = np.where(use1, ratio * adv, 0.0)
    onehot = np.zeros_like(p); onehot[np.arange(n), a] = 1
    dlp_dz = onehot - p                       # d log p_a / dz
    dz = -(dsurr_dlp[:, None] * dlp_dz) / n
    # entropy gradient: dH/dz_k = -p_k (log p_k + H)
    dH = -p * (logp + ent[:, None])
    dz += -ent_coef * dH / n
    dz = dz * (m > 0)
    stats = {'clipfrac': float((np.abs(ratio - 1) > clip).mean()), 'entropy': float(ent.mean()),
             'approx_kl': float((oldlp - lp).mean())}
    return loss, dz, stats


def critic_loss_grad(net, x, target):
    v = net.forward(x)[:, 0]
    d = v - target
    loss = (d ** 2).mean()
    return loss, (2 * d / len(d))[:, None]
