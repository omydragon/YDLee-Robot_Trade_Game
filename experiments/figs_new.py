import json, glob, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis import wilson
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400})
COL = {'mappo': '#2b6fd1', 'ippo': '#e0632d', 'bc': '#8f6bc4', 'ais': '#1a9e6e', 'rule': '#5f5e5a', 'rand': '#b4b2a9'}
NAME = {'mappo': 'MAPPO', 'ippo': 'IPPO', 'bc': 'BC', 'ais': 'CLONALG', 'rule': 'Rule-based', 'rand': 'Random'}
R = json.load(open('results.json'))
OUT = 'figures/'


def ma(x, w=10):
    x = np.array([np.nan if v is None else v for v in x], float)
    return np.array([np.nanmean(x[max(0, i - w + 1):i + 1]) for i in range(len(x))])


# ---------- Fig. 3: learning curves
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
for v, ls in [('mappo', '-'), ('ippo', '--')]:
    for f in sorted(glob.glob('runs/%s_seed*_log.jsonl' % v)):
        L = [json.loads(l) for l in open(f)]
        it = [d['it'] for d in L]
        ax[0].plot(it, ma([d['win_vs_rule'] for d in L]), color=COL[v], lw=0.8, ls=ls, alpha=0.85)
        ax[1].plot(it, ma([d['margin_vs_rule'] for d in L]), color=COL[v], lw=0.8, ls=ls, alpha=0.85)
for a in ax[:2]: a.axvline(50, color='#888', lw=0.6, ls='--'); a.set_xlabel('PPO iteration (8 games each)')
ax[0].axhline(0.5, color='#888', lw=0.5, ls=':'); ax[1].axhline(0, color='#888', lw=0.5, ls=':')
ax[0].set_title('(a) Win rate vs. rule team (10-it. mean)', fontsize=8); ax[1].set_title('(b) Score margin vs. rule team', fontsize=8)
ax[0].plot([], [], color=COL['mappo'], label='MAPPO (5 seeds)'); ax[0].plot([], [], color=COL['ippo'], ls='--', label='IPPO (5 seeds)')
ax[0].legend(frameon=False, fontsize=6.5, loc='lower left'); ax[0].set_ylim(0, 1)
for f in sorted(glob.glob('runs/ais_seed*_info.json')):
    L = json.load(open(f))['log']
    ax[2].plot([d['gen'] for d in L], [d['best_aff'] for d in L], color=COL['ais'], lw=1, marker='o', ms=2)
    ax[2].plot([d['gen'] for d in L], [d['mean_aff'] for d in L], color=COL['ais'], lw=0.8, ls='--')
ax[2].plot([], [], color=COL['ais'], marker='o', ms=2, label='best antibody'); ax[2].plot([], [], color=COL['ais'], ls='--', label='population mean')
ax[2].legend(frameon=False, fontsize=6.5); ax[2].set_title('(c) CLONALG affinity (3 seeds)', fontsize=8); ax[2].set_xlabel('generation')
fig.tight_layout(); fig.savefig(OUT + 'fig3_learning.png'); plt.close(fig)

# ---------- Fig. 4: win rates
runs = R['runs']
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw={'width_ratios': [1, 1.15]})
y = 0; yt, yl = [], []
order = [('rand', ['rand']), ('rule', ['rule'])] + [(m, sorted(t for t in runs if t.startswith(m + '_s'))) for m in ['bc', 'ais', 'ippo', 'mappo']]
for m, ts in order:
    for t in ts:
        s = R['ref'] if t == 'rule' else runs[t]
        lo, hi = s['ci']
        a.plot([lo, hi], [-y, -y], color=COL[m], lw=1.3); a.plot(s['win'], -y, 'o', color=COL[m], ms=3.5, mfc='white', mew=1)
        yt.append(-y); yl.append(NAME[m] + ('' if t in ('rule', 'rand') else ', seed ' + t.split('_s')[1])); y += 1
    if m in R['methods']:
        mm = R['methods'][m]
        a.errorbar(mm['win_mean'], -y, xerr=mm['win_sd'], fmt='D', color=COL[m], ms=4.5, capsize=2, lw=1.2)
        yt.append(-y); yl.append('%s, mean ± SD' % NAME[m]); y += 1
    y += 0.4
a.set_yticks(yt); a.set_yticklabels(yl, fontsize=6.3); a.axvline(50, color='#888', lw=0.6, ls=':')
a.set_xlim(0, 100); a.set_xlabel('win rate vs. rule team (%)'); a.set_title('(a) Per run (Wilson 95% CI) and method mean', fontsize=8, loc='left')
x = np.arange(6); off = {'rule': -0.24, 'bc': -0.12, 'ippo': 0, 'mappo': 0.12, 'ais': 0.24}
mk = {'rule': 's', 'bc': 'D', 'ippo': 'o', 'mappo': '^', 'ais': 'v'}
for m in ['rule', 'bc', 'ippo', 'mappo', 'ais']:
    if m == 'rule':
        v = np.array([R['ref']['by_size'][str(N)] for N in range(1, 7)]); sd = np.zeros(6)
    elif m in R['methods']:
        ts = R['methods'][m]['seeds']
        V = np.array([[runs[t]['by_size'][str(N)] for N in range(1, 7)] for t in ts]); v = V.mean(0); sd = V.std(0, ddof=1) if len(ts) > 1 else np.zeros(6)
        for row in V: b.plot(x + off[m], row, '.', color=COL[m], ms=2, alpha=0.5)
    else: continue
    b.errorbar(x + off[m], v, yerr=sd, fmt=mk[m], color=COL[m], ms=4, lw=0.9, capsize=1.5, label=NAME[m])
    b.plot(x + off[m], v, color=COL[m], lw=0.7, alpha=0.6)
b.axhline(50, color='#888', lw=0.6, ls=':'); b.set_xticks(x); b.set_xticklabels(['%d:%d' % (n, n) for n in range(1, 7)])
b.set_ylim(-3, 100); b.set_xlabel('team size'); b.set_ylabel('win rate (%)'); b.set_title('(b) By team size: mean ± SD over training seeds', fontsize=8, loc='left')
fig.legend(*b.get_legend_handles_labels(), fontsize=6.6, frameon=False, loc='lower center', ncol=5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT + 'fig4_winrate.png'); plt.close(fig)

# ---------- Fig. 5: WAIT share by team size, every run
beh = R['behaviour']
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.2), sharey=True)
for a_, m in zip(ax, ['bc', 'ippo', 'mappo']):
    for t in sorted(k for k in beh if k.startswith(m + '_s')):
        sh = beh[t]['act_share']; hv = [100 * sum(sh[str(N)][4:7]) for N in range(1, 7)]
        a_.plot(range(1, 7), hv, marker='o', ms=2.5, lw=0.9, color=COL[m], alpha=0.8)
        a_.text(6.12, hv[-1], t.split('_s')[1], fontsize=5.5, va='center', color=COL[m])
    pass
    a_.set_title('(%s) %s, one line per seed' % ('abc'[['bc', 'ippo', 'mappo'].index(m)], NAME[m]), fontsize=8)
    a_.set_xticks(range(1, 7)); a_.set_xticklabels(['%d:%d' % (n, n) for n in range(1, 7)], fontsize=6.5); a_.set_xlabel('team size')
ax[0].set_ylabel('WAIT + GUARD share of decisions (%)')
fig.tight_layout(); fig.savefig(OUT + 'fig5_wait.png'); plt.close(fig)
print('figures written')
