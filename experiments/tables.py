"""Generate manuscript tables (pandoc pipe tables) from results.json."""
import json
R = json.load(open('results.json'))
NAME = {'mappo': 'MAPPO', 'ippo': 'IPPO', 'bc': 'BC', 'ais': 'CLONALG'}
NB = ' '


def fp(p):
    if p is None: return '–'
    return '<0.001' if p < 0.001 else ('%.3f' % p)


def m_(x, ci=None):
    s = ('−%.1f' % -x) if x < 0 else ('+%.1f' % x if x > 0 else '0.0')
    return s if ci is None else s + NB + '±' + NB + '%.1f' % ci


def order():
    out = [('rand', 'Random')]
    for m in ['bc', 'ais', 'ippo', 'mappo']:
        for t in sorted(k for k in R['runs'] if k.startswith(m + '_s')):
            out.append((t, '%s, seed %s' % (NAME[m], t.split('_s')[1])))
    return out


def table_runs():
    L = ['| Run | 1:1 | 2:2 | 3:3 | 4:4 | 5:5 | 6:6 | *n* | Win (%) | 95% CI | Margin | *p*~win~ raw' + NB + '/' + NB + 'Holm | *p*~margin~ raw' + NB + '/' + NB + 'Holm |',
         '|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--|:--|:--|:--|']
    ref = R['ref']
    L.append('| Rule-based (reference) | ' + ' | '.join('%.0f' % ref['by_size'][str(N)] for N in range(1, 7)) +
             ' | %d | %.1f | [%.1f,%s%.1f] | %s | – | – |' % (ref['n'], ref['win'], ref['ci'][0], NB, ref['ci'][1], m_(ref['margin'], ref['margin_ci'])))
    for t, nm in order():
        s = R['runs'][t]
        bys = ' | '.join(('%.1f' % s['by_size'][str(N)]).replace('.0', '') if str(N) in s['by_size'] else '–' for N in range(1, 7))
        L.append('| %s | %s | %d | %.1f | [%.1f,%s%.1f] | %s | %s%s/%s%s | %s%s/%s%s |' % (
            nm, bys, s['n'], s['win'], s['ci'][0], NB, s['ci'][1], m_(s['margin'], s['margin_ci']),
            fp(s['p_win']), NB, NB, fp(s['p_win_holm']), fp(s['p_margin']), NB, NB, fp(s['p_margin_holm'])))
    return '\n'.join(L)


def table_methods():
    L = ['| Method | Seeds | Win (%) mean ± SD | Range | Margin mean ± SD | 1:1 | 2:2 | 3:3 | 4:4 | 5:5 | 6:6 | *p* vs. rule (win / margin)^a^ |',
         '|:--|--:|:--|:--|:--|--:|--:|--:|--:|--:|--:|:--|']
    ref = R['ref']
    L.append('| Rule-based (reference) | – | %.1f | – | %s | %s | – |' % (ref['win'], m_(ref['margin']),
             ' | '.join('%.0f' % ref['by_size'][str(N)] for N in range(1, 7))))
    for m in ['bc', 'ippo', 'mappo', 'ais']:
        if m not in R['methods']: continue
        s = R['methods'][m]
        L.append('| %s | %d | %.1f%s±%s%.1f | %.1f–%.1f | %s%s±%s%.1f | %s | %s%s/%s%s |' % (
            NAME[m], len(s['seeds']), s['win_mean'], NB, NB, s['win_sd'], s['win_min'], s['win_max'], m_(s['margin_mean']), NB, NB, s['margin_sd'],
            ' | '.join('%.1f' % s['by_size'][str(N)] for N in range(1, 7)),
            fp(s['p_win_vs_rule_evalcluster']), NB, NB, fp(s['p_margin_vs_rule_evalcluster'])))
    return '\n'.join(L)


def table_pairs():
    L = ['| Comparison (paired by training seed) | Seeds | Δ win (pts) mean ± SD | Seeds with Δ > 0 | *p*~win~ exact^b^ / *t*^c^ / cluster^d^ | Δ margin mean ± SD | *p*~margin~ exact^b^ / *t*^c^ / cluster^d^ |',
         '|:--|--:|:--|--:|:--|:--|:--|']
    lab = {'mappo-ippo': 'MAPPO − IPPO', 'mappo-bc': 'MAPPO − BC (own start)', 'ippo-bc': 'IPPO − BC (own start)'}
    for k in ['mappo-ippo', 'mappo-bc', 'ippo-bc']:
        if k not in R['pairs']: continue
        s = R['pairs'][k]
        L.append('| %s | %d | %s%s±%s%.1f | %d/%d | %s / %s / %s | %s%s±%s%.1f | %s / %s / %s |' % (
            lab[k], len(s['seeds']), m_(s['d_win']), NB, NB, s['d_win_sd'], s['n_better'], len(s['seeds']),
            fp(s['p_win_seed_exact']), fp(s['p_win_seed_t']), fp(s['p_win_evalcluster']),
            m_(s['d_margin']), NB, NB, s['d_margin_sd'], fp(s['p_margin_seed_exact']), fp(s['p_margin_seed_t']), fp(s['p_margin_evalcluster'])))
    return '\n'.join(L)


def table_beh():
    B = R['behaviour']
    L = ['| Strategy | Sent | Returned | Gold | Offers | Blocks | Pair blocks | Distance (m) | Aborts | WAIT share at 6:6 (%) |',
         '|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    def row(nm, keys):
        import numpy as np
        v = {k: np.mean([B[t][k] for t in keys]) for k in ['sent', 'ret', 'gold', 'offered', 'blocks', 'dblk', 'dist', 'fails']}
        ws = [100 * B[t]['wait_share']['6'] for t in keys]
        wtxt = '–' if nm.startswith('Rule') else ('%.0f' % ws[0] if len(ws) == 1 else '%.0f (%.0f–%.0f)' % (np.mean(ws), min(ws), max(ws)))
        return '| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.0f | %.1f | %s |' % (nm, v['sent'], v['ret'], v['gold'], v['offered'], v['blocks'], v['dblk'], v['dist'], v['fails'], wtxt)
    L.append(row('Rule-based', ['rule']))
    for m in ['bc', 'ais', 'ippo', 'mappo']:
        ks = sorted(k for k in B if k.startswith(m + '_s'))
        if ks: L.append(row('%s (mean of %d seeds)' % (NAME[m], len(ks)), ks))
    return '\n'.join(L)


if __name__ == '__main__':
    for f in [table_runs, table_methods, table_pairs, table_beh]:
        print(f()); print()
