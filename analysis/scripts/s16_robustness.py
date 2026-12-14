#!/usr/bin/env python3
"""Does the failure-class result survive being taken apart by generator?

The decomposition of Section 5.5 pools the three generators.  Pooling can
create a difference that no single generator shows, so this script repeats the
comparison with the frozen-generator control within each generator, with Wilson
intervals, and reports for every class whether the two intervals are disjoint.
It also gives the correlation matrix of the per-run trend statistics of the six
per-cycle metrics, which says whether a run that gets better at one of them
gets better at the others.

Reads only analysis/results/s4_failure_modes.json and s6_trend_meta.json.
Writes analysis/results/s16_robustness.json and data/errorgen.dat.

Used in Section 5.5 (Table 7) and Section 5.6.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson, spearman, spearman_p

CLASSES = ['valid', 'shape', 'no code', 'interface', 'syntax/import', 'other']
METRICS = ['yield', 'best', 'mean', 'median', 'duplicates', 'selected']


def run(results, data):
    s4 = json.load(open(os.path.join(results, 's4_failure_modes.json')))
    s6 = json.load(open(os.path.join(results, 's6_trend_meta.json')))
    out = {'per_generator': {}, 'consistency': {}}
    for gen, d in s4['per_generator'].items():
        nft, nfz = d['n_ft'], d['n_fz']
        g = {'n_ft': nft, 'n_fz': nfz, 'classes': {}}
        for cls in CLASSES:
            pft, pfz = d['finetuned'][cls], d['frozen'][cls]
            kft, kfz = int(round(pft * nft)), int(round(pfz * nfz))
            lft, lfz = wilson(kft, nft), wilson(kfz, nfz)
            g['classes'][cls] = dict(
                ft=pft, fz=pfz, ft_ci=list(lft), fz_ci=list(lfz),
                ratio=(pft / pfz) if pfz > 0 else None,
                disjoint=bool(lft[1] < lfz[0] or lfz[1] < lft[0]),
                direction='down' if pft < pfz else 'up')
        out['per_generator'][gen] = g
    for cls in CLASSES:
        v = [out['per_generator'][g]['classes'][cls] for g in out['per_generator']]
        out['consistency'][cls] = dict(
            n_generators=len(v),
            same_direction=max(sum(1 for x in v if x['direction'] == 'down'),
                               sum(1 for x in v if x['direction'] == 'up')),
            n_disjoint=sum(1 for x in v if x['disjoint']),
            direction=v[0]['direction'])

    R = {m: s6['25_' + m]['rhos'] for m in METRICS}
    k = len(R['yield'])
    out['trend_matrix'] = {a: {b: spearman(R[a], R[b]) for b in METRICS}
                           for a in METRICS}
    out['trend_p'] = {a: {b: spearman_p(spearman(R[a], R[b]), k)
                          for b in METRICS if b != a} for a in METRICS}
    out['k_runs'] = k
    out['n_pairs'] = len(METRICS) * (len(METRICS) - 1) // 2

    with open(os.path.join(results, 's16_robustness.json'), 'w') as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(data, 'errorgen.dat'), 'w') as f:
        f.write('generator class ft ft_lo ft_hi fz fz_lo fz_hi\n')
        for gen, g in out['per_generator'].items():
            for cls in CLASSES:
                c = g['classes'][cls]
                f.write('%s %s %.5f %.5f %.5f %.5f %.5f %.5f\n'
                        % (gen, cls.replace(' ', '_').replace('/', '_'),
                           c['ft'], c['ft_ci'][0], c['ft_ci'][1],
                           c['fz'], c['fz_ci'][0], c['fz_ci'][1]))

    print('S16  the failure classes per generator, fine-tuned against frozen')
    for gen, g in out['per_generator'].items():
        print('  %s (n = %d fine-tuned, %d frozen)' % (gen, g['n_ft'], g['n_fz']))
        for cls in CLASSES:
            c = g['classes'][cls]
            rt = 'n/a' if c['ratio'] is None else '%.2f' % c['ratio']
            print('    %-14s %5.1f%% [%4.1f, %4.1f] vs %5.1f%% [%4.1f, %4.1f]  '
                  'ratio %s  %s%s'
                  % (cls, 100 * c['ft'], 100 * c['ft_ci'][0], 100 * c['ft_ci'][1],
                     100 * c['fz'], 100 * c['fz_ci'][0], 100 * c['fz_ci'][1], rt,
                     c['direction'], ', disjoint' if c['disjoint'] else ''))
    print('  direction consistent across the three generators:')
    for cls in CLASSES:
        v = out['consistency'][cls]
        print('    %-14s %d of %d generators move %s, %d with disjoint intervals'
              % (cls, v['same_direction'], v['n_generators'], v['direction'],
                 v['n_disjoint']))
    print('  per-run trend statistics against each other (%d runs, %d pairs):'
          % (k, out['n_pairs']))
    print('      ' + ' '.join('%9s' % m[:9] for m in METRICS))
    for a in METRICS:
        print('  %-6s' % a[:6] + ' '.join('%+9.3f' % out['trend_matrix'][a][b]
                                          for b in METRICS))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
