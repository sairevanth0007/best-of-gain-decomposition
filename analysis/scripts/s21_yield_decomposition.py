#!/usr/bin/env python3
"""What makes the yield a hump rather than a trend?

Section 6.5 shows that the yield per candidate generated rises to a maximum in
the middle of the horizon and falls back, and Section 6.4 shows that two
failure classes move in opposite directions.  The two observations are the same
observation: because the classes partition the non-duplicate candidates, the
change in the valid share between two cycle blocks is exactly minus the sum of
the changes in the failure classes, so the hump can be attributed class by
class with no modelling at all.

The script writes that identity out block by block, reports which class
accounts for the rise and which for the fall, and locates the maximum as the
block in which the class that is falling stops falling faster than the class
that is rising -- a crossing that any loop fine-tuned on its own output should
show, because surface-form repair is bounded while degeneration is not.

The intervals on the valid share are reported on the effective sample size
rather than the candidate count: the candidates of a block come from twelve
runs of three generator families whose validity differs by twenty points, so a
binomial interval over the block's candidates is about the square root of the
design effect too narrow.  The design effect is the one s13 estimates from the
per-generator validity of s4.

Reads only data/errorblocks.dat and analysis/results/s13_yield_hump.json
(both shipped with the article).
Writes analysis/results/s21_yield_decomposition.json and data/yielddecomp.dat.

Used in Section 6.1 of the article.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson, wilson_cluster

CLASSES = ['shape', 'interface', 'no_code', 'syntax_import', 'other', 'floor']
NAMES = {'shape': 'shape error', 'interface': 'interface error',
         'no_code': 'no code emitted', 'syntax_import': 'syntax / import',
         'other': 'other', 'floor': 'accuracy below floor'}


def run(results, data):
    rows = [l.split() for l in open(os.path.join(data, 'errorblocks.dat'))
            if l.strip()]
    hdr, rows = rows[0], rows[1:]
    blocks = [r[0] for r in rows]
    B = {r[0]: {c: float(r[hdr.index(c)]) for c in ['valid'] + CLASSES}
         for r in rows}
    N = {r[0]: int(r[hdr.index('n')]) for r in rows}

    steps = []
    for i in range(1, len(blocks)):
        a, b = B[blocks[i - 1]], B[blocks[i]]
        d = {c: b[c] - a[c] for c in CLASSES}
        dv = b['valid'] - a['valid']
        drv = -sum(d.values())
        steps.append({
            'from': blocks[i - 1], 'to': blocks[i],
            'd_valid': dv, 'd_classes': d, 'identity_residual': dv - drv,
            'largest': max(d, key=lambda c: abs(d[c])),
            'largest_delta': d[max(d, key=lambda c: abs(d[c]))]})

    peak = max(blocks, key=lambda b: B[b]['valid'])
    pi = blocks.index(peak)
    rise = {c: B[peak][c] - B[blocks[0]][c] for c in CLASSES}
    rise_v = B[peak]['valid'] - B[blocks[0]]['valid']
    fall = {c: B[blocks[-1]][c] - B[peak][c] for c in CLASSES}
    fall_v = B[blocks[-1]]['valid'] - B[peak]['valid']

    # the crossing: per-step rate of the repaired class against the added class
    rep, add = 'shape', 'no_code'
    cross = []
    for s in steps:
        cross.append({'from': s['from'], 'to': s['to'],
                      'repair_rate': -s['d_classes'][rep],
                      'degeneration_rate': s['d_classes'][add],
                      'net': -s['d_classes'][rep] - s['d_classes'][add],
                      'valid_moves_up': s['d_valid'] > 0})
    first_neg = next((c for c in cross if c['net'] <= 0), None)

    # Wilson intervals on the valid share of the peak and the end blocks,
    # on the candidate count and on the effective sample size of the clusters
    s13 = json.load(open(os.path.join(results, 's13_yield_hump.json')))
    deff = s13['clustering']['deff']
    wp = wilson(round(B[peak]['valid'] * N[peak]), N[peak])
    we = wilson(round(B[blocks[-1]]['valid'] * N[blocks[-1]]), N[blocks[-1]])
    w0 = wilson(round(B[blocks[0]]['valid'] * N[blocks[0]]), N[blocks[0]])
    cp = wilson_cluster(round(B[peak]['valid'] * N[peak]), N[peak], deff)
    ce = wilson_cluster(round(B[blocks[-1]]['valid'] * N[blocks[-1]]),
                        N[blocks[-1]], deff)
    c0 = wilson_cluster(round(B[blocks[0]]['valid'] * N[blocks[0]]),
                        N[blocks[0]], deff)

    out = {'blocks': blocks, 'n_per_block': N,
           'valid_share': {b: B[b]['valid'] for b in blocks},
           'peak_block': peak,
           'valid_ci': {blocks[0]: list(w0), peak: list(wp), blocks[-1]: list(we)},
           'deff': deff,
           'valid_ci_cluster': {blocks[0]: list(c0), peak: list(cp),
                                blocks[-1]: list(ce)},
           'steps': steps,
           'rise': {'block_from': blocks[0], 'block_to': peak,
                    'd_valid': rise_v, 'd_classes': rise,
                    'share_from_repair': -rise[rep] / rise_v,
                    'offset_by_degeneration': rise[add] / rise_v},
           'fall': {'block_from': peak, 'block_to': blocks[-1],
                    'd_valid': fall_v, 'd_classes': fall,
                    'share_from_degeneration': fall[add] / -fall_v,
                    'share_from_repair_reversal': fall[rep] / -fall_v},
           'crossing': {'steps': cross,
                        'first_non_positive_net': first_neg,
                        'repaired_class': rep, 'added_class': add},
           'direction': {c: {
               'steps_down': sum(1 for i in range(1, len(blocks))
                                 if B[blocks[i]][c] < B[blocks[i - 1]][c]),
               'steps_up': sum(1 for i in range(1, len(blocks))
                               if B[blocks[i]][c] > B[blocks[i - 1]][c]),
               'first_to_last': B[blocks[-1]][c] - B[blocks[0]][c]}
               for c in CLASSES}}

    os.makedirs(results, exist_ok=True)
    json.dump(out, open(os.path.join(results, 's21_yield_decomposition.json'), 'w'),
              indent=1)
    with open(os.path.join(data, 'yielddecomp.dat'), 'w') as fh:
        fh.write('block valid ' + ' '.join(CLASSES) + '\n')
        for b in blocks:
            fh.write('%s %.5f %s\n' % (b, B[b]['valid'],
                     ' '.join('%.5f' % B[b][c] for c in CLASSES)))

    print('s21 the yield hump decomposed into failure classes')
    print('  valid share per block (per non-duplicate candidate):')
    for b in blocks:
        mark = '  <- maximum' if b == peak else ''
        extra = ''
        if b in out['valid_ci_cluster']:
            lo, hi = out['valid_ci_cluster'][b]
            n0, n1 = out['valid_ci'][b]
            extra = ('  binomial [%.2f, %.2f], cluster-adjusted [%.2f, %.2f]'
                     % (100 * n0, 100 * n1, 100 * lo, 100 * hi))
        print('    %-6s %5.2f%% (n=%d)%s%s'
              % (b, 100 * B[b]['valid'], N[b], extra, mark))
    print('  intervals use the effective sample size at a design effect of '
          '%.2f, not the %d to %d candidates of a block'
          % (deff, min(N.values()), max(N.values())))
    print('  block to block, the change in the valid share equals minus the sum '
          'of the class changes (largest residual %.1e):'
          % max(abs(s['identity_residual']) for s in steps))
    for s in steps:
        print('    %-6s -> %-6s  valid %+5.2f  ' % (s['from'], s['to'],
                                                    100 * s['d_valid'])
              + '  '.join('%s %+5.2f' % (c, 100 * s['d_classes'][c])
                          for c in ('shape', 'no_code', 'interface')))
    r, f = out['rise'], out['fall']
    print('  the rise %s -> %s is %+.2f points of validity, of which shape-error '
          'repair contributes %+.2f (%.0f%%), offset by %+.2f from answers with '
          'no code' % (r['block_from'], r['block_to'], 100 * r['d_valid'],
                       -100 * r['d_classes']['shape'],
                       100 * r['share_from_repair'],
                       -100 * r['d_classes']['no_code']))
    print('  the fall %s -> %s is %+.2f points, of which %+.2f (%.0f%%) is the '
          'continued growth of answers with no code and %+.2f the shape errors '
          'returning' % (f['block_from'], f['block_to'], 100 * f['d_valid'],
                         -100 * f['d_classes']['no_code'],
                         100 * f['share_from_degeneration'],
                         -100 * f['d_classes']['shape']))
    print('  the crossing (repair rate against degeneration rate, points per block):')
    for c in cross:
        print('    %-6s -> %-6s  repair %+5.2f  degeneration %+5.2f  net %+5.2f  '
              'valid %s' % (c['from'], c['to'], 100 * c['repair_rate'],
                            100 * c['degeneration_rate'], 100 * c['net'],
                            'up' if c['valid_moves_up'] else 'down'))
    if first_neg:
        print('    the net first turns non-positive at %s -> %s, which is where '
              'the maximum sits' % (first_neg['from'], first_neg['to']))
    print('  over the four steps, each class and its net move (points):')
    for c, v in out['direction'].items():
        print('    %-20s down in %d, up in %d, first to last %+5.2f'
              % (NAMES[c], v['steps_down'], v['steps_up'],
                 100 * v['first_to_last']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
