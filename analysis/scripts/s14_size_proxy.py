#!/usr/bin/env python3
"""A free baseline for the selection score, and how long a score has to run.

Section 6.1 pools the 19 models that four funnels trained in full and finds the
one-epoch score too coarse to order them.  The obvious question a reviewer asks
next is what a practitioner should use instead.  Of the quantities recorded
before any training, the parameter count is the cheapest, and over the pooled
models that have one it orders the outcome better than the score the loop pays
an epoch of training for.  The second part of the script reads the per-epoch
curves of the reference and the best generated model and asks from which epoch
on a score would have ordered the two as full training does.

Reads only analysis/results/s7_proxy_pooled.json and data/curves.dat.  Writes
analysis/results/s14_size_proxy.json and data/sizeproxy.dat.

Used in Section 8 of the article; Figure S8.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import spearman, spearman_p, fisher_ci_spearman

BIG = 4e7   # the three models at or above this size are checked separately


def partial(x, y, z):
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def run(results, data):
    s7 = json.load(open(os.path.join(results, 's7_proxy_pooled.json')))
    mods = [m for m in s7['models'] if m.get('params')]
    n = len(mods)
    lp = [math.log10(m['params']) for m in mods]
    prox = [m['proxy'] for m in mods]
    delta = [m['full'] - m['ref'] for m in mods]
    full = [m['full'] for m in mods]

    out = {'n': n, 'n_pooled': s7['n']}
    for lab, pred in [('size', lp), ('proxy', prox)]:
        r = spearman(pred, delta)
        lo, hi = fisher_ci_spearman(r, n)
        loo = [spearman([pred[j] for j in range(n) if j != i],
                        [delta[j] for j in range(n) if j != i]) for i in range(n)]
        rraw = spearman(pred, full)
        out[lab] = dict(rho=r, ci=[lo, hi], p=spearman_p(r, n),
                        loo=[min(loo), max(loo)], rho_raw=rraw,
                        p_raw=spearman_p(rraw, n))
    out['partial_proxy_given_size'] = partial(prox, delta, lp)
    out['partial_size_given_proxy'] = partial(lp, delta, prox)
    small = [i for i in range(n) if mods[i]['params'] < BIG]
    rs = spearman([lp[i] for i in small], [delta[i] for i in small])
    out['small_only'] = dict(n=len(small), rho=rs, p=spearman_p(rs, len(small)),
                             threshold=BIG)
    out['span_params'] = [min(m['params'] for m in mods),
                          max(m['params'] for m in mods)]
    out['crit_n'] = s7['crit_n']

    # how long a score has to run: the epoch from which the sign of
    # (best generated model minus reference) stays at its final value
    with open(os.path.join(data, 'curves.dat')) as f:
        hdr = f.readline().split()
        rows = [[float(x) for x in l.split()] for l in f if l.strip()]
    c = {h: i for i, h in enumerate(hdr)}
    out['settle'] = {}
    for proto, (g, rf) in {'no_augmentation': ('gen_noaug', 'ref_noaug'),
                           'augmentation': ('gen_aug', 'ref_aug')}.items():
        d = [r[c[g]] - r[c[rf]] for r in rows]
        fin = d[-1]
        k = None
        for i in range(len(d)):
            if all((x < 0) == (fin < 0) for x in d[i:]):
                k = i + 1
                break
        out['settle'][proto] = dict(epoch=k, epoch1=d[0], final=fin,
                                    n_epochs=len(d))

    with open(os.path.join(results, 's14_size_proxy.json'), 'w') as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(data, 'sizeproxy.dat'), 'w') as f:
        f.write('model params proxy full ref delta batch\n')
        for m in mods:
            f.write('%s %d %.4f %.4f %.4f %+.4f %s\n'
                    % (m['id'], m['params'], m['proxy'], m['full'], m['ref'],
                       m['full'] - m['ref'], m['batch'].replace(' ', '_')))

    print('S14  a free baseline for the selection score')
    print('  %d of the %d pooled fully trained models record a parameter count '
          '(%.2f M to %.2f M)'
          % (n, s7['n'], out['span_params'][0] / 1e6, out['span_params'][1] / 1e6))
    for lab in ['size', 'proxy']:
        v = out[lab]
        print('    %-5s against the difference to the in-batch reference: '
              'rho = %+.3f [%+.3f, %+.3f], p = %.4f (leave-one-out %+.3f to %+.3f)'
              % (lab, v['rho'], v['ci'][0], v['ci'][1], v['p'], v['loo'][0],
                 v['loo'][1]))
    print('  partial rho(score | size) = %+.3f, partial rho(size | score) = %+.3f'
          % (out['partial_proxy_given_size'], out['partial_size_given_proxy']))
    print('  excluding the %d models at or above %.0f M (n = %d): rho = %+.3f, '
          'p = %.3f'
          % (n - out['small_only']['n'], BIG / 1e6, out['small_only']['n'],
             out['small_only']['rho'], out['small_only']['p']))
    print('  a two-sided test at n = %d needs |rho| >= %.3f' % (n, out['crit_n']))
    for proto, v in out['settle'].items():
        print('  %s: the difference is %+.4f after one epoch and %+.4f after %d; '
              'its sign settles from epoch %d'
              % (proto.replace('_', ' '), v['epoch1'], v['final'], v['n_epochs'],
                 v['epoch']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
