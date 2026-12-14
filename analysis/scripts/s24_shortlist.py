#!/usr/bin/env python3
"""How many candidates a weak score should be allowed to shortlist.

Sections 7.1 and 7.2 establish that the one-epoch score is a weak ranker and
that its resolution is about 0.01.  The decision that follows is not whether to
use the score but how many of its top candidates to train in full, and that is
answerable from the 19 models the four funnels trained under one protocol.

For every shortlist size k the script reports the best full-training outcome
among the k highest-scoring models and the regret against the best of all 19,
and compares it with the expected best of a shortlist of k drawn at random from
the same 19 (the exact expectation over all C(19,k) subsets, not a simulation).
The difference is the value the score adds over not ranking at all; the
shortlist size at which that difference is spent is the recommendation, and the
smallest k whose shortlist contains the best model is the honest upper bound on
a top-1 selection.

The pool is itself the score's own selection -- all 19 were chosen for full
training by the one-epoch score out of the generated candidates -- so the
random baseline is a random draw among the score's own picks and the comparison
measures the score's residual ranking power inside its top slice, which is the
regime a practitioner using it is in.  It does not measure the value of the
first, coarse cut.

Reads only data/proxy_pooled.dat (shipped with the article).  Writes
analysis/results/s24_shortlist.json and data/shortlist.dat.

Used in Section 7.1 (sec:proxypooled), its shortlist table and the reporting
checklist.
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run(results, data):
    rows = []
    with open(os.path.join(data, 'proxy_pooled.dat')) as fh:
        hdr = fh.readline().split()
        for ln in fh:
            f = ln.split()
            rows.append(dict(model=f[0],
                             proxy=float(f[hdr.index('proxy')]),
                             full=float(f[hdr.index('full')]),
                             delta=float(f[hdr.index('delta')].replace('+', ''))))
    n = len(rows)
    fulls = [r['full'] for r in rows]
    deltas = [r['delta'] for r in rows]
    by_proxy = sorted(rows, key=lambda r: -r['proxy'])
    best_full = max(fulls)
    best_delta = max(deltas)
    best_model = [r['model'] for r in rows if r['full'] == best_full]

    def exp_max(values, k):
        tot = 0.0
        cnt = 0
        for c in itertools.combinations(range(len(values)), k):
            tot += max(values[i] for i in c)
            cnt += 1
        return tot / cnt

    table = []
    k_contains = None
    for k in range(1, n + 1):
        sub = by_proxy[:k]
        b = max(r['full'] for r in sub)
        bd = max(r['delta'] for r in sub)
        e = exp_max(fulls, k)
        ed = exp_max(deltas, k)
        if k_contains is None and abs(b - best_full) < 1e-12:
            k_contains = k
        table.append(dict(k=k, best_full=b, regret=best_full - b,
                          random_expected=e, gain=b - e,
                          best_delta=bd, regret_delta=best_delta - bd,
                          random_expected_delta=ed, gain_delta=bd - ed,
                          contains_best=bool(abs(b - best_full) < 1e-12)))

    # where the score's advantage over a random shortlist falls below 0.002
    spent = next((t['k'] for t in table if t['gain'] < 0.002), None)
    # the random shortlist size that matches the score's top-1
    top1 = table[0]['best_full']
    equiv = None
    for k in range(1, n + 1):
        if exp_max(fulls, k) >= top1:
            equiv = k
            break

    out = dict(n=n, best_full=best_full, best_model=best_model,
               best_delta=best_delta, table=table,
               k_shortlist_contains_best=k_contains,
               k_gain_spent=spent, gain_threshold=0.002,
               random_equivalent_of_top1=equiv,
               top1_full=top1, top1_regret=best_full - top1,
               proxy_min=min(r['proxy'] for r in rows),
               proxy_max=max(r['proxy'] for r in rows))

    with open(os.path.join(results, 's24_shortlist.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'shortlist.dat'), 'w') as fh:
        fh.write('k best_full random_expected gain regret\n')
        for t in table:
            fh.write('%d %.5f %.5f %+.5f %.5f\n'
                     % (t['k'], t['best_full'], t['random_expected'], t['gain'], t['regret']))

    print('s24 how many the score should shortlist (%d pooled models)' % n)
    print('  best full-training accuracy in the pool %.4f (%s)' % (best_full, ', '.join(best_model)))
    print('   k | best full | regret | random E[max] | gain of ranking | has best')
    for t in table[:10]:
        print('  %2d |   %.4f  | %.4f |    %.4f     |     %+.4f      |  %s'
              % (t['k'], t['best_full'], t['regret'], t['random_expected'],
                 t['gain'], 'yes' if t['contains_best'] else 'no'))
    print('  top-1 by score forgoes %.4f; the shortlist first contains the best model at k = %d'
          % (out['top1_regret'], k_contains))
    print('  the advantage over a random shortlist of the same size falls below %.3f at k = %s'
          % (out['gain_threshold'], spent))
    print('  a random shortlist of %s matches the score\'s top-1' % equiv)
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
