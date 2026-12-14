#!/usr/bin/env python3
"""How often the loop's own comparisons fall inside the band where the score is
a coin toss.

Section 7.1 measures the resolution of the one-epoch score on the 19 models
that were trained in full: pairs whose scores differ by less than 0.01 are
ordered correctly half the time.  That is a statement about pairs of models,
and a reviewer may reasonably ask how often the loop meets such a pair.  The
candidate log answers it, because the loop's comparisons are not drawn from the
whole pool: it keeps the best of a cycle, so the comparisons that decide its
choice are between the candidates near the top.

For the 2,418 generated candidates with a recorded parameter count, the script
reports the share of pairs whose one-epoch scores differ by less than the
resolving threshold -- over the whole pool, and over the top decile, the top
5% and the top 2%, which bracket where a cycle's winner is actually chosen.
It also reports the same shares for the corpus pool, and the number of
candidates inside the threshold of the pool maximum, which is the number of
candidates the score cannot separate from the best one it has.

Pair counts are exact: the pools are small enough to enumerate every pair.

Reads data/params_onepoch.dat (shipped with the article) and the report of
s18 for the resolving threshold.  Writes
analysis/results/s32_tie_band.json and data/tieband.dat.

Used in Section 7.1 (sec:funnel), Fig. 17, the reporting checklist and the
discussion.
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson

DEPTHS = [('whole pool', 1.00), ('top 25%', 0.25), ('top decile', 0.10),
          ('top 5%', 0.05), ('top 2%', 0.02)]


def _share_within(xs, thr):
    """exact share of unordered pairs closer together than thr"""
    xs = sorted(xs)
    n = len(xs)
    close = 0
    j = 0
    for i in range(n):
        if j < i + 1:
            j = i + 1
        while j < n and xs[j] - xs[i] < thr:
            j += 1
        close += j - i - 1
    return close, n * (n - 1) // 2


def run(results, data):
    s18 = json.load(open(os.path.join(results, 's18_score_resolution.json')))
    thr = s18['resolving_threshold']
    span = s18['score_span']
    pools = {'generated': [], 'corpus': []}
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        ia, isrc = hdr.index('accuracy'), hdr.index('source')
        for ln in fh:
            f = ln.split()
            pools[f[isrc]].append(float(f[ia]))

    out = dict(resolving_threshold=thr, selected_span=span, pools={})
    for pool, xs in pools.items():
        xs = sorted(xs)
        n = len(xs)
        rows = []
        for label, frac in DEPTHS:
            top = xs[int(math.ceil((1 - frac) * n)):] if frac < 1 else xs
            close, total = _share_within(top, thr)
            rows.append(dict(depth=label, fraction=frac, n=len(top),
                             pairs=total, close=close,
                             share=close / total if total else float('nan')))
        near_max = sum(1 for v in xs if xs[-1] - v < thr)
        out['pools'][pool] = dict(
            n=n, maximum=xs[-1], median=xs[n // 2], depths=rows,
            within_thr_of_max=near_max,
            within_thr_of_max_share=near_max / n,
            ratio_top_decile_to_pool=rows[2]['share'] / rows[0]['share'])

    g = out['pools']['generated']
    out['headline'] = dict(pool_share=g['depths'][0]['share'],
                           top_decile_share=g['depths'][2]['share'],
                           top5_share=g['depths'][3]['share'],
                           top2_share=g['depths'][4]['share'],
                           ratio=g['ratio_top_decile_to_pool'],
                           tied_with_the_best=g['within_thr_of_max'])

    with open(os.path.join(results, 's32_tie_band.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'tieband.dat'), 'w') as fh:
        fh.write('fraction n_gen share_gen n_cor share_cor\n')
        for k, (label, frac) in enumerate(DEPTHS):
            rg = out['pools']['generated']['depths'][k]
            rc = out['pools']['corpus']['depths'][k]
            fh.write('%.2f %d %.5f %d %.5f\n' % (frac, rg['n'], rg['share'], rc['n'], rc['share']))

    print('s32 how often the loop compares two candidates the score cannot separate')
    print('  resolving threshold of the score (s18): %.3f, against a selected span of %.4f'
          % (thr, span))
    for pool in ('generated', 'corpus'):
        p = out['pools'][pool]
        print('  %s pool, n = %d, maximum %.4f' % (pool, p['n'], p['maximum']))
        print('    depth         n      pairs        pairs closer than %.3f' % thr)
        for r in p['depths']:
            print('    %-12s %5d %10d        %.4f' % (r['depth'], r['n'], r['pairs'], r['share']))
        print('    candidates within %.3f of the pool maximum: %d (%.2f%%)'
              % (thr, p['within_thr_of_max'], 100 * p['within_thr_of_max_share']))
    h = out['headline']
    print('  in the top decile of the generated pool %.1f%% of the pairs are inside the band in '
          'which the score is a coin toss, against %.1f%% over the whole pool, a factor of %.1f'
          % (100 * h['top_decile_share'], 100 * h['pool_share'], h['ratio']))
    print('  and %.1f%% in the top 5%%, %.1f%% in the top 2%%'
          % (100 * h['top5_share'], 100 * h['top2_share']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
