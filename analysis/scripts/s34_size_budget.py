#!/usr/bin/env python3
"""What the generator's size prior costs, in the currency of Section 6.5.

Section 7.2 reports that the one-epoch accuracy of the generated candidates
tracks log10(parameters) at rho = +0.484, that the conditional median peaks
between 10^6.5 and 10^7, and that 83% of what the generator writes is smaller
than that band.  Stated that way it is a diagnosis without a price, and the
article's own currency can supply one, because what a practitioner spends is
candidates and the budget curve of Section 6.5 says what candidates buy.

The script counts, for each half-decade of parameter count, how often a
candidate reaches a high quantile of the pool's own one-epoch accuracy, which
is the event the loop is sampling for.  The reciprocal of that rate is the
number of candidates a hit costs in that band.  Dividing the pooled rate by the
rate of a band gives the factor by which generating only in that band would
multiply the sampling budget, and 0.0284 ln(factor) prices the factor in best
accuracy on the measured curve.  The whole table is recomputed at four
quantiles (90th to 99th percentile), because the choice of quantile is the one
free decision in the calculation and the conclusion should not rest on it.

Three limits are reported with the result and belong in the text.  The
candidates were not assigned their parameter counts: the generator chose them,
so a band is a population of architectures and not a treatment, and the factor
is an association.  The threshold is a quantile of the same pool, so the rates
are in-sample.  And the corpus pool cannot replicate the ranking, because every
corpus model lies in 10^7 to 10^8 and the two bands it occupies are not the
bands at issue.

Reads data/params_onepoch.dat (shipped with the article) and the reports of
s17 and s26.  Writes analysis/results/s34_size_budget.json and
data/sizebudget.dat.

Used in Section 7.2 (sec:sizebudget), its table, Fig. 18, Algorithm 1, the
reporting checklist, the discussion and the threats section.
"""
import json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson

QUANTILES = [0.90, 0.95, 0.98, 0.99]
HEADLINE_Q = 0.95
RESTRICTIONS = [('10^6-10^7', 6.0, 7.0), ('10^6.5-10^7', 6.5, 7.0),
                ('10^6-10^7.5', 6.0, 7.5)]
MIN_N = 50
CBOOT = 2000
CSEED = 20261126


def _band(p):
    return math.floor(math.log10(p) * 2) / 2


def _cluster_rate_ci(rows, thr, boot=CBOOT, seed=CSEED):
    """Interval for a hit rate that resamples architectures, not candidates.

    A Wilson interval treats the candidates of a band as independent trials.
    They are not: the generator repeats architectures, so the candidates of one
    parameter count are one architecture measured several times.  The parameter
    count is the only repeat key the shipped pool carries, so the bootstrap
    resamples counts with replacement and keeps every candidate of a resampled
    count.
    """
    g = {}
    for prm, a in rows:
        g.setdefault(prm, []).append(a)
    keys = list(g)
    if not keys:
        return (float('nan'), float('nan')), 0
    rnd = random.Random(seed)
    vals = []
    for _ in range(boot):
        hits = tot = 0
        for _ in range(len(keys)):
            for a in g[keys[rnd.randrange(len(keys))]]:
                tot += 1
                hits += 1 if a > thr else 0
        vals.append(hits / tot if tot else 0.0)
    vals.sort()
    lo = vals[max(0, int(round(0.025 * (len(vals) - 1))))]
    hi = vals[min(len(vals) - 1, int(round(0.975 * (len(vals) - 1))))]
    return (lo, hi), len(keys)


def run(results, data):
    b = json.load(open(os.path.join(results, 's26_budget_currency.json')))['fit']['b']
    pools = {'generated': [], 'corpus': []}
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        ip, ia, isrc = hdr.index('params'), hdr.index('accuracy'), hdr.index('source')
        for ln in fh:
            f = ln.split()
            pools[f[isrc]].append((float(f[ip]), float(f[ia])))

    out = dict(budget_slope=b, headline_quantile=HEADLINE_Q, min_band_n=MIN_N, pools={})
    for pool, rows in pools.items():
        acc = sorted(a for _, a in rows)
        n = len(rows)
        bands = {}
        for p, a in rows:
            bands.setdefault(_band(p), []).append(a)
        per_q = {}
        for q in QUANTILES:
            thr = acc[int(q * len(acc))]
            pooled = sum(1 for _, a in rows if a > thr) / n
            tab = []
            for bd in sorted(bands):
                xs = bands[bd]
                k = sum(1 for a in xs if a > thr)
                rate = k / len(xs)
                brows = [(prm, a) for prm, a in rows if _band(prm) == bd]
                cci, ncl = _cluster_rate_ci(brows, thr)
                hit_counts = len(set(prm for prm, a in brows if a > thr))
                tab.append(dict(band=bd, n=len(xs), share_of_pool=len(xs) / n,
                                median=sorted(xs)[len(xs) // 2], hits=k, rate=rate,
                                wilson=wilson(k, len(xs)),
                                distinct_counts=ncl, distinct_hit_counts=hit_counts,
                                cluster_ci=list(cci), cluster_ci_degenerate=(k == 0),
                                per_hit=(1 / rate) if rate else None,
                                factor=(rate / pooled) if rate else 0.0))
            ok = [t for t in tab if t['n'] >= MIN_N]
            best = max(ok, key=lambda t: t['rate'])
            restr = []
            for label, lo, hi in RESTRICTIONS:
                sel = [(p, a) for p, a in rows if lo <= _band(p) < hi]
                if not sel:
                    restr.append(dict(label=label, n=0, share_of_pool=0.0, hits=0,
                                      rate=None, wilson=(float('nan'), float('nan')),
                                      per_hit=None, factor=None, priced=None))
                    continue
                k = sum(1 for _, a in sel if a > thr)
                rate = k / len(sel)
                cci, ncl = _cluster_rate_ci(sel, thr)
                restr.append(dict(label=label, n=len(sel), share_of_pool=len(sel) / n,
                                  hits=k, rate=rate, wilson=wilson(k, len(sel)),
                                  distinct_counts=ncl,
                                  distinct_hit_counts=len(set(prm for prm, a in sel
                                                              if a > thr)),
                                  cluster_ci=list(cci), cluster_ci_degenerate=(k == 0),
                                  per_hit=1 / rate if rate else None,
                                  factor=rate / pooled,
                                  priced=b * math.log(rate / pooled) if rate else None,
                                  priced_ci=[b * math.log(cci[0] / pooled) if cci[0] > 0
                                             else None,
                                             b * math.log(cci[1] / pooled) if cci[1] > 0
                                             else None]))
            per_q['%.2f' % q] = dict(
                quantile=q, threshold=thr, pooled_rate=pooled,
                pooled_per_hit=1 / pooled, bands=tab,
                best_band=dict(band=best['band'], rate=best['rate'], n=best['n'],
                               factor=best['factor'],
                               priced=b * math.log(best['factor'])),
                restrictions=restr,
                spread=best['rate'] / min(t['rate'] for t in ok if t['rate'] > 0),
                dead_bands=[t['band'] for t in ok if t['rate'] == 0],
                dead_share=sum(t['share_of_pool'] for t in ok if t['rate'] == 0),
                below_best_share=sum(t['share_of_pool'] for t in tab
                                     if t['band'] < best['band']),
                below_best_max_rate=max([t['rate'] for t in tab
                                         if t['band'] < best['band']] or [0.0]))
        out['pools'][pool] = dict(n=n, bands_present=sorted(bands),
                                  band_sizes={('%.1f' % k): len(v) for k, v in bands.items()},
                                  by_quantile=per_q)

    G = out['pools']['generated']['by_quantile']['%.2f' % HEADLINE_Q]
    ft = json.load(open(os.path.join(results, 's26_budget_currency.json'))
                   )['conversions']['fine_tuning_yield']
    out['headline'] = dict(
        threshold=G['threshold'], pooled_per_hit=G['pooled_per_hit'],
        best_band=G['best_band'], spread=G['spread'],
        restrictions=G['restrictions'],
        fine_tuning_equivalent=ft['accuracy_equivalent'],
        fine_tuning_factor=ft['factor'],
        ratio_to_fine_tuning=G['best_band']['priced'] / ft['accuracy_equivalent'],
        priced_range=[min(r['priced'] for q in out['pools']['generated']['by_quantile'].values()
                          for r in q['restrictions'] if r['label'] == '10^6-10^7'),
                      max(r['priced'] for q in out['pools']['generated']['by_quantile'].values()
                          for r in q['restrictions'] if r['label'] == '10^6-10^7')],
        priced_range_narrow=[min(r['priced'] for q in out['pools']['generated']['by_quantile'].values()
                                 for r in q['restrictions'] if r['label'] == '10^6.5-10^7'),
                             max(r['priced'] for q in out['pools']['generated']['by_quantile'].values()
                                 for r in q['restrictions'] if r['label'] == '10^6.5-10^7')])

    with open(os.path.join(results, 's34_size_budget.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'sizebudget.dat'), 'w') as fh:
        fh.write('band n counts share median rate lo hi clo chi per_hit factor\n')
        for t in G['bands']:
            fh.write('%.1f %d %d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %s %.4f\n' % (
                t['band'], t['n'], t['distinct_counts'], t['share_of_pool'], t['median'],
                t['rate'], t['wilson'][0], t['wilson'][1],
                t['cluster_ci'][0], t['cluster_ci'][1],
                ('%.2f' % t['per_hit']) if t['per_hit'] else 'nan', t['factor']))
        fh.write('# quantile threshold pooled_per_hit factor_6_7 priced_6_7 factor_65_7 '
                 'priced_65_7 priced_6_7_lo priced_6_7_hi priced_65_7_lo priced_65_7_hi\n')
        for q in QUANTILES:
            Q = out['pools']['generated']['by_quantile']['%.2f' % q]
            r1 = [r for r in Q['restrictions'] if r['label'] == '10^6-10^7'][0]
            r2 = [r for r in Q['restrictions'] if r['label'] == '10^6.5-10^7'][0]
            def _f(v):
                # the lower bound is unbounded below when a resample contains no
                # hit at all, which happens at the 99th percentile
                return 'nan' if v is None else '%.5f' % v
            fh.write('# %.2f %.5f %.3f %.4f %.5f %.4f %.5f %s %s %s %s\n' % (
                q, Q['threshold'], Q['pooled_per_hit'], r1['factor'], r1['priced'],
                r2['factor'], r2['priced'],
                _f(r1['priced_ci'][0]), _f(r1['priced_ci'][1]),
                _f(r2['priced_ci'][0]), _f(r2['priced_ci'][1])))

    print('s34 what the generator size prior costs, in candidates')
    print('  budget curve slope %.4f per e-fold of candidates (s26)' % b)
    print('  generated pool, threshold = the %.0fth percentile of its own one-epoch accuracy '
          '(%.4f)' % (100 * HEADLINE_Q, G['threshold']))
    print('    band        n  counts  share   median   hit rate   Wilson 95%%      runs of the '
          'architecture bootstrap   per hit   factor')
    for t in G['bands']:
        ph = '%8.1f' % t['per_hit'] if t['per_hit'] else '     inf'
        cc = ('   not estimable' if t['cluster_ci_degenerate']
              else '[%.3f,%.3f]' % (t['cluster_ci'][0], t['cluster_ci'][1]))
        print('    10^%-4.1f %5d   %4d   %5.1f%%   %.4f   %.4f [%.3f,%.3f]  %-15s %s   %5.2f'
              % (t['band'], t['n'], t['distinct_counts'], 100 * t['share_of_pool'],
                 t['median'], t['rate'], t['wilson'][0], t['wilson'][1], cc, ph, t['factor']))
    print('    "counts" is the number of distinct parameter counts the band holds: the hit rate '
          'is a rate over candidates, of which the generator writes several per architecture, so '
          'the Wilson interval is an i.i.d. one and the architecture bootstrap, which resamples '
          'parameter counts, is the interval to read.  Where a band has no hit at all the '
          'bootstrap cannot bound the rate above zero and the Wilson figure is the only upper '
          'bound available.')
    print('    pooled: %.4f, i.e. %.1f candidates per hit; over the bands holding at least %d '
          'candidates the best rate is %.1f times the smallest non-zero one'
          % (G['pooled_rate'], G['pooled_per_hit'], MIN_N, G['spread']))
    print('    %d of those bands produce no hit at all and hold %.1f%% of the pool; everything '
          'below the best band holds %.1f%% of it at a hit rate of at most %.4f'
          % (len(G['dead_bands']), 100 * G['dead_share'], 100 * G['below_best_share'],
             G['below_best_max_rate']))
    print('  restricting generation to a band:')
    for r in G['restrictions']:
        print('    %-12s %4d candidates in %3d architecture sizes (%4.1f%% of the pool)  hit '
              'rate %.4f  %.1f per hit  budget factor %.2f  worth %+.4f (%+.4f to %+.4f '
              'resampling architectures)'
              % (r['label'], r['n'], r['distinct_counts'], 100 * r['share_of_pool'],
                 r['rate'], r['per_hit'], r['factor'], r['priced'],
                 r['priced_ci'][0], r['priced_ci'][1]))
    print('  over the four quantiles the factor for 10^6-10^7 is worth %+.4f to %+.4f and for '
          '10^6.5-10^7 %+.4f to %+.4f'
          % (out['headline']['priced_range'][0], out['headline']['priced_range'][1],
             out['headline']['priced_range_narrow'][0], out['headline']['priced_range_narrow'][1]))
    R6 = {r['label']: r for r in G['restrictions']}
    out['headline']['priced_ci'] = {k: v['priced_ci'] for k, v in R6.items()}
    out['headline']['above_fine_tuning_at_lower_bound'] = {
        k: (v['priced_ci'][0] is not None
            and v['priced_ci'][0] > out['headline']['fine_tuning_equivalent'])
        for k, v in R6.items()}
    print('  resampling architectures rather than candidates, 10^6-10^7 is worth %+.4f to %+.4f '
          'and 10^6.5-10^7 %+.4f to %+.4f, so both intervals reach below the fine-tuning and the '
          'ordering rests on the point estimates'
          % (R6['10^6-10^7']['priced_ci'][0], R6['10^6-10^7']['priced_ci'][1],
             R6['10^6.5-10^7']['priced_ci'][0], R6['10^6.5-10^7']['priced_ci'][1]))
    print('  against %+.4f for the whole measurable effect of the fine-tuning (a %.2f-fold budget), '
          'a ratio of %.1f'
          % (out['headline']['fine_tuning_equivalent'], out['headline']['fine_tuning_factor'],
             out['headline']['ratio_to_fine_tuning']))
    C = out['pools']['corpus']
    print('  the corpus pool cannot replicate the ranking: all %d of its models lie in the bands '
          '%s' % (C['n'], ', '.join('10^%.1f' % b_ for b_ in C['bands_present'])))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
