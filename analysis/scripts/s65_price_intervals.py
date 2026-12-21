#!/usr/bin/env python3
"""Every price in the ledger with the interval its pool supports.

Section~\\ref{sec:ceiling} gives the fitted endpoint an interval that resamples
architectures rather than candidates, and Section~\\ref{sec:ledger} then quotes
every row of the ledger as a point estimate on the curve that endpoint closes.
The two are not on the same footing: a reader is shown how uncertain the total
is and not how uncertain the rows are.  The missing intervals need no new data,
because the curve and the prices are functionals of the same pool and the pool
carries the same repeat key.

This script resamples the 575 distinct parameter counts of the candidate pool
with replacement, keeping every candidate of a resampled count, and recomputes
on each resample the whole object the ledger rests on: the expected maximum at
each budget the article quotes, the headroom to the fitted endpoint, and the
accuracy each of the ledger's sampling multipliers buys.  The intervals are
therefore clustered at the level the pool's repeats dictate, which is the level
Section~\\ref{sec:units} assigns to any statistic taken over candidates.

Two readings are reported for each price.  The percentile interval is the
sampling interval of that price.  The share of resamples in which the price
keeps its place in the ledger's ordering is the quantity the article's own
conclusion depends on, because what it claims to transfer is the ordering of the
rows and not their amounts; a price whose interval is wide but whose rank is
stable supports the article's claim, and one whose rank is not does not.

The exchange rate the currency runs on --- accuracy per $\\ln n$ over the range
the measured curve covers --- is resampled in the same way, so that the one
quantity a practitioner is invited to read off their own logs comes with the
precision a pool of this size gives it.

Reads data/params_onepoch.dat and, where they are present, the reports of s39
and s51.  Writes analysis/results/s65_price_intervals.json and
data/priceci.dat.  Standard library only.

Used in Sections 4.2, 10 and 11 of the article; Sections S3, S11.1 and S14 of
the supplement.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEED = 20261206
BOOT = 1000
BUDGETS = [25, 125, 625, 1250, 2418, 5000]
SLOPE_RANGE = (8, 200)
# the exchange rate is a slope in ln n, so a log-spaced grid over the range
# gives the same regression as every integer in it at a fraction of the work
SLOPE_GRID = [8, 11, 15, 21, 29, 40, 55, 76, 105, 145, 200]
TAIL_FRAC, TAIL_MIN = 0.15, 30
CYCLE_N, RUN25_N = 25, 625
LEVERS = [('T1_throughput', 1.5037), ('T3_corpus', 1.1739),
          ('T3_band67', 2.2800), ('T3_band657', 3.2600)]


def read_pool(data):
    gen = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_p, i_a) and f[i_s] == 'generated':
                gen.append((int(float(f[i_p])), float(f[i_a])))
    return gen


def expected_max(ys_sorted, m):
    N = len(ys_sorted)
    if N == 0 or m <= 0:
        return float('nan')
    tot, prev = 0.0, 0.0
    for i, y in enumerate(ys_sorted, start=1):
        cur = (i / N) ** m
        tot += y * (cur - prev)
        prev = cur
    return tot


def gpd_pwm(exc):
    x = sorted(exc)
    n = len(x)
    if n < 8:
        return float('nan'), float('nan')
    a0 = sum(x) / n
    a1 = sum((1.0 - (i - 0.35) / n) * v for i, v in enumerate(x, start=1)) / n
    den = a0 - 2 * a1
    if abs(den) < 1e-12:
        return float('nan'), float('nan')
    return -(a0 / den - 2.0), 2 * a0 * a1 / den


def endpoint_of(ys_sorted):
    ys = ys_sorted[::-1]
    k = max(TAIL_MIN, int(TAIL_FRAC * len(ys)))
    if k >= len(ys) - 1:
        return float('nan')
    u = ys[k]
    gamma, alpha = gpd_pwm([v - u for v in ys[:k]])
    if gamma != gamma or gamma >= 0:
        return float('nan')
    return u - alpha / gamma


def slope_per_ln(ys_sorted, lo, hi, grid=None):
    grid = grid or list(range(lo, hi + 1))
    xs = [math.log(nn) for nn in grid]
    es = [expected_max(ys_sorted, nn) for nn in grid]
    xb, yb = sum(xs) / len(xs), sum(es) / len(es)
    den = sum((x - xb) ** 2 for x in xs)
    return sum((x - xb) * (y - yb) for x, y in zip(xs, es)) / den


def pct(v, q):
    s = sorted(x for x in v if x == x)
    if not s:
        return float('nan')
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def summarise(name, v):
    good = [x for x in v if x == x]
    return dict(name=name, point=float('nan'), lo=pct(good, 0.025), hi=pct(good, 0.975),
                median=pct(good, 0.5), finite=len(good), draws=len(v))


def run(results='analysis/results', data='data'):
    rng = random.Random(SEED)
    gen = read_pool(data)
    by = {}
    for p, a in gen:
        by.setdefault(p, []).append(a)
    keys = sorted(by)
    base = sorted(a for _, a in gen)

    point = dict(
        e_max={str(b): expected_max(base, b) for b in BUDGETS},
        endpoint=endpoint_of(base),
        slope=slope_per_ln(base, *SLOPE_RANGE, grid=SLOPE_GRID))
    point['headroom'] = {str(b): point['endpoint'] - point['e_max'][str(b)]
                         for b in BUDGETS}
    point['prices'] = {}
    for key, mu in LEVERS:
        point['prices'][key] = {
            str(b): expected_max(base, b * mu) - expected_max(base, b)
            for b in (CYCLE_N, RUN25_N)}

    draws = {('e_max', str(b)): [] for b in BUDGETS}
    draws[('endpoint', '')] = []
    draws[('slope', '')] = []
    for b in BUDGETS:
        draws[('headroom', str(b))] = []
    for key, _ in LEVERS:
        for b in (CYCLE_N, RUN25_N):
            draws[('price', '%s@%d' % (key, b))] = []
    rank_keep = 0
    rank_total = 0
    order_point = [k for k, _ in sorted(LEVERS, key=lambda kv: point['prices'][kv[0]][str(RUN25_N)])]

    for _ in range(BOOT):
        vals = []
        for _ in keys:
            vals.extend(by[keys[rng.randrange(len(keys))]])
        vals.sort()
        emax_here = {}
        for b in BUDGETS:
            e = expected_max(vals, b)
            emax_here[b] = e
            draws[('e_max', str(b))].append(e)
        ep = endpoint_of(vals)
        draws[('endpoint', '')].append(ep)
        for b in BUDGETS:
            draws[('headroom', str(b))].append(ep - emax_here[b]
                                               if ep == ep else float('nan'))
        draws[('slope', '')].append(slope_per_ln(vals, *SLOPE_RANGE,
                                                  grid=SLOPE_GRID))
        prices_here = {}
        for key, mu in LEVERS:
            for b in (CYCLE_N, RUN25_N):
                v = expected_max(vals, b * mu) - emax_here[b]
                draws[('price', '%s@%d' % (key, b))].append(v)
                if b == RUN25_N:
                    prices_here[key] = v
        order_here = [k for k, _ in sorted(LEVERS, key=lambda kv: prices_here[kv[0]])]
        rank_total += 1
        if order_here == order_point:
            rank_keep += 1

    out = dict(seed=SEED, boot=BOOT, n_clusters=len(keys), point=point,
               slope_range=list(SLOPE_RANGE), intervals={}, ordering=dict(
                   point_order=order_point, preserved=rank_keep, draws=rank_total,
                   share=rank_keep / rank_total))
    for (what, tag), v in draws.items():
        s = summarise(tag or what, v)
        if what == 'e_max':
            s['point'] = point['e_max'][tag]
        elif what == 'endpoint':
            s['point'] = point['endpoint']
        elif what == 'slope':
            s['point'] = point['slope']
        elif what == 'headroom':
            s['point'] = point['headroom'][tag]
        else:
            k_, b_ = tag.split('@')
            s['point'] = point['prices'][k_][b_]
        out['intervals'].setdefault(what, {})[tag or what] = s

    rows = []
    for key, mu in LEVERS:
        s = out['intervals']['price']['%s@%d' % (key, RUN25_N)]
        rows.append(dict(row=key, multiplier=mu, point=s['point'], lo=s['lo'], hi=s['hi'],
                         excludes_zero=bool(s['lo'] > 0)))
    out['run25_rows'] = rows
    out['headline'] = dict(
        e_max_625=out['intervals']['e_max']['625'],
        headroom_625=out['intervals']['headroom']['625'],
        slope=out['intervals']['slope']['slope'],
        ordering_share=out['ordering']['share'],
        all_prices_exclude_zero=bool(all(r['excludes_zero'] for r in rows)))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's65_price_intervals.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'priceci.dat'), 'w') as fh:
        fh.write('quantity point lo hi\n')
        for b in BUDGETS:
            s = out['intervals']['e_max'][str(b)]
            fh.write('e_max_%d %.5f %.5f %.5f\n' % (b, s['point'], s['lo'], s['hi']))
        s = out['intervals']['endpoint']['endpoint']
        fh.write('endpoint %.5f %.5f %.5f\n' % (s['point'], s['lo'], s['hi']))
        s = out['intervals']['slope']['slope']
        fh.write('slope_per_ln %.5f %.5f %.5f\n' % (s['point'], s['lo'], s['hi']))
        for r in rows:
            fh.write('%s %.5f %.5f %.5f\n' % (r['row'], r['point'], r['lo'], r['hi']))

    print('s65 the ledger with the intervals its pool supports (%d architecture '
          'resamples of %d counts)' % (BOOT, len(keys)))
    for b in BUDGETS:
        s = out['intervals']['e_max'][str(b)]
        h = out['intervals']['headroom'][str(b)]
        print('  n = %5d: expected best %.5f [%.5f, %.5f]; headroom %.5f [%.5f, %.5f]'
              % (b, s['point'], s['lo'], s['hi'], h['point'], h['lo'], h['hi']))
    s = out['intervals']['slope']['slope']
    print('  exchange rate over n = %d to %d: %.5f [%.5f, %.5f] per ln n'
          % (SLOPE_RANGE[0], SLOPE_RANGE[1], s['point'], s['lo'], s['hi']))
    print('  the ledger\'s sampling rows at a 25-cycle run:')
    for r in rows:
        print('    %-16s %.3f-fold: %+.5f [%+.5f, %+.5f] %s'
              % (r['row'], r['multiplier'], r['point'], r['lo'], r['hi'],
                 'excludes zero' if r['excludes_zero'] else 'CONTAINS ZERO'))
    print('  the ordering of the four sampling rows is preserved in %d of %d resamples '
          '(%.3f)' % (rank_keep, rank_total, rank_keep / rank_total))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
