#!/usr/bin/env python3
"""How precisely each run's turn is located, and what that leaves for a covariate.

The prediction interval for the cycle at which the held-out loss turns upward is
40.6 cycles wide at six runs, and s50 prices it as the one open question that
more runs cannot buy, because the width converges to 2 z sigma with a
between-run spread of sigma = 7.31 cycles.  That reading assumes the 7.31 is the
spread of the turn itself.  It is computed from six argmins, and an argmin of a
noisy series carries an error of its own, so part of the 7.31 could be
measurement rather than spread --- in which case a better estimator, not a
covariate, would narrow the interval.

This script settles which.  The article's own description of the trajectory ---
falling to a minimum and rising monotonically after it --- is itself a model, and
it is the model a valley-isotonic regression fits: least squares subject to
non-increasing up to a changepoint and non-decreasing after it, with the
changepoint chosen by least squares over all of them.  It needs no functional
form, no smoothing bandwidth and no distributional assumption, and unlike the
bare argmin it supplies an uncertainty, by resampling the residuals of its own
fit and re-locating the turn.  The two estimators are reported side by side,
because an estimator that moved the turns would be a different result from one
that kept them and priced them.

The within-run uncertainty is then taken out of the between-run variance, which
splits the 7.31 into the part a better measurement could remove and the part a
covariate has to explain, and s64's covariate is given the share of the
remainder it accounts for.

Reads data/htraj50.dat and the reports of s1, s50 and s64 where they are
present.  Writes analysis/results/s78_turn_precision.json and data/turnprec.dat.
Standard library only.

Used in Sections S3, S8.1, S8.2 and S15.1 of the supplement.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lib_stats import t_crit                                 # noqa: E402

SEED = 20261206
BOOT = 4000


def read_traj(data):
    with open(os.path.join(data, 'htraj50.dat')) as fh:
        head = fh.readline().split()
        rows = [[float(x) for x in line.split()] for line in fh if line.strip()]
    series = {}
    for c in head:
        if c.endswith('_H'):
            i = head.index(c)
            series[c[:-2]] = [r[i] for r in rows]
    return series


def pava_dec(y):
    """Least-squares non-increasing fit, by pooling adjacent violators."""
    lev = [[v, 1] for v in y]
    i = 0
    while i < len(lev) - 1:
        if lev[i][0] < lev[i + 1][0] - 1e-15:
            s = lev[i][0] * lev[i][1] + lev[i + 1][0] * lev[i + 1][1]
            w = lev[i][1] + lev[i + 1][1]
            lev[i:i + 2] = [[s / w, w]]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for v, w in lev:
        out += [v] * w
    return out


def pava_inc(y):
    return [-v for v in pava_dec([-v for v in y])]


def valley(y):
    """Decreasing then increasing, changepoint by least squares."""
    n = len(y)
    best = None
    for c in range(2, n):
        a = pava_dec(y[:c])
        b = pava_inc(y[c - 1:])
        fit = a[:-1] + [min(a[-1], b[0])] + b[1:]
        rss = sum((y[i] - fit[i]) ** 2 for i in range(n))
        if best is None or rss < best[2]:
            best = (c, fit, rss)
    return best


def mean(v):
    return sum(v) / len(v)


def variance(v):
    m = mean(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def run(results='analysis/results', data='data'):
    series = read_traj(data)
    names = sorted(series)
    rnd = random.Random(SEED)

    rows = []
    for name in names:
        y = series[name]
        c, fit, rss = valley(y)
        resid = [yi - fi for yi, fi in zip(y, fit)]
        argmin = 1 + min(range(len(y)), key=lambda i: y[i])
        draws = []
        for _ in range(BOOT):
            ys = [fit[i] + resid[rnd.randrange(len(resid))] for i in range(len(y))]
            draws.append(valley(ys)[0])
        draws.sort()
        lo, hi = draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws))]
        m = mean(draws)
        se = math.sqrt(sum((x - m) ** 2 for x in draws) / len(draws))
        rows.append(dict(run=name, argmin=argmin, valley=c, lo=lo, hi=hi, se=se,
                         agrees_with_argmin=(c == argmin), rss=rss))

    turns = [r['valley'] for r in rows]
    argmins = [r['argmin'] for r in rows]
    within = mean([r['se'] ** 2 for r in rows])
    total = variance(turns)
    true = max(0.0, total - within)
    k = len(rows)
    tq = t_crit(k - 1)
    pi_raw = 2 * tq * math.sqrt(total) * math.sqrt(1 + 1.0 / k)
    pi_true = 2 * tq * math.sqrt(true) * math.sqrt(1 + 1.0 / k)

    out = dict(seed=SEED, boot=BOOT, t_quantile=tq, runs=rows,
               agreement_with_argmin=sum(1 for r in rows if r['agrees_with_argmin']),
               spread=dict(turns=turns, argmins=argmins,
                           mean=mean(turns), sd=math.sqrt(total),
                           sd_argmin=math.sqrt(variance(argmins)),
                           within_run_se_mean=mean([r['se'] for r in rows]),
                           within_run_variance=within,
                           total_variance=total,
                           measurement_share=within / total if total else float('nan'),
                           true_sd=math.sqrt(true)),
               prediction_interval=dict(raw_width=pi_raw, corrected_width=pi_true,
                                        narrowing=pi_raw - pi_true))

    s64 = os.path.join(results, 's64_turn_covariate.json')
    if os.path.exists(s64):
        r64 = json.load(open(s64))
        try:
            share = r64['original']['variance_components']['eta2']
        except Exception:
            share = None
        if share is not None:
            out['covariate'] = dict(
                generator_share_of_the_observed_spread=share,
                measurement_share=within / total if total else float('nan'),
                residual_share=max(0.0, 1.0 - share - (within / total if total else 0.0)))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's78_turn_precision.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    with open(os.path.join(data, 'turnprec.dat'), 'w') as fh:
        fh.write('run argmin valley lo hi se\n')
        for r in rows:
            fh.write('%s %d %d %d %d %.4f\n'
                     % (r['run'], r['argmin'], r['valley'], r['lo'], r['hi'], r['se']))

    print('s78 how precisely the turn is located')
    print('  %-22s %7s %7s %-12s %7s' % ('run', 'argmin', 'valley', '95% CI', 'SE'))
    for r in rows:
        print('  %-22s %7d %7d [%2d, %2d]    %7.2f'
              % (r['run'], r['argmin'], r['valley'], r['lo'], r['hi'], r['se']))
    s = out['spread']
    print('  the valley fit reproduces the argmin in %d of %d runs'
          % (out['agreement_with_argmin'], len(rows)))
    print('  between-run SD %.2f cycles; mean within-run SE %.2f cycles, so measurement is '
          '%.1f%% of the observed variance and the true spread is %.2f cycles'
          % (s['sd'], s['within_run_se_mean'], 100 * s['measurement_share'], s['true_sd']))
    p = out['prediction_interval']
    print('  the 95%% prediction interval for one further run: %.1f cycles as the spread stands, '
          '%.1f once measurement is removed --- a narrowing of %.1f cycles'
          % (p['raw_width'], p['corrected_width'], p['narrowing']))
    if 'covariate' in out:
        c = out['covariate']
        print('  so of the observed spread the generator explains %.1f%%, the measurement %.1f%% '
              'and nothing else more than %.1f%%'
              % (100 * c['generator_share_of_the_observed_spread'],
                 100 * c['measurement_share'], 100 * c['residual_share']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
