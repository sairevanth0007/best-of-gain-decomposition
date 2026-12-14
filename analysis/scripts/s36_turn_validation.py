#!/usr/bin/env python3
"""The memorisation turn, tested out of sample.

The turning point of the held-out loss is the article's one positive finding
and the quantity its stopping rules are built on, and it is read off six runs.
Appendix C reports six further runs on the pipeline as it stands at the time of
writing -- three plain and three monitored, different generator build,
different seeds, a probe recorded every cycle -- which were never used to
locate the turn.  They are therefore a held-out test of the only prediction the
six original runs make about a seventh run: that there is a minimum, and where
it falls.

The test is stated before it is run.  From the six original minima the 95%
prediction interval for one further run is
mean +/- t_{.975,5} s sqrt(1 + 1/6); the prediction is that a new run's minimum
lies inside it and that its loss rises afterwards.  The script reports how many
of the six new minima fall inside that interval, inside the narrower observed
range of the original six, the two-sample Welch comparison of the means, and
the paired statement about the depth of the rise, which is the part that does
not transfer: the new runs turn 2.8 times more shallowly, and the monitored arm
-- which sees the probe -- more shallowly still.

Nothing here is fitted to the new runs.  The interval is a prediction interval
and not a confidence interval, so it is the right object: the question is where
one more run will fall, not where the mean of the population is.

Reads data/htraj_min.dat and data/htraj_monitored.dat (shipped with the
article) and the reports of s1 and s3.  Writes
analysis/results/s36_turn_validation.json and data/turnval.dat.

Used in Section 6.3 (sec:htraj), Appendix C, the reporting checklist and the
threats section.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import (mean_sd, t_sf2, sign_test, exact_ranksum,
                       perm_test_2sample)


def _tcrit(df, alpha=0.05):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf2(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _read(path):
    with open(path) as fh:
        hdr = fh.readline().split()
        return [dict(zip(hdr, ln.split())) for ln in fh if ln.strip()]


def run(results, data):
    orig = _read(os.path.join(data, 'htraj_min.dat'))
    new = _read(os.path.join(data, 'htraj_monitored.dat'))
    c0 = [int(r['probe_cycle_min']) for r in orig]
    r0 = [float(r['rise_pct']) for r in orig]
    c1 = [int(r['cycle_min']) for r in new]
    r1 = [float(r['rise_pct']) for r in new]
    arms = [r['arm'] for r in new]

    m0, s0 = mean_sd(c0)
    n0 = len(c0)
    tc = _tcrit(n0 - 1)
    lo = m0 - tc * s0 * math.sqrt(1 + 1.0 / n0)
    hi = m0 + tc * s0 * math.sqrt(1 + 1.0 / n0)
    inside_pi = sum(1 for x in c1 if lo <= x <= hi)
    inside_range = sum(1 for x in c1 if min(c0) <= x <= max(c0))

    m1, s1 = mean_sd(c1)
    se = math.sqrt(s0 * s0 / n0 + s1 * s1 / len(c1))
    tt = (m1 - m0) / se
    df = se ** 4 / ((s0 * s0 / n0) ** 2 / (n0 - 1) + (s1 * s1 / len(c1)) ** 2 / (len(c1) - 1))
    p_welch = t_sf2(tt, df)

    plain = [r1[k] for k in range(len(new)) if arms[k] == 'plain']
    mon = [r1[k] for k in range(len(new)) if arms[k] != 'plain']
    mr0, _ = mean_sd(r0)
    mr1, _ = mean_sd(r1)

    out = dict(
        original=dict(n=n0, minima=sorted(c0), mean=m0, sd=s0,
                      lo=min(c0), hi=max(c0), rises=r0, mean_rise=mr0),
        prediction_interval=dict(level=0.95, t=tc, lo=lo, hi=hi,
                                 width=hi - lo, from_runs=n0),
        new=dict(n=len(c1), minima=sorted(c1), mean=m1, sd=s1, rises=r1,
                 mean_rise=mr1, arms=arms,
                 plain_mean_rise=sum(plain) / len(plain),
                 monitored_mean_rise=sum(mon) / len(mon)),
        inside_prediction_interval=inside_pi,
        inside_observed_range=inside_range,
        all_turn=dict(n=n0 + len(c1),
                      positive=sum(1 for x in r0 + r1 if x > 0),
                      sign_p=sign_test(sum(1 for x in r0 + r1 if x > 0), n0 + len(c1)),
                      smallest=min(r0 + r1)),
        welch=dict(t=tt, df=df, p=p_welch, shift=m1 - m0),
        # Six values against six is too few for the Welch approximation to be
        # taken at face value, and C(12, 6) = 924 is small enough to enumerate,
        # so the location shift and the depth difference are both tested
        # exactly.  The depth difference is the claim the article makes ("the
        # depth is what does not transfer"), so it is tested rather than read
        # off the two means.
        shift_exact=dict(
            diff=m1 - m0,
            p_perm=perm_test_2sample(c1, c0, one_sided='two')[1],
            draws=perm_test_2sample(c1, c0, one_sided='two')[2],
            p_ranksum=exact_ranksum(c1, c0)['p']),
        depth_exact=dict(
            diff=mr0 - mr1,
            p_perm=perm_test_2sample(r0, r1, one_sided='two')[1],
            draws=perm_test_2sample(r0, r1, one_sided='two')[2],
            p_ranksum=exact_ranksum(r0, r1)['p']),
        depth_ratio=mr0 / mr1,
        depth_ratio_plain=mr0 / (sum(plain) / len(plain)),
        depth_ratio_monitored=mr0 / (sum(mon) / len(mon)))

    with open(os.path.join(results, 's36_turn_validation.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'turnval.dat'), 'w') as fh:
        fh.write('set run cycle_min rise_pct inside_pi\n')
        for r in orig:
            fh.write('original %s %s %s 1\n' % (r['run'], r['probe_cycle_min'], r['rise_pct']))
        for r in new:
            c = int(r['cycle_min'])
            fh.write('new %s-%s %d %s %d\n' % (r['arm'], r['seed'], c, r['rise_pct'],
                                               1 if lo <= c <= hi else 0))

    print('s36 the memorisation turn, tested out of sample')
    print('  six original runs: minima at %s, mean %.1f, SD %.1f, rise %+.2f%% on average'
          % (', '.join(str(x) for x in sorted(c0)), m0, s0, mr0))
    print('  95%% prediction interval for one further run, from those six alone: [%.1f, %.1f]'
          % (lo, hi))
    print('  six held-out runs: minima at %s, mean %.1f, SD %.1f'
          % (', '.join(str(x) for x in sorted(c1)), m1, s1))
    print('    inside the prediction interval: %d of %d' % (inside_pi, len(c1)))
    print('    inside the narrower observed range [%d, %d]: %d of %d'
          % (min(c0), max(c0), inside_range, len(c1)))
    se_ = out['shift_exact']
    print('    the location shifts %+.1f cycles: exact permutation p = %.3f '
          'over %d assignments, exact rank-sum p = %.3f (Welch t = %.2f, '
          '%.1f df, p = %.3f)'
          % (se_['diff'], se_['p_perm'], se_['draws'], se_['p_ranksum'],
             tt, df, p_welch))
    a = out['all_turn']
    print('  the loss rises after the minimum in %d of the %d runs of both pipelines '
          '(sign test p = %.2e, smallest rise %+.2f%%)'
          % (a['positive'], a['n'], a['sign_p'], a['smallest']))
    de = out['depth_exact']
    print('  the depth does not transfer: the rise is %+.2f%% in the original runs against %+.2f%% '
          'in the new ones, a factor of %.1f (plain arm %.1f, monitored arm %.1f)'
          % (mr0, mr1, out['depth_ratio'], out['depth_ratio_plain'],
             out['depth_ratio_monitored']))
    print('    and that difference, unlike the location, is resolved by six '
          'runs against six: exact permutation p = %.4f, exact rank-sum '
          'p = %.4f' % (de['p_perm'], de['p_ranksum']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
