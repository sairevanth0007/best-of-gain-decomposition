#!/usr/bin/env python3
"""What one run, reporting the metric of its choice, is able to claim.

The pooled result of Section 6 is that no trend survives.  A reviewer's
natural objection is that the published loops in this literature report one
run, so the question is not what the pool says but what a single run from this
pool would have said.  The per-run trend statistics of Table 25 answer it
directly: each of the 42 (run, horizon, metric) cells carries a Spearman rho
with a 95% interval, and whether that interval excludes zero is exactly the
claim a single-run paper would be entitled to make.

The script counts
  (a) how many of the 42 per-run intervals exclude zero, against the 5% a
      calibrated test would give,
  (b) how many of the 18 (run, horizon) families contain at least one such
      interval, and at least one in the positive direction, which is the rate
      at which a single run allows an improvement to be reported when the
      metric is chosen after seeing the data,
  (c) the same rates per metric, so that the primary metric (best accuracy per
      cycle) can be separated from the yield, and
  (d) the between-run heterogeneity tau of the per-run rho implied by the
      random-effects pooling, which is the reason for (a): the per-run trend
      is mostly a property of the run.

Reads only data/trend_ci.dat and data/trend_meta.dat (shipped with the
article).  Writes analysis/results/s22_single_run_risk.json and
data/singlerun.dat.

Used in Section 6.2 (sec:singlerun), its table and figure, in the reporting
checklist and in Appendix D (tab:trendci, tab:power).
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson, sign_test

NOMINAL = 0.05


def _f(x):
    return float(x.replace('+', ''))


def _read(path):
    with open(path) as fh:
        hdr = fh.readline().split()
        return [dict(zip(hdr, ln.split())) for ln in fh if ln.strip()]


def run(results, data):
    ci = _read(os.path.join(data, 'trend_ci.dat'))
    meta = _read(os.path.join(data, 'trend_meta.dat'))

    for r in ci:
        r['rho_f'] = _f(r['rho'])
        r['lo_f'] = _f(r['lo'])
        r['hi_f'] = _f(r['hi'])
        r['sig'] = (r['lo_f'] > 0 and r['hi_f'] > 0) or (r['lo_f'] < 0 and r['hi_f'] < 0)
        r['sig_pos'] = r['sig'] and r['rho_f'] > 0

    n_cells = len(ci)
    n_sig = sum(1 for r in ci if r['sig'])
    n_sig_pos = sum(1 for r in ci if r['sig_pos'])
    rate = n_sig / n_cells
    rate_ci = wilson(n_sig, n_cells)
    # exact binomial tail against the nominal level of the interval
    tail = sum(math.comb(n_cells, i) * NOMINAL ** i * (1 - NOMINAL) ** (n_cells - i)
               for i in range(n_sig, n_cells + 1))

    fam = {}
    for r in ci:
        fam.setdefault((r['gen'], r['run'], r['horizon']), []).append(r)
    n_fam = len(fam)
    fam_sig = sum(1 for v in fam.values() if any(x['sig'] for x in v))
    fam_pos = sum(1 for v in fam.values() if any(x['sig_pos'] for x in v))

    per_metric = {}
    for m in sorted({r['metric'] for r in ci}):
        sub = [r for r in ci if r['metric'] == m]
        k = sum(1 for r in sub if r['sig'])
        kp = sum(1 for r in sub if r['sig_pos'])
        per_metric[m] = dict(n=len(sub), sig=k, sig_pos=kp,
                             rate=k / len(sub), rate_pos=kp / len(sub),
                             ci_pos=wilson(kp, len(sub)))

    spread = {}
    for h in ('25', '50'):
        for m in sorted({r['metric'] for r in ci}):
            v = [r['rho_f'] for r in ci if r['horizon'] == h and r['metric'] == m]
            if len(v) > 2:
                mu = sum(v) / len(v)
                sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
                spread[f'{h}_{m}'] = dict(n=len(v), mean=mu, sd=sd,
                                          min=min(v), max=max(v))

    # heterogeneity: tau in Fisher z space from I2 and the within-run variance
    tau = {}
    for r in meta:
        n = int(r['horizon'])
        se2 = 1.06 / (n - 3)
        I2 = float(r['I2']) / 100.0
        t2 = I2 / (1 - I2) * se2 if I2 < 1 else float('nan')
        tau[f"{r['horizon']}_{r['metric']}"] = dict(
            I2=100 * I2, se_z=math.sqrt(se2), tau_z=math.sqrt(t2),
            rho_scale=math.tanh(math.sqrt(t2)), k=int(r['k']))

    out = dict(
        cells=n_cells, significant=n_sig, significant_positive=n_sig_pos,
        rate=rate, rate_ci=rate_ci, nominal=NOMINAL, binom_tail=tail,
        families=n_fam, families_with_any_significant=fam_sig,
        families_with_any_significant_positive=fam_pos,
        family_rate=fam_sig / n_fam, family_rate_positive=fam_pos / n_fam,
        family_rate_positive_ci=wilson(fam_pos, n_fam),
        per_metric=per_metric, per_run_spread=spread, heterogeneity=tau,
        significant_cells=[dict(gen=r['gen'], run=r['run'], horizon=r['horizon'],
                                metric=r['metric'], rho=r['rho_f'],
                                lo=r['lo_f'], hi=r['hi_f']) for r in ci if r['sig']],
        sign_test_direction=sign_test(n_sig_pos, n_sig),
    )

    with open(os.path.join(results, 's22_single_run_risk.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    # plot data: the caterpillar of all per-run intervals, ordered by rho
    order = sorted(ci, key=lambda r: r['rho_f'])
    with open(os.path.join(data, 'singlerun.dat'), 'w') as fh:
        fh.write('idx rho lo hi metric horizon sig label\n')
        for i, r in enumerate(order, 1):
            fh.write('%d %+.4f %+.4f %+.4f %s %s %d %s\n' % (
                i, r['rho_f'], r['lo_f'], r['hi_f'], r['metric'], r['horizon'],
                1 if r['sig'] else 0,
                (r['gen'] + '-' + r['run']).replace(' ', '')))

    print('s22 what one run can claim')
    print('  %d per-run intervals, %d exclude zero (%.1f%%, Wilson %.1f to %.1f%%), '
          'nominal %.0f%%; binomial tail p = %.3g'
          % (n_cells, n_sig, 100 * rate, 100 * rate_ci[0], 100 * rate_ci[1],
             100 * NOMINAL, tail))
    print('  of those %d, %d point upwards (sign test p = %.3f)'
          % (n_sig, n_sig_pos, out['sign_test_direction']))
    print('  of %d (run, horizon) families, %d have at least one significant cell '
          'and %d at least one significant positive cell (%.0f%%, Wilson %.0f to %.0f%%)'
          % (n_fam, fam_sig, fam_pos, 100 * fam_pos / n_fam,
             100 * out['family_rate_positive_ci'][0],
             100 * out['family_rate_positive_ci'][1]))
    for m, v in per_metric.items():
        print('    %-11s %2d cells, %d significant, %d significant positive (%.0f%%)'
              % (m, v['n'], v['sig'], v['sig_pos'], 100 * v['rate_pos']))
    for k, v in spread.items():
        print('    spread %-12s n=%d mean %+.3f sd %.3f range %+.3f to %+.3f'
              % (k, v['n'], v['mean'], v['sd'], v['min'], v['max']))
    for k, v in tau.items():
        print('    tau %-14s I2 %.1f%% within-run se(z) %.3f tau(z) %.3f -> rho scale %.3f'
              % (k, v['I2'], v['se_z'], v['tau_z'], v['rho_scale']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
