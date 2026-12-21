#!/usr/bin/env python3
"""What a single new run of this loop should be expected to report.

Section 3.4 counts how many of the 42 per-run trend intervals exclude zero and
how many of the 18 (run, horizon) families admit a significant rise, which says
what *these* runs would have claimed.  A reader who is about to review somebody
else's single-run claim, or to run one loop themselves, needs the forward form
of the same statement: the interval in which the trend of one further run of
this design should fall.

That object is the prediction interval of a random-effects meta-analysis, not
its confidence interval.  The confidence interval covers the mean trend and
narrows as runs are added; the prediction interval covers the next run and
cannot narrow below the between-run spread tau plus the sampling error of one
run.  The script computes both from the same per-run statistics the pooled
estimates use, on the Fisher scale, with the t quantile on k - 2 degrees of
freedom, and transforms back.

Three derived quantities are reported with it.  The share of the prediction
interval that lies above zero is the probability that a single honest run of
this loop reports a trend in the improving direction.  The width ratio of the
prediction to the confidence interval says how much of the uncertainty a reader
of one run faces is irreducible by pooling.  And the smallest number of runs at
which the mean trend would be resolved to a given width is reported next to the
number of runs at which a single run's trend would be -- which is never, and
that is the point of the table.

Reads data/trend_ci.dat (shipped with the article) and the report of s6 and
s22.  Writes analysis/results/s41_run_prediction.json and data/runpi.dat.

Used in Sections 4.2 and 12 of the article; Sections S3, S4 and S15.1 of the
supplement.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib_stats as L

Z = 1.959963985
BW = 1.06                 # Bonett-Wright variance constant for Fisher-z of rho
METRICS = ['best', 'yield', 'dupl']
HORIZONS = [('25', 25), ('50', 50)]
# two-sided t quantiles at 0.05 for the small k this design gives
TQ = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
      8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 16: 2.120, 20: 2.086,
      30: 2.042, 40: 2.021}


def tq(df):
    if df in TQ:
        return TQ[df]
    ks = sorted(TQ)
    if df < ks[0]:
        return TQ[ks[0]]
    if df > ks[-1]:
        return Z
    lo = max(k for k in ks if k <= df)
    hi = min(k for k in ks if k >= df)
    if lo == hi:
        return TQ[lo]
    w = (df - lo) / (hi - lo)
    return TQ[lo] * (1 - w) + TQ[hi] * w


def z_of(r):
    r = max(-0.999999, min(0.999999, r))
    return 0.5 * math.log((1 + r) / (1 - r))


def r_of(z):
    return math.tanh(z)


def dl(zs, v):
    """DerSimonian-Laird on the Fisher scale with a common within-run variance."""
    k = len(zs)
    w = [1.0 / v] * k
    mu_f = sum(zs) / k
    Q = sum((z - mu_f) ** 2 / v for z in zs)
    C = sum(w) - sum(x * x for x in w) / sum(w)
    t2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    w2 = [1.0 / (v + t2) for _ in zs]
    mu = sum(a * z for a, z in zip(w2, zs)) / sum(w2)
    se = math.sqrt(1.0 / sum(w2))
    i2 = max(0.0, (Q - (k - 1)) / Q) * 100.0 if Q > 0 else 0.0
    return dict(mu=mu, se=se, tau2=t2, tau=math.sqrt(t2), Q=Q, I2=i2, k=k)


# trend_ci.dat carries the per-run rho rounded to three decimals, which moves a
# pooled estimate in its fourth decimal.  s6 runs first and its report carries
# the same statistics at full precision, so the pooled estimate stated here and
# the one Section 6.3 states are the same number rather than two roundings of
# two slightly different ones.  The .dat file remains the fallback.
S6_KEY = {'best': 'best', 'yield': 'yield', 'dupl': 'duplicates'}


def _rhos_from_s6(results):
    p6 = os.path.join(results, 's6_trend_meta.json')
    if not os.path.exists(p6):
        return None
    with open(p6) as fh:
        r6 = json.load(fh)
    out = {}
    for hlabel, _ in HORIZONS:
        for m in METRICS:
            key = '%s_%s' % (hlabel, S6_KEY[m])
            if key in r6 and r6[key].get('rhos'):
                out[(hlabel, m)] = list(r6[key]['rhos'])
    return out or None


def run(results, data):
    with open(os.path.join(data, 'trend_ci.dat')) as fh:
        hdr = fh.readline().split()
        rows = [ln.split() for ln in fh if ln.strip()]
    col = {h: i for i, h in enumerate(hdr)}
    exact = _rhos_from_s6(results)

    out = dict(bonett_wright=BW, rows=[])
    for hlabel, n in HORIZONS:
        v = BW / (n - 3.0)
        for m in METRICS:
            sel = [r for r in rows if r[col['metric']] == m and r[col['horizon']] == hlabel]
            if len(sel) < 3:
                continue
            rh = [float(r[col['rho']]) for r in sel]
            if exact and (hlabel, m) in exact and len(exact[(hlabel, m)]) == len(rh):
                rh = exact[(hlabel, m)]
            f = dl([z_of(x) for x in rh], v)
            k = f['k']
            t = tq(max(1, k - 2))
            half_pi = t * math.sqrt(f['tau2'] + f['se'] ** 2 + v)
            ci = (r_of(f['mu'] - Z * f['se']), r_of(f['mu'] + Z * f['se']))
            pi = (r_of(f['mu'] - half_pi), r_of(f['mu'] + half_pi))
            # P(a single new run's rho > 0), normal on the Fisher scale
            sd1 = math.sqrt(f['tau2'] + v)
            p_pos = 1.0 - L.norm_cdf((0.0 - f['mu']) / sd1) if sd1 > 0 else \
                (1.0 if f['mu'] > 0 else 0.0)
            out['rows'].append(dict(
                horizon=int(hlabel), metric=m, k=k, cycles=n,
                pooled=r_of(f['mu']), ci_lo=ci[0], ci_hi=ci[1],
                pi_lo=pi[0], pi_hi=pi[1], pi_width=pi[1] - pi[0],
                ci_width=ci[1] - ci[0], width_ratio=(pi[1] - pi[0]) / (ci[1] - ci[0]),
                tau=f['tau'], I2=f['I2'], sd_one_run=sd1,
                p_single_run_positive=p_pos,
                observed_min=min(rh), observed_max=max(rh),
                n_outside_pi=sum(1 for x in rh if x < pi[0] or x > pi[1])))

    R = {(r['horizon'], r['metric']): r for r in out['rows']}
    out['headline'] = dict(
        best25_pooled=R[(25, 'best')]['pooled'],
        best25_ci=[R[(25, 'best')]['ci_lo'], R[(25, 'best')]['ci_hi']],
        best25_pi=[R[(25, 'best')]['pi_lo'], R[(25, 'best')]['pi_hi']],
        best25_pi_width=R[(25, 'best')]['pi_width'],
        best25_p_positive=R[(25, 'best')]['p_single_run_positive'],
        best25_width_ratio=R[(25, 'best')]['width_ratio'],
        yield25_pi=[R[(25, 'yield')]['pi_lo'], R[(25, 'yield')]['pi_hi']],
        yield25_pi_width=R[(25, 'yield')]['pi_width'],
        yield25_p_positive=R[(25, 'yield')]['p_single_run_positive'],
        widest_metric=max(out['rows'], key=lambda r: r['pi_width'])['metric'],
        widest_pi_width=max(r['pi_width'] for r in out['rows']),
        all_pi_include_zero=all(r['pi_lo'] < 0 < r['pi_hi'] for r in out['rows']),
        n_rows=len(out['rows']))

    # how the two intervals behave as runs are added, for the best-accuracy metric
    base = R[(25, 'best')]
    out['scaling'] = []
    for kk in [1, 3, 6, 12, 24, 48, 96]:
        se = math.sqrt((base['tau'] ** 2 + BW / 22.0) / kk)
        t = tq(max(1, kk - 2))
        ci_w = r_of(z_of(base['pooled']) + Z * se) - r_of(z_of(base['pooled']) - Z * se)
        pi_half = t * math.sqrt(base['tau'] ** 2 + se ** 2 + BW / 22.0)
        pi_w = r_of(z_of(base['pooled']) + pi_half) - r_of(z_of(base['pooled']) - pi_half)
        out['scaling'].append(dict(runs=kk, ci_width=ci_w, pi_width=pi_w))
    out['scaling_floor'] = out['scaling'][-1]['pi_width']

    s22 = json.load(open(os.path.join(results, 's22_single_run_risk.json')))
    out['cross_check'] = dict(
        intervals_excluding_zero=s22.get('significant'),
        cells=s22.get('cells'),
        families_with_a_rise=s22.get('families_with_any_significant_positive'),
        share_single_runs=s22.get('family_rate_positive'))

    with open(os.path.join(results, 's41_run_prediction.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'runpi.dat'), 'w') as fh:
        fh.write('horizon metric k pooled ci_lo ci_hi pi_lo pi_hi tau p_pos\n')
        for r in out['rows']:
            fh.write('%d %s %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n' % (
                r['horizon'], r['metric'], r['k'], r['pooled'], r['ci_lo'], r['ci_hi'],
                r['pi_lo'], r['pi_hi'], r['tau'], r['p_single_run_positive']))

    print('s41 what one further run of this design should be expected to report')
    print('  the confidence interval covers the mean trend; the prediction interval covers '
          'the next run and cannot narrow below tau')
    print('  %-10s %-6s %2s  %-8s %-18s %-18s %-6s %-6s' % (
        'metric', 'cycles', 'k', 'pooled', '95% CI', '95% PI', 'PI/CI', 'P(>0)'))
    for r in out['rows']:
        print('  %-10s %-6d %2d  %+.4f   %+.3f to %+.3f   %+.3f to %+.3f   %4.1fx  %.2f' % (
            r['metric'], r['cycles'], r['k'], r['pooled'], r['ci_lo'], r['ci_hi'],
            r['pi_lo'], r['pi_hi'], r['width_ratio'], r['p_single_run_positive']))
    h = out['headline']
    print('  every one of the %d prediction intervals contains zero: %s'
          % (h['n_rows'], h['all_pi_include_zero']))
    print('  best accuracy over 25 cycles: the mean trend is %+.3f (%+.3f to %+.3f) but one '
          'further run falls in %+.3f to %+.3f, a span of %.2f, and reports a trend in the '
          'improving direction with probability %.2f'
          % (h['best25_pooled'], h['best25_ci'][0], h['best25_ci'][1], h['best25_pi'][0],
             h['best25_pi'][1], h['best25_pi_width'], h['best25_p_positive']))
    print('  the widest is the %s metric at %.2f of rank correlation'
          % (h['widest_metric'], h['widest_pi_width']))
    print('  as runs are added the two intervals part:')
    for s in out['scaling']:
        print('    %3d runs: CI width %.3f, PI width %.3f' % (s['runs'], s['ci_width'],
                                                              s['pi_width']))
    print('  the prediction interval does not fall below %.2f however many runs are pooled, '
          'because one run is one run' % out['scaling_floor'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
