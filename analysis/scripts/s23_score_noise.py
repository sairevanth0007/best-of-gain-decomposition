#!/usr/bin/env python3
"""Where the resolution of the one-epoch score comes from.

Section 7.1 measures the resolution of the selection score the expensive way:
19 models trained in full give 169 ordered pairs, and the agreement of full
training with the one-epoch ordering rises with the score gap.  That table is
the useful output, but it needed 19 full trainings, which is exactly what a
practitioner does not have.  This script shows that the same table is
predicted by a quantity the loop already holds for free.

The 2,418 valid generated candidates and the 3,630 corpus models carry a
parameter count and a one-epoch accuracy.  Among them, 575 (generated) and
2,205 (corpus) distinct parameter counts repeat, so the spread of the score
within a parameter count is measurable without any full training.  Taking the
parameter count as a grouping factor, a one-way random-effects decomposition
gives sigma_within (the spread the count does not explain) and sigma_between,
and the intraclass correlation is the share of the variance of the score the
count accounts for -- a stronger statement than the monotone rho of
Section 7.2, and one that can be read inside a single size band, which is where
the loop actually selects.

The prediction: if two candidates are ordered by a score that carries an
independent error of sigma_within, the probability that full training agrees
with an observed gap d is Phi(d / (sigma_within * sqrt(2))).  There is no
fitted parameter: sigma_within comes from the candidate pool and d from the
pooled models.  The script compares that curve with the measured agreement of
each band of Table 15 and reports how many of the bands it falls inside.

Reads only data/params_onepoch.dat and data/scoreres.dat (shipped with the
article).  Writes analysis/results/s23_score_noise.json and data/noisepred.dat.

Used in Section 7.1 (sec:proxypooled), Section 7.2 (sec:sizescore),
Fig. fig_noisepred and Appendix D (tab:power).
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf

BANDS = [(4.5, 5.0), (5.0, 5.5), (5.5, 6.0), (6.0, 6.5), (6.5, 7.0), (7.0, 7.5)]


def _groups(pool):
    g = {}
    for p, a in pool:
        g.setdefault(p, []).append(a)
    return g


def _oneway(pool):
    """One-way random-effects variance components of the score by parameter count."""
    g = _groups(pool)
    N = len(pool)
    k = len(g)
    if k < 2 or N <= k:
        return None
    gm = sum(a for _, a in pool) / N
    ssb = sum(len(v) * (sum(v) / len(v) - gm) ** 2 for v in g.values())
    ssw = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) for v in g.values())
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - sum(len(v) ** 2 for v in g.values()) / N) / (k - 1)
    va = (msb - msw) / n0
    icc = va / (va + msw) if va + msw > 0 else float('nan')
    tot = sum((a - gm) ** 2 for _, a in pool) / (N - 1)
    reps = {p: v for p, v in g.items() if len(v) > 1}
    gaps = [abs(v[i] - v[j]) for v in reps.values()
            for i in range(len(v)) for j in range(i + 1, len(v))]
    gaps.sort()
    return dict(n=N, groups=k, groups_repeated=len(reps),
                rows_in_repeated=sum(len(v) for v in reps.values()),
                n0=n0, sigma_within=math.sqrt(msw),
                sigma_between=math.sqrt(max(va, 0.0)), icc=icc,
                sigma_total=math.sqrt(tot), pairs=len(gaps),
                median_gap=gaps[len(gaps) // 2] if gaps else float('nan'),
                share_gap_below_001=sum(1 for x in gaps if x < 0.01) / len(gaps) if gaps else float('nan'))


def run(results, data):
    gen, cor = [], []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        fh.readline()
        for ln in fh:
            s, p, a = ln.split()
            (gen if s == 'generated' else cor).append((int(p), float(a)))

    comp = dict(generated=_oneway(gen), corpus=_oneway(cor))
    bands = {}
    for lo, hi in BANDS:
        sub = [(p, a) for p, a in gen if lo <= math.log10(p) < hi]
        c = _oneway(sub)
        if c:
            bands['%.1f-%.1f' % (lo, hi)] = c

    sw = comp['generated']['sigma_within']
    sd = sw * math.sqrt(2)

    obs = []
    with open(os.path.join(data, 'scoreres.dat')) as fh:
        hdr = fh.readline().split()
        for ln in fh:
            f = ln.split()
            obs.append({h: float(x) for h, x in zip(hdr, f)})

    # the range over which the pipeline selects bounds the open top band
    selected_range = max(b['hi'] for b in obs if b['hi'] < 1.0)
    top = max(o['hi'] for o in obs)
    proxy_range = 0.0606
    pred_bands = []
    inside = 0
    for b in obs:
        lo = b['lo']
        hi = b['hi'] if b['hi'] < 1.0 else proxy_range
        m = 200
        pred = sum(norm_cdf((lo + (hi - lo) * (i + 0.5) / m) / sd) for i in range(m)) / m
        ok = b['lo_ci'] <= pred <= b['hi_ci']
        inside += ok
        pred_bands.append(dict(lo=b['lo'], hi=b['hi'], n=int(b['n']),
                               observed=b['rate'], obs_lo=b['lo_ci'], obs_hi=b['hi_ci'],
                               predicted=pred, inside=bool(ok)))

    # pooled above and below the 0.01 tie threshold
    def pooled(sel):
        n = sum(int(b['n']) for b in obs if sel(b))
        k = sum(int(round(b['agree'])) for b in obs if sel(b))
        return k, n, k / n
    k_lo, n_lo, r_lo = pooled(lambda b: b['hi'] <= 0.01)
    k_hi, n_hi, r_hi = pooled(lambda b: b['lo'] >= 0.03)
    m = 200
    pr_lo = sum(norm_cdf((0.0 + 0.01 * (i + 0.5) / m) / sd) for i in range(m)) / m
    pr_hi = sum(norm_cdf((0.03 + (proxy_range - 0.03) * (i + 0.5) / m) / sd) for i in range(m)) / m

    # the gap the model says is needed for a given agreement
    need = {}
    for target in (0.60, 0.70, 0.80, 0.90, 0.95):
        z = 0.0
        lo_z, hi_z = 0.0, 10.0
        for _ in range(200):
            z = (lo_z + hi_z) / 2
            if norm_cdf(z) < target:
                lo_z = z
            else:
                hi_z = z
        need['%.2f' % target] = z * sd

    mae = sum(abs(p['observed'] - p['predicted']) for p in pred_bands) / len(pred_bands)
    out = dict(components=comp, bands=bands, sigma_within=sw, sd_of_difference=sd,
               proxy_range=proxy_range, bands_predicted=pred_bands,
               bands_inside_interval=inside, bands_total=len(pred_bands),
               mean_absolute_error=mae,
               pooled_below_001=dict(agree=k_lo, n=n_lo, observed=r_lo, predicted=pr_lo),
               pooled_at_least_003=dict(agree=k_hi, n=n_hi, observed=r_hi, predicted=pr_hi),
               gap_needed_for=need, selected_range_top_edge=selected_range, top_edge=top)

    with open(os.path.join(results, 's23_score_noise.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'noisepred.dat'), 'w') as fh:
        fh.write('lo hi n observed obs_lo obs_hi predicted\n')
        for p in pred_bands:
            fh.write('%.3f %.3f %d %.5f %.5f %.5f %.5f\n' % (
                p['lo'], p['hi'], p['n'], p['observed'], p['obs_lo'], p['obs_hi'],
                p['predicted']))

    print('s23 the resolution of the score from its own replicate spread')
    for name, c in comp.items():
        print('  %-10s n=%d, %d distinct counts (%d repeat, %d rows): sigma_within %.4f, '
              'sigma_between %.4f, ICC %.3f, total SD %.4f'
              % (name, c['n'], c['groups'], c['groups_repeated'], c['rows_in_repeated'],
                 c['sigma_within'], c['sigma_between'], c['icc'], c['sigma_total']))
        print('             median gap between two candidates of the same size %.4f; '
              '%.1f%% of such pairs are within 0.01'
              % (c['median_gap'], 100 * c['share_gap_below_001']))
    print('  inside single half-decades of the generated pool:')
    for k, c in bands.items():
        print('    10^%s  n=%4d  sigma_within %.4f  ICC %.3f' % (k, c['n'], c['sigma_within'], c['icc']))
    print('  prediction agreement = Phi(d / (%.4f * sqrt(2))), no fitted parameter:' % sw)
    for p in pred_bands:
        print('    gap %.3f-%.3f (n=%3d): observed %.3f [%.3f, %.3f]  predicted %.3f  %s'
              % (p['lo'], p['hi'], p['n'], p['observed'], p['obs_lo'], p['obs_hi'],
                 p['predicted'], 'inside' if p['inside'] else 'OUTSIDE'))
    print('  %d of %d bands inside the measured interval, mean absolute error %.3f'
          % (inside, len(pred_bands), mae))
    print('  pooled below 0.01: observed %.3f, predicted %.3f; at least 0.03: '
          'observed %.3f, predicted %.3f' % (r_lo, pr_lo, r_hi, pr_hi))
    for t, g in need.items():
        print('    a gap of %.4f is needed for agreement %s' % (g, t))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
