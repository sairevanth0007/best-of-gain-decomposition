#!/usr/bin/env python3
"""A third reading of the selection score's error scale, from orderings alone.

Section~\\ref{sec:errbudget} reports two estimates of the scale of the
one-epoch score's error.  One is fitted to the 169 ordered pairs of fully
trained models from the sizes of their disagreements, $\\sigma_e = 0.0400$, and
costs 19 full trainings.  The other reads the spread of the score within a
repeat key over 2,418 candidates that were never trained in full,
$\\sigma_w = 0.0490$, and costs nothing.  The ledger's largest row rests on that
scale, and Section~\\ref{sec:threats} records that the two routes differ by a
factor of 1.22 and that $\\sigma_w$ is an upper bound rather than an estimate,
because a repeat key holds genuinely different architectures.

This script adds a third route that shares no fitted quantity with either.  It
uses only the direction of each disagreement and never its size: if the score is
merit plus an error of scale $s$, the chance that a pair of candidates separated
by a score gap $d$ is ordered the same way by full training is
$\\Phi(d/s)$, so the whole set of (gap, agreed or not) pairs identifies $s$ by
maximum likelihood with no use of how large the accuracy differences are.  The
estimate is reported with a profile-likelihood interval and with the design
effect of the pairs stated, since 19 models supply 171 pairs and each model
appears in 18 of them.

Two things are then read off the fitted curve.  The first is the triangulation:
three routes from disjoint information --- the sizes of disagreements, the spread
within a repeat key, and the directions of disagreements --- are put side by
side, and the factor spanning them is the honest width of the quantity the
ledger's largest row is quoted on.  The second is a number other work can use
without this pipeline: the score gap at which a one-epoch proxy orders two
architectures correctly 75, 90 and 95 per cent of the time.  That is the
resolution of such a proxy expressed in the unit a practitioner selects in, and
it is what Section~\\ref{sec:proxypooled} reports as a binned agreement rate.

Reads data/proxy_pooled.dat (shipped with the article) and, where they are
present, the reports of s23 and s30.  Writes
analysis/results/s67_ordering_noise.json and data/ordnoise.dat.  Standard
library only.

Used in Sections 4.2 and 8 of the article; Sections S3 and S14 of the
supplement; Figure S28.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf, norm_ppf, wilson             # noqa: E402

GRID_LO, GRID_HI, GRID_N = 0.002, 0.60, 3000
TARGETS = [0.75, 0.90, 0.95]
CHI2_1_95 = 3.841458820694124            # so the profile cut is at 1.92


def read_models(data):
    rows = []
    with open(os.path.join(data, 'proxy_pooled.dat')) as fh:
        head = fh.readline().split()
        i_m, i_p, i_f = head.index('model'), head.index('proxy'), head.index('full')
        i_b = head.index('batch') if 'batch' in head else None
        for line in fh:
            f = line.split()
            if len(f) <= max(i_m, i_p, i_f):
                continue
            rows.append(dict(model=f[i_m], proxy=float(f[i_p]), full=float(f[i_f]),
                             batch=f[i_b] if i_b is not None else ''))
    return rows


def pairs_of(rows):
    """(|score gap|, agreed) for every ordered pair both measurements separate."""
    out, ties_proxy, ties_full = [], 0, 0
    n = len(rows)
    for i in range(n):
        for j in range(i + 1, n):
            dp = rows[i]['proxy'] - rows[j]['proxy']
            df = rows[i]['full'] - rows[j]['full']
            if dp == 0:
                ties_proxy += 1
                continue
            if df == 0:
                ties_full += 1
                continue
            out.append((abs(dp), 1 if (dp > 0) == (df > 0) else 0))
    return out, ties_proxy, ties_full


def nll(s, pr):
    if s <= 0:
        return float('inf')
    tot = 0.0
    for d, a in pr:
        q = norm_cdf(d / s)
        q = min(max(q, 1e-12), 1 - 1e-12)
        tot -= math.log(q) if a else math.log(1 - q)
    return tot


def fit(pr):
    grid = [GRID_LO + (GRID_HI - GRID_LO) * i / (GRID_N - 1) for i in range(GRID_N)]
    vals = [nll(s, pr) for s in grid]
    k = min(range(len(grid)), key=lambda i: vals[i])
    return grid, vals, grid[k], vals[k]


def profile_ci(grid, vals, l0, deflate=1.0):
    # a design effect of d means the pair set carries 1/d of the information its
    # count suggests, so the log-likelihood difference is scaled by 1/d and the
    # cut widens by d
    cut = l0 + 0.5 * CHI2_1_95 * deflate
    ok = [s for s, v in zip(grid, vals) if v <= cut]
    if not ok:
        return float('nan'), float('nan'), False
    return min(ok), max(ok), bool(max(ok) < GRID_HI - 1e-9)


def run(results='analysis/results', data='data'):
    rows = read_models(data)
    pr, ties_p, ties_f = pairs_of(rows)
    n_models = len(rows)
    agree = sum(a for _, a in pr) / len(pr)
    a_lo, a_hi = wilson(sum(a for _, a in pr), len(pr))

    grid, vals, s_hat, l0 = fit(pr)
    # each model sits in n-1 pairs, so a pair is worth 2/(n-1) of an independent
    # observation: the design effect of the pair set is (n-1)/2
    deff = (n_models - 1) / 2.0
    ci_lo, ci_hi, bounded = profile_ci(grid, vals, l0)
    cl_lo, cl_hi, cl_bounded = profile_ci(grid, vals, l0, deflate=deff)

    # leave-one-model-out, the honest sensitivity at this sample size
    loo = []
    for m in range(n_models):
        sub = rows[:m] + rows[m + 1:]
        p2, _, _ = pairs_of(sub)
        g2, v2, s2, _ = fit(p2)
        loo.append(dict(left_out=rows[m]['model'], s=s2))
    loo_vals = sorted(r['s'] for r in loo)

    thresholds = {str(t): norm_ppf(t) * s_hat for t in TARGETS}
    thresholds_lo = {str(t): norm_ppf(t) * ci_lo for t in TARGETS}
    thresholds_hi = {str(t): norm_ppf(t) * ci_hi for t in TARGETS}

    # the binned agreement the article reports, against this curve
    bins = [(0.00, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.05), (0.05, 1.00)]
    binned = []
    for lo, hi in bins:
        sel = [(d, a) for d, a in pr if lo <= d < hi]
        if not sel:
            continue
        k = sum(a for _, a in sel)
        w_lo, w_hi = wilson(k, len(sel))
        mid = sum(d for d, _ in sel) / len(sel)
        binned.append(dict(lo=lo, hi=hi, n=len(sel), agreed=k, rate=k / len(sel),
                           rate_lo=w_lo, rate_hi=w_hi,
                           predicted=norm_cdf(mid / s_hat), mean_gap=mid))

    others = {}
    for tag, path, keys in (('s30', 's30_proxy_error_budget.json', None),
                            ('s23', 's23_score_noise.json', None)):
        p = os.path.join(results, path)
        if os.path.exists(p):
            with open(p) as fh:
                others[tag] = json.load(fh)
    sigma_e = sigma_w = float('nan')
    if 's30' in others:
        for k in ('sigma_e', 'sigma_pairs', 'noise_scale'):
            v = others['s30'].get(k)
            if isinstance(v, (int, float)):
                sigma_e = v
                break
        if sigma_e != sigma_e:
            for blk in others['s30'].values():
                if isinstance(blk, dict) and 'sigma_e' in blk:
                    sigma_e = blk['sigma_e']
                    break
    if 's23' in others:
        for k in ('sigma_w', 'sigma_within', 'resolution'):
            v = others['s23'].get(k)
            if isinstance(v, (int, float)):
                sigma_w = v
                break
        if sigma_w != sigma_w:
            for blk in others['s23'].values():
                if isinstance(blk, dict) and 'sigma_w' in blk:
                    sigma_w = blk['sigma_w']
                    break
    routes = [('pair_magnitudes_s30', sigma_e), ('within_repeat_key_s23', sigma_w),
              ('pair_orderings_s67', s_hat)]
    good = [v for _, v in routes if v == v and v > 0]
    span = max(good) / min(good) if len(good) > 1 else float('nan')

    out = dict(
        n_models=n_models, n_pairs=len(pr), ties_proxy=ties_p, ties_full=ties_f,
        agreement=dict(rate=agree, lo=a_lo, hi=a_hi),
        fit=dict(s=s_hat, nll=l0, ci_lo=ci_lo, ci_hi=ci_hi, bounded_above=bounded,
                 design_effect=deff, cluster_ci_lo=cl_lo, cluster_ci_hi=cl_hi,
                 cluster_bounded_above=cl_bounded,
                 grid=[GRID_LO, GRID_HI, GRID_N]),
        leave_one_model_out=dict(rows=loo, lo=loo_vals[0], hi=loo_vals[-1],
                                 median=loo_vals[len(loo_vals) // 2]),
        resolution=dict(targets=TARGETS, gap=thresholds,
                        gap_at_ci_lo=thresholds_lo, gap_at_ci_hi=thresholds_hi),
        binned_against_curve=binned,
        triangulation=dict(routes={k: v for k, v in routes}, span_factor=span),
        headline=dict(s=s_hat, ci_lo=ci_lo, ci_hi=ci_hi,
                      gap_75=thresholds['0.75'], gap_90=thresholds['0.9'],
                      span_factor=span,
                      contains_sigma_e=bool(sigma_e == sigma_e and ci_lo <= sigma_e <= ci_hi),
                      contains_sigma_w=bool(sigma_w == sigma_w and ci_lo <= sigma_w <= ci_hi)),
    )

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's67_ordering_noise.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'ordnoise.dat'), 'w') as fh:
        fh.write('lo hi n rate rate_lo rate_hi predicted mean_gap\n')
        for b in binned:
            fh.write('%.3f %.3f %d %.5f %.5f %.5f %.5f %.5f\n'
                     % (b['lo'], b['hi'], b['n'], b['rate'], b['rate_lo'], b['rate_hi'],
                        b['predicted'], b['mean_gap']))

    print('s67 the score\'s error scale from the directions of disagreements alone')
    print('  %d models, %d usable ordered pairs (%d tied on the score, %d on full '
          'training); overall agreement %.4f (%.4f to %.4f)'
          % (n_models, len(pr), ties_p, ties_f, agree, a_lo, a_hi))
    print('  fitted scale s = %.4f, profile 95%% [%.4f, %.4f]%s'
          % (s_hat, ci_lo, ci_hi, '' if bounded else ' (upper limit at the grid edge)'))
    print('    deflating the likelihood by the pairs\' design effect of %.1f gives '
          '[%.4f, %.4f]%s' % (deff, cl_lo, cl_hi,
                              '' if cl_bounded else ' (unbounded above)'))
    print('    leave-one-model-out: %.4f to %.4f (median %.4f)'
          % (out['leave_one_model_out']['lo'], out['leave_one_model_out']['hi'],
             out['leave_one_model_out']['median']))
    print('  three routes to the same scale, sharing no fitted quantity:')
    for k, v in routes:
        print('    %-24s %s' % (k, ('%.4f' % v) if v == v else 'not available'))
    print('    spanned by a factor of %.2f; the ordering route\'s interval %s '
          'sigma_e and %s sigma_w'
          % (span,
             'contains' if out['headline']['contains_sigma_e'] else 'does not contain',
             'contains' if out['headline']['contains_sigma_w'] else 'does not contain'))
    print('  the resolution of a one-epoch score, in the unit a loop selects in:')
    for t in TARGETS:
        print('    %.0f%% ordering agreement needs a gap of %.4f (%.4f to %.4f)'
              % (100 * t, thresholds[str(t)], thresholds_lo[str(t)], thresholds_hi[str(t)]))
    print('  the binned rates the article reports, against this curve:')
    for b in binned:
        print('    gap %.2f-%.2f: measured %.3f (%.3f to %.3f) against predicted %.3f, '
              'n = %d' % (b['lo'], b['hi'], b['rate'], b['rate_lo'], b['rate_hi'],
                          b['predicted'], b['n']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
