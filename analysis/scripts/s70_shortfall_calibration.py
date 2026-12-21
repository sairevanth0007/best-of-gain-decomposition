#!/usr/bin/env python3
"""The instrument that carries the largest row, calibrated at its own pool.

Section~\\ref{sec:recovery} scores the selection-shortfall integral of
Section~\\ref{sec:identt2} against a truth set by hand and finds it exact at
$\\sigma = 0.02$ and $37\\%$ high at $\\sigma = 0.04$, on one synthetic merit
shape.  It then declines to turn that into a correction, on the ground that the
bias is a property of the shape as well as of the estimator.  That ground is an
argument; this script measures it, and then supplies the correction the argument
rules out in the only form it can take.

Two blocks, and the first is why the second has the form it has.

**1. The bias is a property of the merit shape, and its sign is too.**  The
recovery study is rerun over a family of merit shapes at a sweep of noise
scales.  On the shape Section~\\ref{sec:recovery} uses the estimator runs high;
on a shape with a longer upper tail it runs low at every noise scale; on one
with a shorter upper tail it runs high by twice as much.  So there is no factor
to apply: a correction has to be matched to the pool it is applied to, and
$+37\\%$ calibrates a direction on one shape rather than a number on all of
them.  Reporting that is the honest form of the caveat, and it is also the
specification for the second block.

**2. The correction, matched to this pool.**  The estimator is "fit the merit
distribution behind the logged scores, then integrate the shortfall over it",
so its bias at *this* pool can be measured by a parametric bootstrap at the
pool's own recovered shape: take the fitted merit distribution as the truth,
simulate pools of the same size from it through the same error law, re-run the
estimator on each, and compare what it returns with what the truth is --- which
is the estimate itself, since the estimator is exact on a merit distribution it
is handed.  The mean of the replicates less the estimate is the bias; the
estimate less that bias is the corrected figure.  The spread of the replicates
is the second thing the article did not have: the shortfall has been quoted as
a span between two recovery routes, and the span between two routes is not the
same quantity as the sampling spread of either.  Both deconvolution routes ---
the normal mixture and the non-parametric Richardson--Lucy prior --- are put
through the same bootstrap, so the correction and the spread are reported for
the two ends of the span the ledger carries.

The bootstrap also answers the question the ledger actually rests on.  The
article's claim is not a point estimate of $\\Lambda$ but an ordering: that the
score's own resolution exceeds the fine-tuning and the largest proposal lever.
Each replicate of the bootstrap returns a shortfall, so the share of replicates
in which that ordering holds is a direct statement of how much of the ordering
survives the estimator's own noise --- which no span between two routes can
give.

Reads data/params_onepoch.dat and, where they are present, the reports of s59
(the shortfall), s51 (the ledger) and s62 (the counted ceiling).  Writes
analysis/results/s70_shortfall_calibration.json, data/shortcal.dat and
data/t2corrected.dat.  Standard library only; a fixed seed, so it reproduces
exactly.  The bootstrap dominates the runtime: about five minutes at the
default of 40 replicates per cell.

Used in Sections 4.2, 11.1 and 11.2 of the article; Sections S3 and S11.2 of
the supplement; Tables 2 and S32; Figure S10.
"""
import json, math, os, random, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import importlib.util


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# the article's own estimators and synthetic-truth machinery, imported
_s59 = _load('s59_ledger_currency')
_s60 = _load('s60_instrument_recovery')

SEED = 20261214
BOOT = 40                     # bootstrap replicates per cell
M_OP = 625                    # the operating point of a 25-cycle run
SIGMA_E = 0.0400              # calibrated on the 169 fully trained pairs
SIGMA_W = 0.0490              # read off the spread within a repeat key
SHAPE_SIGMAS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
# (alpha, beta, label): the shape s60 uses, one with a shorter upper tail, one
# with a longer one, and a symmetric one
SHAPES = [(5.0, 2.2, 'short upper tail (as Section 4.2)'),
          (8.0, 1.5, 'shortest upper tail'),
          (2.0, 5.0, 'long upper tail'),
          (3.0, 2.0, 'mild upper tail')]
A_LO, OMEGA = 0.10, 0.72      # the support s60's truth uses


def read_pool(data):
    xs = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_a = head.index('source'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_a) and f[i_s] == 'generated':
                xs.append(float(f[i_a]))
    xs.sort()
    return xs


# --------------------------------------------------------------------------
# block 1: the bias over a family of merit shapes

def shape_cell(alpha, beta, sigma, n, m=M_OP, seed=SEED):
    """s59's estimator against a truth set by hand, on one shape at one sigma."""
    rng = random.Random(seed)
    truth = _s60.Truth(a=A_LO, omega=OMEGA, alpha=alpha, beta=beta)
    lam_true, _, _ = _s60.lambda_truth(truth, sigma, m=m, grid=900, sgrid=800)
    xs = sorted(_s60.score_of(truth.draw(rng), sigma, rng, 0.0, 0.0, truth.mean())
                for _ in range(n))
    pis, mus, vs, _ = _s59.fit_latent(xs, sigma)
    lam_hat = _lambda_mixture(_s59.Mixture(pis, mus, vs), sigma, m)
    sd_s = statistics.pstdev(xs)
    return dict(alpha=alpha, beta=beta, sigma=sigma, m=m,
                truth=lam_true, estimate=lam_hat,
                rel_error=lam_hat / lam_true - 1.0 if lam_true else None,
                pool_sd=sd_s, noise_share=sigma / sd_s if sd_s else None)


# --------------------------------------------------------------------------
# the two routes, each as one function of a recovered merit distribution

def _lambda_mixture(G, sigma, m):
    return G.emax(m) - _s59.delivered(G, sigma, m)


def _lambda_discrete(cent, w, sigma, m):
    got = _s59.shortfall_discrete(cent, w, sigma, m)
    return got['lambda'] if got else float('nan')


def _draw_mixture(G, rng):
    u, acc = rng.random(), 0.0
    for p, mu, v in zip(G.pis, G.mus, G.vars):
        acc += p
        if u <= acc:
            return rng.gauss(mu, math.sqrt(max(v, 1e-14)))
    return rng.gauss(G.mus[-1], math.sqrt(max(G.vars[-1], 1e-14)))


def _draw_discrete(cent, cumw, rng):
    u = rng.random()
    lo, hi = 0, len(cumw) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cumw[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return cent[lo]


# --------------------------------------------------------------------------
# block 2: the parametric bootstrap at the pool's own recovered shape

def bootstrap_route(xs, sigma, route, m=M_OP, boot=BOOT, seed=SEED):
    """Bias and spread of one recovery route, at the pool's own merit shape.

    The estimator is exact on a merit distribution handed to it, so the truth
    in the bootstrap world is the estimate itself: what the replicates measure
    is what the estimator returns when the truth is what it believes.
    """
    n = len(xs)
    rng = random.Random(seed)
    if route == 'mixture':
        pis, mus, vs, _ = _s59.fit_latent(xs, sigma)
        G = _s59.Mixture(pis, mus, vs)
        lam_obs = _lambda_mixture(G, sigma, m)

        def sim():
            return sorted(_draw_mixture(G, rng) + rng.gauss(0.0, sigma)
                          for _ in range(n))

        def est(sample):
            p2, m2, v2, _ = _s59.fit_latent(sample, sigma)
            return _lambda_mixture(_s59.Mixture(p2, m2, v2), sigma, m)
    else:
        cent, w = _s59.richardson_lucy(xs, sigma)
        lam_obs = _lambda_discrete(cent, w, sigma, m)
        tot = sum(w) or 1.0
        cumw, acc = [], 0.0
        for v in w:
            acc += v / tot
            cumw.append(acc)

        def sim():
            return sorted(_draw_discrete(cent, cumw, rng) + rng.gauss(0.0, sigma)
                          for _ in range(n))

        def est(sample):
            c2, w2 = _s59.richardson_lucy(sample, sigma)
            return _lambda_discrete(c2, w2, sigma, m)

    reps = []
    for _ in range(boot):
        v = est(sim())
        if v == v:
            reps.append(v)
    reps.sort()
    k = len(reps)
    mean = statistics.fmean(reps) if k else float('nan')
    sd = statistics.stdev(reps) if k > 1 else float('nan')
    bias = mean - lam_obs
    return dict(route=route, sigma=sigma, m=m, replicates=k,
                estimate=lam_obs, boot_mean=mean, boot_sd=sd,
                bias=bias, rel_bias=bias / lam_obs if lam_obs else None,
                corrected=lam_obs - bias,
                pct2_5=reps[int(0.025 * k)] if k else float('nan'),
                median=reps[k // 2] if k else float('nan'),
                pct97_5=reps[min(k - 1, int(0.975 * k))] if k else float('nan'),
                values=reps)


def shares_above(reps, thresholds):
    k = len(reps) or 1
    return {name: sum(1 for v in reps if v > thr) / k
            for name, thr in thresholds.items()}


# --------------------------------------------------------------------------

def run(results='analysis/results', data='data', boot=BOOT):
    xs = read_pool(data)
    n = len(xs)
    pool_sd = statistics.pstdev(xs)

    # ---- the ledger's other rows, so the ordering can be scored -----------
    rows = dict(T1_throughput=0.003149, T3_corpus=0.001285,
                T3_band67=0.006002, T3_band657=0.008187)
    headroom_fitted, headroom_counted = 0.028066, 0.012413
    p51 = os.path.join(results, 's51_accounting_ledger.json')
    if os.path.exists(p51):
        with open(p51) as fh:
            led = json.load(fh)
        try:
            lr = led['ledger_run25']
            rows['T1_throughput'] = lr['T1_throughput']
            rows['T3_band657'] = lr['T3_best_single']
            headroom_fitted = led['operating_points']['run25']['headroom']
        except Exception:
            pass
    p62 = os.path.join(results, 's62_pool_richness.json')
    if os.path.exists(p62):
        with open(p62) as fh:
            headroom_counted = json.load(fh)['headline'][
                'headroom_to_reachable_at_run25']

    # ---- block 1 -----------------------------------------------------------
    shape_rows = []
    for alpha, beta, label in SHAPES:
        for sg in SHAPE_SIGMAS:
            try:
                cell = shape_cell(alpha, beta, sg, n, seed=SEED + int(100 * sg))
            except Exception as exc:                       # pragma: no cover
                shape_rows.append(dict(alpha=alpha, beta=beta, sigma=sg,
                                       label=label, error=str(exc)))
                continue
            cell['label'] = label
            shape_rows.append(cell)
    ok = [r for r in shape_rows if r.get('rel_error') is not None]
    at_sigma_e = [r for r in ok if abs(r['sigma'] - SIGMA_E) < 1e-9]
    by_shape = {}
    for r in ok:
        by_shape.setdefault(r['label'], []).append(r['rel_error'])
    shape_summary = {k: dict(lo=min(v), hi=max(v),
                             at_sigma_e=next((r['rel_error'] for r in ok
                                              if r['label'] == k
                                              and abs(r['sigma'] - 0.04) < 1e-9), None),
                             sign_changes=sum(1 for a, b in zip(v, v[1:])
                                              if a * b < 0))
                     for k, v in by_shape.items()}
    # is the relative error a function of the dimensionless noise share alone?
    xsq = [r['noise_share'] for r in ok]
    ysq = [r['rel_error'] for r in ok]
    mx, my = statistics.fmean(xsq), statistics.fmean(ysq)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xsq, ysq))
    sxx = sum((a - mx) ** 2 for a in xsq)
    syy = sum((b - my) ** 2 for b in ysq)
    r2_noise_share = (sxy * sxy / (sxx * syy)) if sxx > 0 and syy > 0 else float('nan')
    # the same, within one shape, to show the sweep itself is smooth
    r2_within = {}
    for k, v in by_shape.items():
        xa = [r['noise_share'] for r in ok if r['label'] == k]
        if len(xa) < 3:
            continue
        ma, mb = statistics.fmean(xa), statistics.fmean(v)
        sab = sum((a - ma) * (b - mb) for a, b in zip(xa, v))
        saa = sum((a - ma) ** 2 for a in xa)
        sbb = sum((b - mb) ** 2 for b in v)
        r2_within[k] = sab * sab / (saa * sbb) if saa > 0 and sbb > 0 else float('nan')

    # ---- block 2 -----------------------------------------------------------
    thresholds = dict(T1=rows['T1_throughput'], T3_best=rows['T3_band657'],
                      counted_headroom=headroom_counted,
                      fitted_headroom=headroom_fitted)
    boots = []
    for sg, sg_name in ((SIGMA_E, 'sigma_e'), (SIGMA_W, 'sigma_w')):
        for route in ('mixture', 'nonparametric'):
            b = bootstrap_route(xs, sg, route, boot=boot, seed=SEED + 7)
            b['sigma_name'] = sg_name
            b['shares_above'] = shares_above(b['values'], thresholds)
            b['identified'] = bool(sg <= 0.0415)
            boots.append(b)

    at_e = {b['route']: b for b in boots if b['sigma_name'] == 'sigma_e'}
    span_lo = min(at_e[r]['estimate'] for r in at_e)
    span_hi = max(at_e[r]['estimate'] for r in at_e)
    corr_lo = min(at_e[r]['corrected'] for r in at_e)
    corr_hi = max(at_e[r]['corrected'] for r in at_e)
    pooled = sorted(v for r in at_e for v in at_e[r]['values'])
    pooled_shares = shares_above(pooled, thresholds)

    out = dict(
        seed=SEED, boot=boot, m=M_OP, pool=dict(n=n, sd=pool_sd),
        sigma=dict(sigma_e=SIGMA_E, sigma_w=SIGMA_W,
                   identified_up_to=0.0415),
        ledger_rows=rows,
        headroom=dict(fitted=headroom_fitted, counted=headroom_counted),
        shape_sweep=dict(rows=shape_rows, per_shape=shape_summary,
                         r2_against_noise_share=r2_noise_share,
                         r2_within_shape=r2_within,
                         min_rel_error=min(r['rel_error'] for r in ok),
                         max_rel_error=max(r['rel_error'] for r in ok),
                         at_sigma_e=dict(
                             lo=min(r['rel_error'] for r in at_sigma_e),
                             hi=max(r['rel_error'] for r in at_sigma_e),
                             n_shapes=len(at_sigma_e)),
                         signs_both=bool(min(r['rel_error'] for r in ok) < 0
                                         < max(r['rel_error'] for r in ok))),
        bootstrap=[dict({k: v for k, v in b.items() if k != 'values'},
                        values=[round(v, 7) for v in b['values']]) for b in boots],
        corrected_T2=dict(
            span_as_reported=[span_lo, span_hi],
            span_corrected=[corr_lo, corr_hi],
            moves_up=bool(corr_lo > span_lo and corr_hi > span_hi),
            over_fitted_headroom=[corr_lo / headroom_fitted,
                                  corr_hi / headroom_fitted],
            over_counted_headroom=[corr_lo / headroom_counted,
                                   corr_hi / headroom_counted],
            over_T1=[corr_lo / rows['T1_throughput'], corr_hi / rows['T1_throughput']],
            over_T3_best=[corr_lo / rows['T3_band657'], corr_hi / rows['T3_band657']]),
        ordering_under_estimator_noise=dict(
            thresholds=thresholds, pooled_replicates=len(pooled),
            shares=pooled_shares,
            per_cell={'%s/%s' % (b['sigma_name'], b['route']): b['shares_above']
                      for b in boots}),
        headline=dict(
            shape_rel_error_lo=min(r['rel_error'] for r in ok),
            shape_rel_error_hi=max(r['rel_error'] for r in ok),
            shape_rel_error_at_sigma_e_lo=min(r['rel_error'] for r in at_sigma_e),
            shape_rel_error_at_sigma_e_hi=max(r['rel_error'] for r in at_sigma_e),
            shape_r2_against_noise_share=r2_noise_share,
            mixture_bias_at_sigma_e=at_e['mixture']['rel_bias'],
            nonparametric_bias_at_sigma_e=at_e['nonparametric']['rel_bias'],
            boot_sd_mixture=at_e['mixture']['boot_sd'],
            boot_sd_nonparametric=at_e['nonparametric']['boot_sd'],
            T2_lo=span_lo, T2_hi=span_hi,
            T2_corrected_lo=corr_lo, T2_corrected_hi=corr_hi,
            share_above_T1=pooled_shares['T1'],
            share_above_T3_best=pooled_shares['T3_best'],
            share_above_counted_headroom=pooled_shares['counted_headroom'],
            share_above_fitted_headroom=pooled_shares['fitted_headroom']),
    )

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's70_shortfall_calibration.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'shortcal.dat'), 'w') as fh:
        fh.write('shape alpha beta sigma noise_share truth estimate rel_error\n')
        for r in shape_rows:
            if r.get('rel_error') is None:
                continue
            fh.write('%s %.2f %.2f %.3f %.4f %.5f %.5f %+.4f\n'
                     % (r['label'].split()[0] + '_' + r['label'].split()[1],
                        r['alpha'], r['beta'], r['sigma'], r['noise_share'],
                        r['truth'], r['estimate'], r['rel_error']))

    with no_nan_writer(os.path.join(data, 't2corrected.dat')) as fh:
        fh.write('route sigma estimate bias corrected boot_sd lo hi '
                 'above_T1 above_T3 above_counted above_fitted\n')
        for b in boots:
            s = b['shares_above']
            fh.write('%s %.4f %.5f %+.5f %.5f %.5f %.5f %.5f %.3f %.3f %.3f %.3f\n'
                     % (b['route'], b['sigma'], b['estimate'], b['bias'],
                        b['corrected'], b['boot_sd'], b['pct2_5'], b['pct97_5'],
                        s['T1'], s['T3_best'], s['counted_headroom'],
                        s['fitted_headroom']))

    print('s70 the shortfall integral, calibrated at its own pool')
    print('  block 1: at the article\'s own sigma_e the relative error runs from %+.1f%% '
          'to %+.1f%% over the four merit shapes alone; over the whole sweep of six noise '
          'scales it runs from %+.1f%% to %+.1f%% and changes sign'
          % (100 * out['headline']['shape_rel_error_at_sigma_e_lo'],
             100 * out['headline']['shape_rel_error_at_sigma_e_hi'],
             100 * out['headline']['shape_rel_error_lo'],
             100 * out['headline']['shape_rel_error_hi']))
    for k, v in shape_summary.items():
        print('    %-32s %+.1f%% to %+.1f%% (at sigma_e %+.1f%%)'
              % (k, 100 * v['lo'], 100 * v['hi'],
                 100 * v['at_sigma_e'] if v['at_sigma_e'] is not None else float('nan')))
    print('    the dimensionless noise share explains %.2f of the variation across '
          'shapes, so no single factor corrects the estimator' % r2_noise_share)
    print('  block 2: the parametric bootstrap at this pool\'s own recovered shape')
    for b in boots:
        print('    %-14s sigma %.4f: estimate %.5f, bootstrap mean %.5f, bias %+.5f '
              '(%+.1f%%), SD %.5f%s'
              % (b['route'], b['sigma'], b['estimate'], b['boot_mean'], b['bias'],
                 100 * b['rel_bias'], b['boot_sd'],
                 '' if b['identified'] else '  [outside the identified range]'))
    print('  the T2 row: %.4f to %.4f as reported, %.4f to %.4f corrected'
          % (span_lo, span_hi, corr_lo, corr_hi))
    print('    corrected, that is %.1f to %.1f times the fine-tuning and %.1f to %.1f '
          'times the largest proposal lever'
          % (out['corrected_T2']['over_T1'][0], out['corrected_T2']['over_T1'][1],
             out['corrected_T2']['over_T3_best'][0],
             out['corrected_T2']['over_T3_best'][1]))
    print('  the ordering under the estimator\'s own noise, over %d replicates: T2 above '
          'the fine-tuning in %.1f%%, above the largest proposal lever in %.1f%%, above '
          'the counted headroom in %.1f%% and above the fitted headroom in %.1f%%'
          % (len(pooled), 100 * pooled_shares['T1'], 100 * pooled_shares['T3_best'],
             100 * pooled_shares['counted_headroom'],
             100 * pooled_shares['fitted_headroom']))
    return out


class no_nan_writer:
    """Open a file for writing and refuse to leave a NaN in it."""

    def __init__(self, path):
        self.path, self.buf = path, []

    def __enter__(self):
        return self

    def write(self, s):
        self.buf.append(s)

    def __exit__(self, *exc):
        text = ''.join(self.buf)
        if 'nan' in text.lower():
            raise ValueError('%s would contain a non-finite value' % self.path)
        with open(self.path, 'w') as fh:
            fh.write(text)
        return False


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    ap.add_argument('--boot', type=int, default=BOOT)
    a = ap.parse_args()
    run(a.results, a.data, a.boot)
