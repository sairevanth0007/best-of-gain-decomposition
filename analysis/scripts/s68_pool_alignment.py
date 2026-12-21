#!/usr/bin/env python3
"""At a matched parameter count, what the generator writes is as good as the corpus.

Section~\\ref{sec:threats} states the limit of the whole of Term 3 in one
sentence: the size prior is an association, because the candidates were not
assigned their sizes, so a generator constrained to a band need not write the
architectures the band's rate was counted on.  Nothing in the shipped data can
make the restriction an experiment.  Something in it can test the part of the
association that matters, which is whether architecture size predicts merit
because of the generator or because of the architectures.

The article ships two pools of one-epoch accuracies with their parameter
counts: 2,418 candidates the loop generated and 3,630 models of the corpus the
generator was fitted to, which were produced by a different process entirely.
Where the two overlap in size they are two samples of the same architecture
space drawn by two unrelated procedures, so a comparison at matched size asks
exactly the right question.  If the size--merit relation belongs to the
architectures, the pools coincide once size is held fixed.  If it belongs to the
generator, they do not.

The script does this three ways, so that the answer does not rest on one
functional form.  A regression over the overlapping decade with a common slope
and a pool offset gives the offset with its standard error and tests whether the
slopes differ.  A stratified comparison within narrow sub-bands aggregates the
pools' median difference at genuinely matched size, with an interval that
resamples architectures.  And a rank test inside each sub-band gives a
distribution-free reading of the same contrast.

The continuous size--merit curve of the generated pool is fitted in the same
pass, since the article prices size in half-decade bands and a band is a
discretisation of a curve.  The curve's maximum locates the size the loop should
prefer without reference to any band edge, and it is reported with an interval
that resamples architectures.

Reads data/params_onepoch.dat and, where it is present, the report of s17.
Writes analysis/results/s68_pool_alignment.json and data/alignment.dat.
Standard library only.

Used in Sections 9 and 14 of the article; Sections S3, S10.1 and S14 of the
supplement; Figure S30.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import spearman, spearman_p, f_sf, mannwhitney     # noqa: E402

SEED = 20261208
BOOT = 1500
OVERLAP = (7.0, 8.0)          # the decade both pools occupy
SUB = 0.1                     # width of a matched-size stratum, in dex
MIN_PER_CELL = 3              # candidates of each pool needed for a stratum


def read_pool(data):
    gen, cor = [], []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) <= max(i_s, i_p, i_a):
                continue
            rec = (math.log10(float(f[i_p])), float(f[i_a]), int(float(f[i_p])))
            (gen if f[i_s] == 'generated' else cor).append(rec)
    return gen, cor


def ols(X, y):
    """Normal equations with Gauss-Jordan; p is small so this is enough."""
    p = len(X[0])
    A = [[sum(X[r][i] * X[r][j] for r in range(len(X))) for j in range(p)] + [
        sum(X[r][i] * y[r] for r in range(len(X)))] for i in range(p)]
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        d = A[c][c]
        if abs(d) < 1e-14:
            return None, None
        A[c] = [v / d for v in A[c]]
        for r in range(p):
            if r != c and A[r][c]:
                fac = A[r][c]
                A[r] = [a - fac * b for a, b in zip(A[r], A[c])]
    beta = [A[i][p] for i in range(p)]
    res = [y[r] - sum(X[r][i] * beta[i] for i in range(p)) for r in range(len(X))]
    return beta, res


def inv_xtx(X):
    p = len(X[0])
    A = [[sum(X[r][i] * X[r][j] for r in range(len(X))) for j in range(p)] for i in range(p)]
    I = [[1.0 if i == j else 0.0 for j in range(p)] for i in range(p)]
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        I[c], I[piv] = I[piv], I[c]
        d = A[c][c]
        if abs(d) < 1e-14:
            return None
        A[c] = [v / d for v in A[c]]
        I[c] = [v / d for v in I[c]]
        for r in range(p):
            if r != c and A[r][c]:
                fac = A[r][c]
                A[r] = [a - fac * b for a, b in zip(A[r], A[c])]
                I[r] = [a - fac * b for a, b in zip(I[r], I[c])]
    return I


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pct(v, q):
    s = sorted(x for x in v if x == x)
    if not s:
        return float('nan')
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def run(results='analysis/results', data='data'):
    rng = random.Random(SEED)
    gen, cor = read_pool(data)
    lo, hi = OVERLAP
    g_ov = [(x, y, p) for x, y, p in gen if lo <= x <= hi]
    c_ov = [(x, y, p) for x, y, p in cor if lo <= x <= hi]

    # ---------------- one curve or two: common slope with a pool offset ---- #
    X = [[1.0, x, 1.0] for x, _, _ in g_ov] + [[1.0, x, 0.0] for x, _, _ in c_ov]
    y = [v for _, v, _ in g_ov] + [v for _, v, _ in c_ov]
    beta, res = ols(X, y)
    n, p = len(y), 3
    s2 = sum(r * r for r in res) / (n - p)
    V = inv_xtx(X)
    se_off = math.sqrt(s2 * V[2][2])
    X2 = [[1.0, x, 1.0, x] for x, _, _ in g_ov] + [[1.0, x, 0.0, 0.0] for x, _, _ in c_ov]
    beta2, res2 = ols(X2, y)
    rss1 = sum(r * r for r in res)
    rss2 = sum(r * r for r in res2)
    F = ((rss1 - rss2) / 1) / (rss2 / (n - 4))
    slope_p = f_sf(F, 1, n - 4)

    # ---------------- stratified comparison at matched size ---------------- #
    cells, k = [], 0
    while lo + k * SUB < hi - 1e-9:
        a, b = lo + k * SUB, lo + (k + 1) * SUB
        gg = [v for x, v, _ in g_ov if a <= x < b]
        cc = [v for x, v, _ in c_ov if a <= x < b]
        if len(gg) >= MIN_PER_CELL and len(cc) >= MIN_PER_CELL:
            _, z, pmw = mannwhitney(gg, cc)
            cells.append(dict(lo=a, hi=b, n_gen=len(gg), n_cor=len(cc),
                              median_gen=median(gg), median_cor=median(cc),
                              diff=median(gg) - median(cc),
                              ranksum_z=z, ranksum_p=pmw))
        k += 1
    diffs = [c['diff'] for c in cells]

    def pool_cells(cs):
        if not cs:
            return float('nan')
        return (sum(c['diff'] * (c['n_gen'] + c['n_cor']) for c in cs)
                / sum(c['n_gen'] + c['n_cor'] for c in cs))

    pooled = pool_cells(cells)
    # the generated pool thins out sharply above the middle of the overlap, and
    # the band the ledger prices ends at 10^7, so the two halves are reported
    # apart: the lower half is the part of the overlap the ledger's lever
    # actually extrapolates from
    SPLIT_AT = 7.5
    lower = [c for c in cells if c['hi'] <= SPLIT_AT + 1e-9]
    upper = [c for c in cells if c['lo'] >= SPLIT_AT - 1e-9]
    halves = dict(
        split_at=SPLIT_AT,
        lower=dict(cells=len(lower), pooled=pool_cells(lower),
                   n_gen=sum(c['n_gen'] for c in lower),
                   generated_higher=sum(1 for c in lower if c['diff'] > 0)),
        upper=dict(cells=len(upper), pooled=pool_cells(upper),
                   n_gen=sum(c['n_gen'] for c in upper),
                   generated_higher=sum(1 for c in upper if c['diff'] > 0)))
    # interval over architectures, resampling the generated side's counts
    gkeys = sorted({p for _, _, p in g_ov})
    gby = {}
    for x, v, pp in g_ov:
        gby.setdefault(pp, []).append((x, v))
    boot_pooled, boot_low, boot_up = [], [], []
    for _ in range(BOOT):
        sel = [gkeys[rng.randrange(len(gkeys))] for _ in gkeys]
        rows = [(x, v) for kk in sel for x, v in gby[kk]]
        acc = {'all': [0.0, 0.0], 'low': [0.0, 0.0], 'up': [0.0, 0.0]}
        for c in cells:
            gg = [v for x, v in rows if c['lo'] <= x < c['hi']]
            if len(gg) < MIN_PER_CELL:
                continue
            w = len(gg) + c['n_cor']
            d = (median(gg) - c['median_cor']) * w
            acc['all'][0] += d; acc['all'][1] += w
            tag = 'low' if c['hi'] <= SPLIT_AT + 1e-9 else ('up' if c['lo'] >= SPLIT_AT - 1e-9 else None)
            if tag:
                acc[tag][0] += d; acc[tag][1] += w
        boot_pooled.append(acc['all'][0] / acc['all'][1] if acc['all'][1] else float('nan'))
        boot_low.append(acc['low'][0] / acc['low'][1] if acc['low'][1] else float('nan'))
        boot_up.append(acc['up'][0] / acc['up'][1] if acc['up'][1] else float('nan'))
    halves['lower']['lo'] = pct(boot_low, 0.025); halves['lower']['hi'] = pct(boot_low, 0.975)
    halves['upper']['lo'] = pct(boot_up, 0.025); halves['upper']['hi'] = pct(boot_up, 0.975)
    halves['lower']['contains_zero'] = bool(halves['lower']['lo'] <= 0 <= halves['lower']['hi'])
    halves['upper']['contains_zero'] = bool(halves['upper']['lo'] <= 0 <= halves['upper']['hi'])

    # ---------------- the continuous size-merit curve ---------------------- #
    gx = [x for x, _, _ in gen]
    gy = [v for _, v, _ in gen]
    Xq = [[1.0, x, x * x] for x in gx]
    bq, rq = ols(Xq, gy)
    peak = -bq[1] / (2 * bq[2]) if bq[2] else float('nan')
    sstot = sum((v - sum(gy) / len(gy)) ** 2 for v in gy)
    r2q = 1 - sum(r * r for r in rq) / sstot
    Xl = [[1.0, x] for x in gx]
    bl, rl = ols(Xl, gy)
    r2l = 1 - sum(r * r for r in rl) / sstot
    rho_g = spearman(gx, gy)
    rho_c = spearman([x for x, _, _ in cor], [v for _, v, _ in cor])
    allkeys = sorted({p for _, _, p in gen})
    aby = {}
    for x, v, pp in gen:
        aby.setdefault(pp, []).append((x, v))
    peaks = []
    for _ in range(BOOT):
        sel = [allkeys[rng.randrange(len(allkeys))] for _ in allkeys]
        rows = [(x, v) for kk in sel for x, v in aby[kk]]
        bb, _ = ols([[1.0, x, x * x] for x, _ in rows], [v for _, v in rows])
        if bb and bb[2] < 0:
            peaks.append(-bb[1] / (2 * bb[2]))
    out = dict(
        seed=SEED, boot=BOOT, overlap=list(OVERLAP), stratum_dex=SUB,
        overlap_counts=dict(generated=len(g_ov), corpus=len(c_ov),
                            generated_keys=len(gkeys)),
        common_slope=dict(slope_per_dex=beta[1], offset_generated_minus_corpus=beta[2],
                          offset_se=se_off,
                          offset_lo=beta[2] - 1.959963985 * se_off,
                          offset_hi=beta[2] + 1.959963985 * se_off,
                          offset_contains_zero=bool(abs(beta[2]) < 1.959963985 * se_off),
                          slope_difference_F=F, slope_difference_p=slope_p),
        stratified=dict(cells=cells, n_cells=len(cells),
                        pooled_difference=pooled,
                        pooled_lo=pct(boot_pooled, 0.025),
                        pooled_hi=pct(boot_pooled, 0.975),
                        cells_generated_higher=sum(1 for d in diffs if d > 0),
                        halves=halves,
                        contains_zero=bool(pct(boot_pooled, 0.025) <= 0 <= pct(boot_pooled, 0.975))),
        size_merit_curve=dict(
            quadratic=dict(b0=bq[0], b1=bq[1], b2=bq[2], r2=r2q, peak_log10=peak,
                           peak_lo=pct(peaks, 0.025), peak_hi=pct(peaks, 0.975),
                           bounded_share=len(peaks) / BOOT),
            linear=dict(slope_per_dex=bl[1], r2=r2l),
            spearman_generated=dict(rho=rho_g, p=spearman_p(rho_g, len(gx)), n=len(gx)),
            spearman_corpus=dict(rho=rho_c, p=spearman_p(rho_c, len(cor)), n=len(cor))),
    )
    out['headline'] = dict(
        offset=beta[2], offset_se=se_off,
        offset_contains_zero=out['common_slope']['offset_contains_zero'],
        stratified_pooled=pooled,
        stratified_lo=out['stratified']['pooled_lo'],
        stratified_hi=out['stratified']['pooled_hi'],
        stratified_contains_zero=out['stratified']['contains_zero'],
        lower_half_pooled=halves['lower']['pooled'],
        lower_half_lo=halves['lower']['lo'], lower_half_hi=halves['lower']['hi'],
        lower_half_contains_zero=halves['lower']['contains_zero'],
        upper_half_pooled=halves['upper']['pooled'],
        upper_half_lo=halves['upper']['lo'], upper_half_hi=halves['upper']['hi'],
        peak_log10=peak, peak_lo=out['size_merit_curve']['quadratic']['peak_lo'],
        peak_hi=out['size_merit_curve']['quadratic']['peak_hi'],
        rho_generated=rho_g, rho_corpus=rho_c)

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's68_pool_alignment.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'alignment.dat'), 'w') as fh:
        fh.write('lo hi n_gen n_cor median_gen median_cor diff\n')
        for c in cells:
            fh.write('%.2f %.2f %d %d %.5f %.5f %+.5f\n'
                     % (c['lo'], c['hi'], c['n_gen'], c['n_cor'], c['median_gen'],
                        c['median_cor'], c['diff']))

    print('s68 the two pools at a matched parameter count')
    oc = out['overlap_counts']
    print('  overlap 10^%.1f-10^%.1f: %d generated candidates over %d counts against '
          '%d corpus models' % (lo, hi, oc['generated'], oc['generated_keys'], oc['corpus']))
    cs = out['common_slope']
    print('  common slope %.4f per dex; pool offset (generated minus corpus) %+.4f '
          '+/- %.4f, 95%% [%+.4f, %+.4f], %s zero'
          % (cs['slope_per_dex'], cs['offset_generated_minus_corpus'], cs['offset_se'],
             cs['offset_lo'], cs['offset_hi'],
             'containing' if cs['offset_contains_zero'] else 'excluding'))
    print('    slopes differ: F = %.2f on 1 and %d df, p = %.4f'
          % (cs['slope_difference_F'], len(y) - 4, cs['slope_difference_p']))
    st = out['stratified']
    print('  %d matched strata of %.1f dex: the generated median is higher in %d of them; '
          'pooled difference %+.4f [%+.4f, %+.4f], %s zero'
          % (st['n_cells'], SUB, st['cells_generated_higher'], st['pooled_difference'],
             st['pooled_lo'], st['pooled_hi'],
             'containing' if st['contains_zero'] else 'excluding'))
    print('    split at 10^%.1f: below it %+.4f [%+.4f, %+.4f] on %d generated '
          'candidates in %d strata, %s zero; above it %+.4f [%+.4f, %+.4f] on %d in %d'
          % (halves['split_at'], halves['lower']['pooled'], halves['lower']['lo'],
             halves['lower']['hi'], halves['lower']['n_gen'], halves['lower']['cells'],
             'containing' if halves['lower']['contains_zero'] else 'excluding',
             halves['upper']['pooled'], halves['upper']['lo'], halves['upper']['hi'],
             halves['upper']['n_gen'], halves['upper']['cells']))
    for c in cells:
        print('    10^%.1f-10^%.1f: %3d generated (median %.4f) against %4d corpus '
              '(median %.4f), difference %+.4f'
              % (c['lo'], c['hi'], c['n_gen'], c['median_gen'], c['n_cor'],
                 c['median_cor'], c['diff']))
    q = out['size_merit_curve']['quadratic']
    print('  the generated pool\'s size-merit curve: peak at 10^%.3f [10^%.3f, 10^%.3f], '
          'R2 = %.4f (linear %.4f); concave in %.3f of architecture resamples'
          % (q['peak_log10'], q['peak_lo'], q['peak_hi'], q['r2'],
             out['size_merit_curve']['linear']['r2'], q['bounded_share']))
    print('    Spearman size-accuracy: generated %+.4f (n = %d), corpus %+.4f (n = %d), '
          'the corpus pool lying past the peak'
          % (rho_g, len(gx), rho_c, len(cor)))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
