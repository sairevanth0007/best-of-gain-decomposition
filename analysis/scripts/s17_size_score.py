#!/usr/bin/env python3
"""Is the one-epoch selection score a readout of the parameter count?

Section 7.2 shows that over the 11 pooled fully trained models the parameter
count orders the outcome of full training and the one-epoch score does not.
That comparison rests on 11 models.  The database behind Fig. 3b holds the
parameter count and the one-epoch accuracy of 2,418 valid generated candidates
and of 3,630 corpus models, which lets the first half of the mechanism -- what
the score itself responds to -- be measured with three orders of magnitude more
support.

The script computes

  (a) the rank correlation of log10(parameters) with the one-epoch accuracy,
      over the generated candidates, over the corpus models and over both;
  (b) two robustness forms of (a) for the generated candidates, because the
      2,418 rows are not independent: the same correlation over the 575
      distinct parameter counts with the median accuracy of each, and a
      bootstrap that resamples distinct parameter counts rather than rows;
  (c) the median one-epoch accuracy per half decade of size, which locates the
      band in which the score peaks against the band the generator actually
      samples;
  (d) the size-matched comparison of generated against corpus candidates:
      the crude difference of means, the difference inside the half decades in
      which both are present, and the difference after standardising the
      generated candidates to the corpus size distribution.

Reads only data/params_onepoch.dat (shipped with the article).
Writes analysis/results/s17_size_score.json and data/sizeacc.dat.

Used in Section 9 of the article; Section S15.2 of the supplement; Figure S7.
"""
import json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import spearman, spearman_p, fisher_ci_spearman, norm_cdf, _rank

BINW = 0.5          # width of a size bin in decades
MINBIN = 10         # a bin needs this many candidates to be reported as matched
MINPEAK = 50        # a bin needs this many to be eligible as the peak band
NBOOT = 2000
SEED = 20261125


def _read(data):
    gen, cor = [], []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        for i, line in enumerate(fh):
            if i == 0 or not line.strip():
                continue
            s, p, a = line.split()
            (gen if s == 'generated' else cor).append((int(p), float(a)))
    return gen, cor


def _quant(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (k - f) * (v[c] - v[f])


def _median(v):
    return _quant(v, 0.5)


def _binkey(p):
    return math.floor(math.log10(p) / BINW) * BINW


def _mannwhitney(a, b):
    """common-language effect size P(a > b) with the normal-approximation p."""
    rk = _rank(list(a) + list(b))
    na, nb = len(a), len(b)
    U = sum(rk[:na]) - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    sd = math.sqrt(na * nb * (na + nb + 1) / 12.0)
    z = (U - mu) / sd
    return U / (na * nb), z, 2 * (1 - norm_cdf(abs(z)))


def _rho_block(pairs, label):
    x = [math.log10(p) for p, _ in pairs]
    y = [a for _, a in pairs]
    rho = spearman(x, y)
    lo, hi = fisher_ci_spearman(rho, len(pairs))
    return {'label': label, 'n': len(pairs), 'rho': rho, 'ci': [lo, hi],
            'p': spearman_p(rho, len(pairs)),
            'mean_acc': sum(y) / len(y), 'median_log10': _median(x)}


def run(results, data):
    gen, cor = _read(data)
    out = {}

    # (a) the relation itself
    out['generated'] = _rho_block(gen, 'generated candidates')
    out['corpus'] = _rho_block(cor, 'corpus models')
    out['all'] = _rho_block(gen + cor, 'both pools')

    # (b) robustness for the generated pool
    by = {}
    for p, a in gen:
        by.setdefault(p, []).append(a)
    keys = sorted(by)
    xs = [math.log10(k) for k in keys]
    ys = [_median(by[k]) for k in keys]
    rho_d = spearman(xs, ys)
    lo_d, hi_d = fisher_ci_spearman(rho_d, len(keys))
    rnd = random.Random(SEED)
    bs_d, bs_r = [], []
    for _ in range(NBOOT):
        idx = [rnd.randrange(len(keys)) for _ in range(len(keys))]
        bs_d.append(spearman([xs[i] for i in idx], [ys[i] for i in idx]))
        bx, byy = [], []
        for i in idx:
            k = keys[i]
            for a in by[k]:
                bx.append(math.log10(k))
                byy.append(a)
        bs_r.append(spearman(bx, byy))
    bs_d.sort()
    bs_r.sort()
    q = lambda v, p: v[max(0, min(len(v) - 1, int(round(p * (len(v) - 1)))))]
    out['generated_distinct'] = {
        'n_distinct': len(keys), 'rho': rho_d, 'ci': [lo_d, hi_d],
        'p': spearman_p(rho_d, len(keys)),
        'boot_ci': [q(bs_d, 0.025), q(bs_d, 0.975)]}
    out['generated_cluster_boot_ci'] = [q(bs_r, 0.025), q(bs_r, 0.975)]

    # (c) the band in which the score peaks
    bg, bc = {}, {}
    for p, a in gen:
        bg.setdefault(_binkey(p), []).append(a)
    for p, a in cor:
        bc.setdefault(_binkey(p), []).append(a)
    bins = []
    for k in sorted(set(bg) | set(bc)):
        g, c = bg.get(k, []), bc.get(k, [])
        bins.append({
            'lo': k, 'hi': k + BINW,
            'n_gen': len(g), 'n_cor': len(c),
            'gen_share': len(g) / len(gen),
            'gen_median': _median(g) if g else None,
            'gen_mean': (sum(g) / len(g)) if g else None,
            'gen_p90': _quant(g, 0.9) if g else None,
            'cor_median': _median(c) if c else None,
            'cor_mean': (sum(c) / len(c)) if c else None})
    out['bins'] = bins
    med_bin = _binkey(_median([p for p, _ in gen]))
    peak = max((b for b in bins if b['n_gen'] >= MINPEAK),
               key=lambda b: b['gen_median'])
    atmed = next(b for b in bins if b['lo'] == med_bin)
    out['peak_band'] = {
        'median_size_bin': [atmed['lo'], atmed['hi']],
        'median_size_bin_median_acc': atmed['gen_median'],
        'median_size_bin_n': atmed['n_gen'],
        'peak_bin': [peak['lo'], peak['hi']],
        'peak_bin_median_acc': peak['gen_median'],
        'peak_bin_n': peak['n_gen'],
        'gain': peak['gen_median'] - atmed['gen_median'],
        'share_below_peak': sum(b['n_gen'] for b in bins
                                if b['lo'] < peak['lo']) / len(gen),
        'share_at_or_above_peak': sum(b['n_gen'] for b in bins
                                      if b['lo'] >= peak['lo']) / len(gen),
        'gen_median_params': _median([p for p, _ in gen]),
        'cor_median_params': _median([p for p, _ in cor])}

    # (d) the size-matched comparison
    gmean = sum(a for _, a in gen) / len(gen)
    cmean = sum(a for _, a in cor) / len(cor)
    matched = [b['lo'] for b in bins
               if b['n_gen'] >= MINBIN and b['n_cor'] >= MINBIN]
    gm = [a for k in matched for a in bg[k]]
    cm = [a for k in matched for a in bc[k]]
    wtot = sum(len(bc[k]) for k in matched)
    std = sum((len(bc[k]) / wtot) * (sum(bg[k]) / len(bg[k])) for k in matched)
    A_all, z_all, p_all = _mannwhitney([a for _, a in gen], [a for _, a in cor])
    A_m, z_m, p_m = _mannwhitney(gm, cm)
    crude = cmean - gmean
    resid = cmean - std
    out['matched'] = {
        'bins': [[k, k + BINW] for k in matched],
        'overlap_share_of_generated': len(gm) / len(gen),
        'n_gen': len(gm), 'n_cor': len(cm),
        'gen_mean_all': gmean, 'cor_mean_all': cmean, 'crude_gap': crude,
        'gen_mean_matched': sum(gm) / len(gm), 'cor_mean_matched': sum(cm) / len(cm),
        'matched_gap': sum(cm) / len(cm) - sum(gm) / len(gm),
        'standardised_gen_mean': std, 'standardised_gap': resid,
        'share_of_gap_from_size': (crude - resid) / crude,
        'cles_all': A_all, 'z_all': z_all, 'p_all': p_all,
        'cles_matched': A_m, 'z_matched': z_m, 'p_matched': p_m,
        'per_bin': [{'lo': k, 'hi': k + BINW,
                     'gen_mean': sum(bg[k]) / len(bg[k]),
                     'cor_mean': sum(bc[k]) / len(bc[k]),
                     'gap': sum(bc[k]) / len(bc[k]) - sum(bg[k]) / len(bg[k]),
                     'n_gen': len(bg[k]), 'n_cor': len(bc[k])} for k in matched],
        'gen_p99_matched': _quant(gm, 0.99), 'cor_p99_matched': _quant(cm, 0.99),
        'gen_max_matched': max(gm), 'cor_max_matched': max(cm)}

    os.makedirs(results, exist_ok=True)
    json.dump(out, open(os.path.join(results, 's17_size_score.json'), 'w'), indent=1)

    with open(os.path.join(data, 'sizeacc.dat'), 'w') as fh:
        fh.write('lo hi n_gen gen_median gen_p90 gen_share n_cor cor_median\n')
        for b in bins:
            fh.write('%.1f %.1f %d %s %s %.5f %d %s\n' % (
                b['lo'], b['hi'], b['n_gen'],
                'nan' if b['gen_median'] is None else '%.5f' % b['gen_median'],
                'nan' if b['gen_p90'] is None else '%.5f' % b['gen_p90'],
                b['gen_share'], b['n_cor'],
                'nan' if b['cor_median'] is None else '%.5f' % b['cor_median']))

    g, c, a = out['generated'], out['corpus'], out['all']
    print('s17 the one-epoch score against the parameter count')
    print('  generated candidates: n=%d rho=%+.4f [%+.4f, %+.4f] p=%.2e'
          % (g['n'], g['rho'], g['ci'][0], g['ci'][1], g['p']))
    print('    distinct sizes:     n=%d rho=%+.4f [%+.4f, %+.4f]; '
          'size-clustered bootstrap of the full set [%+.3f, %+.3f]'
          % (out['generated_distinct']['n_distinct'], out['generated_distinct']['rho'],
             out['generated_distinct']['ci'][0], out['generated_distinct']['ci'][1],
             out['generated_cluster_boot_ci'][0], out['generated_cluster_boot_ci'][1]))
    print('  corpus models:        n=%d rho=%+.4f [%+.4f, %+.4f] p=%.2e (one decade wide)'
          % (c['n'], c['rho'], c['ci'][0], c['ci'][1], c['p']))
    print('  both pools:           n=%d rho=%+.4f [%+.4f, %+.4f]'
          % (a['n'], a['rho'], a['ci'][0], a['ci'][1]))
    pb = out['peak_band']
    print('  the band the score rewards against the band the generator samples:')
    print('    generated median size %.3f M, in 10^%.1f-10^%.1f, median accuracy %.4f'
          % (pb['gen_median_params'] / 1e6, pb['median_size_bin'][0],
             pb['median_size_bin'][1], pb['median_size_bin_median_acc']))
    print('    best-supported band 10^%.1f-10^%.1f (n=%d), median accuracy %.4f, '
          '%+.4f higher' % (pb['peak_bin'][0], pb['peak_bin'][1], pb['peak_bin_n'],
                            pb['peak_bin_median_acc'], pb['gain']))
    print('    %.1f%% of the candidates fall below that band'
          % (100 * pb['share_below_peak']))
    m = out['matched']
    print('  generated against corpus, size-matched:')
    print('    crude gap %+.4f (gen %.4f, corpus %.4f), P(gen>corpus)=%.3f'
          % (m['crude_gap'], m['gen_mean_all'], m['cor_mean_all'], m['cles_all']))
    print('    only %.1f%% of the generated candidates reach the corpus size range'
          % (100 * m['overlap_share_of_generated']))
    for b in m['per_bin']:
        print('    10^%.1f-10^%.1f: gen %.4f (n=%d) corpus %.4f (n=%d) gap %+.4f'
              % (b['lo'], b['hi'], b['gen_mean'], b['n_gen'], b['cor_mean'],
                 b['n_cor'], b['gap']))
    print('    after standardising to the corpus size distribution: gap %+.4f, '
          'so %.1f%% of the crude gap is size'
          % (m['standardised_gap'], 100 * m['share_of_gap_from_size']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
