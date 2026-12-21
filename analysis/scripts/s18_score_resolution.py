#!/usr/bin/env python3
"""At what score difference does the one-epoch ordering start to mean anything?

Section 7.1 reports the one-epoch score as a weak ranker (pooled rank
correlation +0.36) and Appendix D bounds the correlation from above.  Neither
tells a practitioner the quantity they need: given two candidates whose scores
differ by d, how often does full training order them the same way?  The 19
pooled models of Table 11 give 171 ordered pairs, which is enough to answer
that as a function of d.

For every pair the script compares the sign of the score difference with the
sign of the difference of the outcome (the 50-epoch accuracy minus the
in-batch reference), bins the pairs by |d| and reports the agreement with a
Wilson interval.  It also reports the smallest |d| at which the agreement
interval clears chance, and the width of the score range over which the
pipeline actually selects, which is what makes the threshold interpretable.

Reads only data/proxy_pooled.dat (shipped with the article).
Writes analysis/results/s18_score_resolution.json and data/scoreres.dat.

Used in Section 8 of the article; Section S15.1 of the supplement; Figure S26.
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson, sign_test, holm, benjamini_hochberg

EDGES = [0.0, 0.01, 0.02, 0.03, 0.04, 1.0]
THRESHOLDS = [0.01, 0.02, 0.03, 0.04]


def run(results, data):
    hdr = None
    rows = []
    with open(os.path.join(data, 'proxy_pooled.dat')) as fh:
        for line in fh:
            if not line.strip():
                continue
            f = line.split()
            if hdr is None:
                hdr = f
                continue
            rows.append((f[0], float(f[hdr.index('proxy')]),
                         float(f[hdr.index('delta')].replace('+', ''))))
    pairs = []
    ties = 0
    for a, b in itertools.combinations(rows, 2):
        dp, dd = a[1] - b[1], a[2] - b[2]
        if dp == 0 or dd == 0:
            ties += 1
            continue
        pairs.append((abs(dp), 1 if (dp > 0) == (dd > 0) else 0))
    pairs.sort()

    bands = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = [a for g, a in pairs if lo <= g < hi]
        if not s:
            continue
        k, n = sum(s), len(s)
        w = wilson(k, n)
        bands.append({'lo': lo, 'hi': hi, 'n': n, 'agree': k, 'rate': k / n,
                      'ci': list(w), 'above_chance': w[0] > 0.5,
                      'sign_p': sign_test(k, n)})
    cum = []
    for t in THRESHOLDS:
        s = [a for g, a in pairs if g >= t]
        if len(s) < 5:
            continue
        k, n = sum(s), len(s)
        w = wilson(k, n)
        cum.append({'threshold': t, 'n': n, 'agree': k, 'rate': k / n,
                    'ci': list(w), 'above_chance': w[0] > 0.5,
                    'sign_p': sign_test(k, n)})
    # The bands and the cumulative thresholds are two families of tests
    # reported together and scanned for the first member that clears chance,
    # which is exactly the situation a raw p does not cover.  Each member
    # therefore carries a Holm-adjusted p within its own family, and the
    # resolving threshold is reported both on the raw intervals (as before)
    # and on the family-wise adjusted ones.
    for fam in (bands, cum):
        ad = holm([e['sign_p'] for e in fam])
        bh = benjamini_hochberg([e['sign_p'] for e in fam])
        for e, a, b in zip(fam, ad, bh):
            e['sign_p_holm'] = a
            e['sign_p_bh'] = b
            e['above_chance_holm'] = e['ci'][0] > 0.5 and a < 0.05
    allk, alln = sum(a for _, a in pairs), len(pairs)
    wa = wilson(allk, alln)
    pv = [r[1] for r in rows]
    dv = [r[2] for r in rows]
    resolving = next((c['threshold'] for c in cum if c['above_chance']), None)
    resolving_holm = next((c['threshold'] for c in cum
                           if c['above_chance_holm']), None)

    out = {
        'n_models': len(rows), 'n_pairs': alln, 'n_ties': ties,
        'all': {'agree': allk, 'n': alln, 'rate': allk / alln, 'ci': list(wa),
                'sign_p': sign_test(allk, alln)},
        'bands': bands, 'cumulative': cum,
        'resolving_threshold': resolving,
        'resolving_threshold_holm': resolving_holm,
        'families': {'bands': len(bands), 'cumulative': len(cum)},
        'score_range': [min(pv), max(pv)], 'score_span': max(pv) - min(pv),
        'outcome_range': [min(dv), max(dv)], 'outcome_span': max(dv) - min(dv),
        'threshold_as_share_of_span':
            (resolving / (max(pv) - min(pv))) if resolving else None,
        'lowest_band_share_of_span': EDGES[1] / (max(pv) - min(pv))}

    os.makedirs(results, exist_ok=True)
    json.dump(out, open(os.path.join(results, 's18_score_resolution.json'), 'w'),
              indent=1)
    with open(os.path.join(data, 'scoreres.dat'), 'w') as fh:
        fh.write('lo hi n agree rate lo_ci hi_ci\n')
        for b in bands:
            fh.write('%.3f %.3f %d %d %.5f %.5f %.5f\n'
                     % (b['lo'], b['hi'], b['n'], b['agree'], b['rate'],
                        b['ci'][0], b['ci'][1]))

    print('s18 resolution of the one-epoch score')
    print('  %d models, %d ordered pairs (%d tied and dropped)'
          % (out['n_models'], alln, ties))
    print('  the score values the pipeline selects over span %.4f (%.4f to %.4f)'
          % (out['score_span'], out['score_range'][0], out['score_range'][1]))
    print('  all pairs: %d of %d agree = %.3f [%.3f, %.3f]'
          % (allk, alln, allk / alln, wa[0], wa[1]))
    for b in bands:
        print('    |d| in [%.2f, %.2f): %3d pairs, agreement %.3f [%.3f, %.3f]%s'
              % (b['lo'], b['hi'], b['n'], b['rate'], b['ci'][0], b['ci'][1],
                 '' if b['above_chance'] else '   (interval contains 0.5)'))
    for c in cum:
        print('    |d| >= %.2f:        %3d pairs, agreement %.3f [%.3f, %.3f]%s'
              % (c['threshold'], c['n'], c['rate'], c['ci'][0], c['ci'][1],
                 '' if c['above_chance'] else '   (interval contains 0.5)'))
    if resolving:
        print('  the smallest threshold whose interval clears chance is %.2f, '
              'which is %.0f%% of the span the pipeline selects over'
              % (resolving, 100 * out['threshold_as_share_of_span']))
    print('  the %d bands and the %d cumulative thresholds are two families '
          'scanned for the first member that clears chance, so each member '
          'also carries a Holm-adjusted p within its family:'
          % (len(bands), len(cum)))
    for e in bands:
        print('    band %.2f-%.2f  %2d/%2d  raw %.4f  Holm %.4f  BH %.4f'
              % (e['lo'], e['hi'], e['agree'], e['n'], e['sign_p'],
                 e['sign_p_holm'], e['sign_p_bh']))
    for e in cum:
        print('    gap >= %.2f     %2d/%2d  raw %.4f  Holm %.4f  BH %.4f'
              % (e['threshold'], e['agree'], e['n'], e['sign_p'],
                 e['sign_p_holm'], e['sign_p_bh']))
    print('  the smallest threshold that clears chance with its family-wise '
          'adjusted p is %s' % out['resolving_threshold_holm'])
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
