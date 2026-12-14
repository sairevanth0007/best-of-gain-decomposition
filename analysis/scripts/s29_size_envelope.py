#!/usr/bin/env python3
"""At its own size, is what the generator writes worse than the corpus?

Section 7.2 reports that the crude accuracy gap between the generated
candidates and the GA corpus is 28.5% size after standardisation and
that the remainder cannot be resolved, because only 3.3% of the generated
candidates reach the corpus decade.  That is the right negative statement about
the gap, but it leaves the question a reader asks next unanswered: inside the
one size range where both pools are present, how do they compare?

The script builds the accuracy envelope of each pool by half-decade of
parameter count -- the median, the 90th percentile and the maximum -- so that
the comparison is made at matched size rather than over the pools as a whole,
and reports the overlapping bands with the count behind each number.  The
median is the typical candidate, the 90th percentile is what a selection that
keeps the top tenth would see, and the maximum is what a selection that trains
the best in full would find.

The two pools are not comparable as processes: a corpus entry is the best
stored record of a search that already finished, a generated candidate is one
draw, and neither pool was assigned its sizes.  So the envelope bounds the
difference rather than estimating it, and in the direction that favours the
corpus; a generated pool that matches the corpus under that bound has not been
shown to be worse.

Reads only data/params_onepoch.dat (shipped with the article).  Writes
analysis/results/s29_size_envelope.json and data/envelope.dat.

Used in Section 7.2 (sec:sizescore), its envelope table and Appendix E.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MIN_N = 20  # a band is compared only if both pools hold at least this many models


def _q(v, p):
    if not v:
        return float('nan')
    s = sorted(v)
    i = min(len(s) - 1, int(p * len(s)))
    return s[i]


def _band(p):
    return math.floor(math.log10(p) * 2) / 2.0


def run(results, data):
    gen, cor = {}, {}
    ng = nc = 0
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        fh.readline()
        for ln in fh:
            s, p, a = ln.split()
            b = _band(int(p))
            if s == 'generated':
                gen.setdefault(b, []).append(float(a))
                ng += 1
            else:
                cor.setdefault(b, []).append(float(a))
                nc += 1

    bands = []
    for b in sorted(set(gen) | set(cor)):
        g, c = gen.get(b, []), cor.get(b, [])
        bands.append(dict(
            band=b, n_gen=len(g), n_cor=len(c),
            gen_median=_q(g, 0.5), gen_p90=_q(g, 0.9), gen_max=max(g) if g else float('nan'),
            cor_median=_q(c, 0.5), cor_p90=_q(c, 0.9), cor_max=max(c) if c else float('nan'),
            comparable=bool(len(g) >= MIN_N and len(c) >= MIN_N)))

    comp = [b for b in bands if b['comparable']]
    for b in comp:
        b['d_median'] = b['gen_median'] - b['cor_median']
        b['d_p90'] = b['gen_p90'] - b['cor_p90']
        b['d_max'] = b['gen_max'] - b['cor_max']

    overlap_gen = sum(b['n_gen'] for b in comp)
    out = dict(n_generated=ng, n_corpus=nc, min_n=MIN_N, bands=bands,
               comparable_bands=['10^%.1f-10^%.1f' % (b['band'], b['band'] + 0.5) for b in comp],
               comparable=comp,
               generated_share_in_comparable=overlap_gen / ng,
               corpus_share_in_comparable=sum(b['n_cor'] for b in comp) / nc,
               )
    # the whole-pool medians, for contrast
    allg = [a for v in gen.values() for a in v]
    allc = [a for v in cor.values() for a in v]
    out['pool_medians'] = dict(generated=_q(allg, 0.5), corpus=_q(allc, 0.5),
                               difference=_q(allc, 0.5) - _q(allg, 0.5))

    with open(os.path.join(results, 's29_size_envelope.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'envelope.dat'), 'w') as fh:
        fh.write('band n_gen gen_median gen_p90 gen_max n_cor cor_median cor_p90 cor_max\n')
        for b in bands:
            fh.write('%.1f %d %.5f %.5f %.5f %d %.5f %.5f %.5f\n' % (
                b['band'], b['n_gen'], b['gen_median'], b['gen_p90'], b['gen_max'],
                b['n_cor'], b['cor_median'], b['cor_p90'], b['cor_max']))

    print('s29 the accuracy envelope at matched size (%d generated, %d corpus)' % (ng, nc))
    print('  band              n_gen  median    p90     max   |  n_cor  median    p90     max')
    for b in bands:
        print('  10^%.1f-10^%.1f    %5d  %.4f  %.4f  %.4f  |  %5d  %s  %s  %s%s'
              % (b['band'], b['band'] + 0.5, b['n_gen'], b['gen_median'], b['gen_p90'],
                 b['gen_max'], b['n_cor'],
                 ('%.4f' % b['cor_median']) if b['n_cor'] else '  --  ',
                 ('%.4f' % b['cor_p90']) if b['n_cor'] else '  --  ',
                 ('%.4f' % b['cor_max']) if b['n_cor'] else '  --  ',
                 '   <- compared' if b['comparable'] else ''))
    print('  whole pools: generated median %.4f, corpus median %.4f, difference %+.4f'
          % (out['pool_medians']['generated'], out['pool_medians']['corpus'],
             -out['pool_medians']['difference']))
    for b in comp:
        print('  at matched size 10^%.1f-10^%.1f (%d generated, %d corpus): median %+.4f, '
              'p90 %+.4f, maximum %+.4f'
              % (b['band'], b['band'] + 0.5, b['n_gen'], b['n_cor'],
                 b['d_median'], b['d_p90'], b['d_max']))
    print('  only %.1f%% of the generated candidates lie in a comparable band'
          % (100 * out['generated_share_in_comparable']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
