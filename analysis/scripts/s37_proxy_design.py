#!/usr/bin/env python3
"""What a validation of a selection proxy can resolve.

Appendix D says what the audited design can detect about the loop.  The same
question can be asked of the validation that invalidates the proxy, and it has
to be, because the article's answer to RQ3 rests on 19 fully trained models and
a reader is entitled to know what 19 models can and cannot establish.

The operational statement about a proxy is its agreement with full training on
ordered pairs, so the design question is the smallest agreement a given number
of fully trained models separates from a coin toss.  For m models the pairs
number m(m-1)/2, and treating them as independent gives the optimistic bound;
pairs that share a model are not independent, so the honest bound is the one
that counts only the models, which the script reports beside it.  The two
bracket the truth.

The rows the article needs are: the six configurations of Table 4, which is
the size of a proxy validation as this literature usually reports one; the 19
pooled models; the 37 within-funnel pairs of Section 7.1, which are the
comparisons the loop actually makes; and the numbers of models that would be
needed to certify an agreement of 0.60 and of 0.55.

Reads nothing but the reports of s18 and s31.  Writes
analysis/results/s37_proxy_design.json and data/proxydesign.dat.

Used in Section 7.1 (sec:errbudget), Appendix D and the reporting checklist.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import binom_mde, wilson

MODELS = [6, 10, 19, 30, 50, 100]
TARGETS = [0.60, 0.55]


def _models_for(target, cap=4000):
    """smallest m whose m(m-1)/2 pairs, and whose m models, separate target"""
    pairs = None
    strict = None
    for m in range(4, cap):
        np_ = m * (m - 1) // 2
        if pairs is None and binom_mde(np_) <= target:
            pairs = m
        if strict is None and binom_mde(m) <= target:
            strict = m
        if pairs and strict:
            break
    return pairs, strict


def run(results, data):
    s18 = json.load(open(os.path.join(results, 's18_score_resolution.json')))
    s31 = json.load(open(os.path.join(results, 's31_funnel_decomposition.json')))
    rows = []
    for m in MODELS:
        np_ = m * (m - 1) // 2
        rows.append(dict(models=m, pairs=np_, mde_pairs=binom_mde(np_), mde_models=binom_mde(m)))
    obs = []
    for label, n, k in (('the 19 pooled models, all pairs', s18['n_pairs'], s18['all']['agree']),
                        ('pairs inside one funnel', s31['split']['within']['n'],
                         s31['split']['within']['agree']),
                        ('pairs across two funnels', s31['split']['between']['n'],
                         s31['split']['between']['agree'])):
        obs.append(dict(label=label, n=n, agree=k, rate=k / n, wilson=wilson(k, n),
                        mde=binom_mde(n)))
    needed = {}
    for t in TARGETS:
        p, s = _models_for(t)
        needed['%.2f' % t] = dict(target=t, models_if_pairs_independent=p,
                                  models_if_only_models_count=s,
                                  pairs_if_pairs_independent=p * (p - 1) // 2)

    out = dict(rows=rows, observed=obs, needed=needed,
               headline=dict(mde_19=binom_mde(s18['n_pairs']),
                             mde_within=binom_mde(s31['split']['within']['n']),
                             mde_6=binom_mde(15),
                             models_for_060=needed['0.60']['models_if_pairs_independent'],
                             models_for_060_strict=needed['0.60']['models_if_only_models_count']))

    with open(os.path.join(results, 's37_proxy_design.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'proxydesign.dat'), 'w') as fh:
        fh.write('models pairs mde_pairs mde_models\n')
        for r in rows:
            fh.write('%d %d %.4f %.4f\n' % (r['models'], r['pairs'], r['mde_pairs'],
                                            r['mde_models']))

    print('s37 what a validation of a selection proxy can resolve')
    print('  smallest pairwise agreement a validation separates from a coin toss '
          '(alpha 0.05 two-sided, power 0.8):')
    print('    models   pairs   pairs counted as independent   only the models counted')
    for r in rows:
        print('    %6d %7d                        %.3f                     %.3f'
              % (r['models'], r['pairs'], r['mde_pairs'], r['mde_models']))
    print('  the validations this article reports:')
    for o in obs:
        print('    %-34s %3d pairs, observed %.4f [%.3f, %.3f], resolves %.3f'
              % (o['label'], o['n'], o['rate'], o['wilson'][0], o['wilson'][1], o['mde']))
    for t in TARGETS:
        v = needed['%.2f' % t]
        print('  to certify an agreement of %.2f: %d models (%d pairs) if the pairs are counted as '
              'independent, %d if only the models are'
              % (t, v['models_if_pairs_independent'], v['pairs_if_pairs_independent'],
                 v['models_if_only_models_count']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
