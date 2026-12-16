#!/usr/bin/env python3
"""What the one-epoch score resolves: the funnel or the model.

The 19 pooled models of Table 21 come from four funnels, and expressing every
model as a difference to the in-batch reference it was trained beside is what
makes them comparable.  That correction removes the level of each batch; it
does not remove the possibility that the four batches differ in the quality of
the models they contain, and the score may be reading that difference rather
than ordering models within a batch.

The distinction matters because the loop never makes the between-batch
comparison.  Inside one cycle it scores candidates that came from the same
generator, the same adapter state and the same prompt pool, and it keeps the
best of them: the within-batch comparison is the only one it ever performs.
So the pooled agreement of Section 7.1 is an upper bound on the quantity the
loop actually depends on, and the two can be separated by splitting the 169
pairs into those inside one funnel and those across two.

The script reports, for the four funnels, the mean score and the mean
difference to the in-batch reference, the share of the variance of that
difference lying between funnels, and the agreement of the score with full
training within and across funnels with exact binomial tests.  It also reports
the Mann-Whitney comparison of the frozen-generator funnel against the rest,
which is where most of the between-funnel spread sits and which the design
cannot attribute, because funnel, selection protocol and run differ together.

Reads data/proxy_pooled.dat (shipped with the article).  Writes
analysis/results/s31_funnel_decomposition.json and data/funnel.dat.

Used in Section 7.1 (sec:funnel), its table, Fig. 17, the reporting checklist,
Appendix D and the threats section.
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import (wilson, binom_test, spearman, icc_oneway, kruskal,
                       mannwhitney, exact_ranksum, holm, perm_test_2sample)

NICE = {'frozen-generator_funnel': 'frozen generator',
        'one-epoch_funnel': 'one-epoch (Table S6)',
        'monitored-loop_funnel': 'monitored loop',
        'confirmatory_funnel': 'confirmatory'}


def run(results, data):
    with open(os.path.join(data, 'proxy_pooled.dat')) as fh:
        hdr = fh.readline().split()
        rows = [dict(zip(hdr, ln.split())) for ln in fh if ln.strip()]
    proxy = [float(r['proxy']) for r in rows]
    delta = [float(r['delta'].replace('+', '')) for r in rows]
    batch = [r['batch'] for r in rows]
    n = len(rows)

    pairs = [(i, j) for i, j in itertools.combinations(range(n), 2)
             if delta[i] != delta[j] and proxy[i] != proxy[j]]

    def agrees(i, j):
        return (proxy[i] - proxy[j]) * (delta[i] - delta[j]) > 0

    split = {}
    for name, sel in (('within', [p for p in pairs if batch[p[0]] == batch[p[1]]]),
                      ('between', [p for p in pairs if batch[p[0]] != batch[p[1]]]),
                      ('all', pairs)):
        a = sum(1 for i, j in sel if agrees(i, j))
        split[name] = dict(n=len(sel), agree=a, rate=a / len(sel),
                           wilson=wilson(a, len(sel)), p=binom_test(a, len(sel)))

    # the same split restricted to the band where the loop selects
    narrow = {}
    for name, sel in (('within', [p for p in pairs if batch[p[0]] == batch[p[1]]
                                  and abs(proxy[p[0]] - proxy[p[1]]) < 0.02]),
                      ('between', [p for p in pairs if batch[p[0]] != batch[p[1]]
                                   and abs(proxy[p[0]] - proxy[p[1]]) < 0.02])):
        a = sum(1 for i, j in sel if agrees(i, j))
        narrow[name] = dict(n=len(sel), agree=a, rate=a / len(sel),
                            wilson=wilson(a, len(sel)), p=binom_test(a, len(sel)))

    groups_d, groups_p = {}, {}
    for k in range(n):
        groups_d.setdefault(batch[k], []).append(delta[k])
        groups_p.setdefault(batch[k], []).append(proxy[k])
    funnels = []
    for b in groups_d:
        funnels.append(dict(funnel=b, label=NICE.get(b, b), n=len(groups_d[b]),
                            mean_proxy=sum(groups_p[b]) / len(groups_p[b]),
                            mean_delta=sum(groups_d[b]) / len(groups_d[b])))
    funnels.sort(key=lambda f: f['mean_proxy'])
    order_proxy = [f['funnel'] for f in funnels]
    order_delta = [f['funnel'] for f in sorted(funnels, key=lambda f: f['mean_delta'])]
    rho_funnel = spearman([f['mean_proxy'] for f in funnels],
                          [f['mean_delta'] for f in funnels])

    icc_d = icc_oneway(groups_d)
    icc_p = icc_oneway(groups_p)
    H, df, p_kw = kruskal(groups_d)

    frozen = [delta[k] for k in range(n) if 'frozen' in batch[k]]
    other = [delta[k] for k in range(n) if 'frozen' not in batch[k]]
    U, z, p_mw = mannwhitney(frozen, other)
    # Five values against fourteen is far outside the range in which the
    # normal approximation to the rank-sum statistic is reliable, so the exact
    # distribution is enumerated over all C(19, 5) = 11,628 rank assignments
    # and a permutation test on the difference of means is run alongside it.
    ex = exact_ranksum(frozen, other)
    _obs, p_perm, n_perm, perm_exact = perm_test_2sample(frozen, other,
                                                         one_sided='two')

    # The five pair-agreement tests above are one family reported together,
    # so each one carries a Holm-adjusted p as well as its raw one.
    fam = [('split', k) for k in ('within', 'between', 'all')] + \
          [('narrow', k) for k in ('within', 'between')]
    adj = holm([ (split if g == 'split' else narrow)[k]['p'] for g, k in fam ])
    for (g, k), a in zip(fam, adj):
        (split if g == 'split' else narrow)[k]['p_holm'] = a
    agreement_family = dict(size=len(fam),
                            members=['%s/%s' % (g, k) for g, k in fam],
                            p_raw=[(split if g == 'split' else narrow)[k]['p']
                                   for g, k in fam],
                            p_holm=adj)

    out = dict(n_models=n, n_funnels=len(funnels), funnels=funnels,
               agreement_family=agreement_family,
               order_by_proxy=order_proxy, order_by_delta=order_delta,
               orders_identical=order_proxy == order_delta,
               rho_funnel_means=rho_funnel,
               split=split, narrow=narrow,
               delta_between_share=icc_d['share_between'], delta_icc=icc_d['icc'],
               delta_sd_within=icc_d['sd_within'],
               proxy_between_share=icc_p['share_between'], proxy_icc=icc_p['icc'],
               kruskal=dict(H=H, df=df, p=p_kw),
               frozen_vs_rest=dict(n_frozen=len(frozen), n_other=len(other),
                                   median_frozen=sorted(frozen)[len(frozen) // 2],
                                   median_other=(sorted(other)[len(other) // 2 - 1]
                                                 + sorted(other)[len(other) // 2]) / 2,
                                   mean_frozen=sum(frozen) / len(frozen),
                                   mean_other=sum(other) / len(other),
                                   U=U, z=z, p=p_mw,
                                   p_exact=ex['p'], exact_draws=ex['draws'],
                                   exact=ex['exact'], p_perm_means=p_perm,
                                   perm_draws=n_perm, perm_exact=perm_exact))

    with open(os.path.join(results, 's31_funnel_decomposition.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'funnel.dat'), 'w') as fh:
        fh.write('funnel n mean_proxy mean_delta\n')
        for f in funnels:
            fh.write('%s %d %.5f %.5f\n' % (f['funnel'], f['n'], f['mean_proxy'], f['mean_delta']))
        fh.write('# split n agree rate lo hi\n')
        for k in ('within', 'between', 'all'):
            v = split[k]
            fh.write('# %s %d %d %.5f %.5f %.5f\n' % (k, v['n'], v['agree'], v['rate'],
                                                      v['wilson'][0], v['wilson'][1]))

    print('s31 what the one-epoch score resolves: the funnel or the model')
    print('  funnel                 n   mean score   mean delta to the in-batch reference')
    for f in funnels:
        print('  %-21s %2d   %.4f       %+.4f' % (f['label'], f['n'], f['mean_proxy'], f['mean_delta']))
    print('  the four funnels are ordered %s by the mean score and by the mean outcome '
          '(Spearman %+.3f)' % ('identically' if out['orders_identical'] else 'differently',
                                rho_funnel))
    print('  share of the variance of the outcome lying between funnels: %.1f%% (ICC %.3f); '
          'Kruskal-Wallis H = %.2f, %d df, p = %.4f'
          % (100 * icc_d['share_between'], icc_d['icc'], H, df, p_kw))
    print('  within-funnel SD of the outcome %.4f against a between-funnel range of %.4f'
          % (icc_d['sd_within'], funnels[-1]['mean_delta'] - funnels[0]['mean_delta']))
    print('  agreement of the score with full training:')
    for k, lab in (('within', 'pairs inside one funnel'), ('between', 'pairs across two funnels'),
                   ('all', 'all pairs')):
        v = split[k]
        print('    %-26s %3d/%3d = %.4f  95%% [%.3f, %.3f]  exact p vs 0.5 = %.4f'
              % (lab, v['agree'], v['n'], v['rate'], v['wilson'][0], v['wilson'][1], v['p']))
    print('  restricted to score gaps below 0.02 (the band the loop selects in):')
    for k, lab in (('within', 'inside one funnel'), ('between', 'across two funnels')):
        v = narrow[k]
        print('    %-26s %3d/%3d = %.4f  95%% [%.3f, %.3f]'
              % (lab, v['agree'], v['n'], v['rate'], v['wilson'][0], v['wilson'][1]))
    print('  the five pair-agreement tests are one family; Holm-adjusted p:')
    for m, pr, pa in zip(agreement_family['members'],
                         agreement_family['p_raw'],
                         agreement_family['p_holm']):
        print('    %-18s raw %.5f   Holm %.5f%s'
              % (m, pr, pa, '' if pa < 0.05 else '   (not significant)'))
    fr = out['frozen_vs_rest']
    print('  frozen-generator funnel against the other %d models: median %+.4f '
          'against %+.4f, rank-sum U = %.1f; exact p = %.4f over %d rank '
          'assignments (normal approximation %.4f), permutation on the means '
          'p = %.4f (confounded: funnel, protocol and run differ together)'
          % (fr['n_other'], fr['median_frozen'], fr['median_other'], fr['U'],
             fr['p_exact'], fr['exact_draws'], fr['p'], fr['p_perm_means']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
