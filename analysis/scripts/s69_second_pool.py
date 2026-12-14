#!/usr/bin/env python3
"""The counting route on a second pool, produced by an unrelated procedure.

Section~\\ref{sec:richness} reaches Term 4 by counting the architectures the
generator can produce rather than by extrapolating the shape of its largest
scores, and reports the counting route as both the tighter and the better
behaved of the two.  That comparison is made on one pool, so it is open to the
reading that the tail fit happens to fail on these 2,418 candidates.  The
article ships a second pool of the same quantity: the 3,630 models of the base
corpus, each with a parameter count and a one-epoch accuracy, produced by the
evolutionary search of the earlier work the corpus was curated from and not by
a language model at all.  Two pools of one-epoch accuracies over the same
architecture space, drawn by two unrelated procedures, are what a replication
of a *method* needs, and neither the richness, the accumulation curve, the
counted ceiling, the effective budget nor the out-of-sample test of the tail
fit has been computed on the second of them.

This script computes all five on both pools, with the same estimators and the
same settings, and reports them side by side.  Three things come out of the
comparison, and none of them is available from either pool alone.

**1. The two routes agree where the pool does not repeat itself, and disagree
where it does.**  The gap between the fitted endpoint and the counted ceiling
is not a constant property of the estimators: it is a function of how much of
the pool's tail rests on distinct keys.  The second pool therefore tests the
mechanism the article gives for the gap rather than only reproducing the
number.

**2. The tail fit's out-of-sample failure is graded, not binary.**  The same
half-split test --- fit the endpoint on half the keys, ask the other half's best
candidate to pass it --- is run on both pools, so the exceedance rate can be
read against the pool's coverage instead of against nothing.

**3. The largest purchasable row of this ledger is a property of the proposal
and not of the ledger.**  The de-duplication lever of
Section~\\ref{sec:effbudget} is priced on both pools at matched budgets.  A
language model asked for architectures repeats itself far more than the
evolutionary search does, so the row that is largest here is small there, which
is what makes it a finding about generators rather than a quirk of this one.

Nothing here is a claim about which search procedure is better: the two pools
differ in their generators, their size ranges and their selection histories,
and the comparison is of redundancy and of estimator behaviour, not of merit.
The size ranges in particular barely overlap, which is why no accuracy of one
pool is compared with an accuracy of the other --- Section~\\ref{sec:bandoos}
does that comparison, at matched size, and it is a different question.

Reads data/params_onepoch.dat and, where they are present, the reports of s39,
s62 and s63.  Writes analysis/results/s69_second_pool.json,
data/secondpool.dat and data/redundancy.dat.  Standard library only, and it
imports the estimator functions of s62 rather than reimplementing them, so the
two pools are measured by the same code.

Used in Section 10.5 (sec:secondpool), Section 6.5 (sec:effbudget),
Table "secondpool" and Figure "fig_secondpool".
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson                                      # noqa: E402

import importlib.util


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# the counting route's own estimators, imported rather than reimplemented
_s62 = _load('s62_pool_richness')

SEED = 20261212
# s62 runs the same half-split test on the generated pool from this seed, so
# using it here makes the generated column of every table identical to the one
# Section~\ref{sec:richness} already states rather than a second draw of it.
SEED_S62_SPLITS = 20261205 + 2
SPLITS = 2000
STRICT_DRAWS = 200           # random one-score-per-architecture readings, averaged
BUDGETS = [25, 125, 625, 1250, 2418, 3630]
CYCLE_N, RUN25_N, RUN50_N = 25, 625, 1250
ACC_DRAWS = [25, 125, 625, 1250, 2418, 3630, 12090, 24180, 120900]
K_HEAD = 200                 # the tail size s39 quotes, for a second reading


def read_pools(data):
    """(generated, corpus), each a list of (parameter count, one-epoch accuracy)."""
    gen, cor = [], []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) <= max(i_s, i_p, i_a):
                continue
            row = (int(float(f[i_p])), float(f[i_a]))
            (gen if f[i_s] == 'generated' else cor).append(row)
    return gen, cor


def by_key(pool):
    d = {}
    for p, a in pool:
        d.setdefault(p, []).append(a)
    return d


def endpoint_k(values, k):
    """The tail fit at a fixed head size, so both pools can be read at k = 200."""
    ys = sorted(values, reverse=True)
    if k >= len(ys) - 1:
        return float('nan')
    u = ys[k]
    gamma, alpha = _s62.gpd_pwm([v - u for v in ys[:k]])
    if gamma != gamma or gamma >= 0:
        return float('nan')
    return u - alpha / gamma


def tail_support(pool, k):
    """How many distinct keys the k largest scores of a pool rest on."""
    rows = sorted(pool, key=lambda r: r[1], reverse=True)[:k]
    cnt = {}
    for p, _ in rows:
        cnt[p] = cnt.get(p, 0) + 1
    return dict(k=k, distinct_keys=len(cnt), distinct_share=len(cnt) / k,
                largest_cluster=max(cnt.values()),
                largest_cluster_share=max(cnt.values()) / k)


def out_of_sample_endpoint(pool, splits=SPLITS, seed=SEED):
    """Fit the endpoint on half the keys; ask the other half's best to pass it."""
    bk = by_key(pool)
    keys = sorted(bk)
    rng = random.Random(seed)
    exceed = usable = 0
    margins = []
    for _ in range(splits):
        sh = keys[:]
        rng.shuffle(sh)
        half = set(sh[:len(sh) // 2])
        A = [a for p in half for a in bk[p]]
        B = [a for p in keys if p not in half for a in bk[p]]
        eA = _s62.endpoint_of(A)
        if eA != eA or not B:
            continue
        usable += 1
        mB = max(B)
        if mB > eA:
            exceed += 1
        margins.append(eA - mB)
    margins.sort()
    lo, hi = wilson(exceed, usable) if usable else (float('nan'),) * 2
    return dict(splits_usable=usable, exceeded=exceed,
                rate=exceed / usable if usable else float('nan'),
                rate_lo=lo, rate_hi=hi,
                margin_median=margins[len(margins) // 2] if margins else float('nan'))


def without_best_key(pool):
    """Both routes refitted with the pool's best architecture withheld."""
    bk = by_key(pool)
    keys = sorted(bk)
    best = max(pool, key=lambda r: r[1])[0]
    wo = [a for p in keys if p != best for a in bk[p]]
    e = _s62.endpoint_of(wo)
    cnt, f = _s62.spectrum([p for p, _ in pool if p != best])
    c1, _, _, _ = _s62.chao1(len(cnt), len(wo), f.get(1, 0), f.get(2, 0))
    merit = [max(bk[p]) for p in keys if p != best]
    return dict(fitted_endpoint=e, counted_ceiling=_s62.expected_max(merit, c1),
                richness=c1, pool_maximum=max(a for _, a in pool),
                fitted_bounds_maximum=bool(e == e and e > max(a for _, a in pool)))


def strict_ceiling(pool, richness, draws=STRICT_DRAWS, seed=SEED):
    """One score per architecture, averaged over which score is kept.

    The strict reading of an architecture's merit keeps one of the scores its
    candidates recorded rather than the best of them, and which one is kept is
    arbitrary, so a single draw of it is a seed and not a quantity.  Averaging
    the expected maximum over many draws removes that.
    """
    rng = random.Random(seed)
    tot = 0.0
    for _ in range(draws):
        tot += _s62.expected_max(_s62.per_architecture(pool, 'random', rng), richness)
    return tot / draws


def describe(pool, label, seed=SEED, split_seed=None):
    """Every quantity of the counting route, on one pool."""
    acc = [a for _, a in pool]
    keys = [p for p, _ in pool]
    cnt, f = _s62.spectrum(keys)
    n, S = len(pool), len(cnt)
    f1, f2 = f.get(1, 0), f.get(2, 0)
    cov, cov_se = _s62.good_turing_coverage(n, f1)
    c1, c1_sd, c1_lo, c1_hi = _s62.chao1(S, n, f1, f2)
    ace = _s62.ace(cnt, n, f)
    bk = by_key(pool)
    per_arch_best = [max(v) for v in bk.values()]

    # the accumulation curve and the budget at which the pool is exhausted
    acc_rows = []
    for m in ACC_DRAWS:
        d = (_s62.rarefaction(cnt, n, S, m) if m <= n
             else _s62.accumulation(n, S, f1, f2, m - n))
        acc_rows.append(dict(candidates=m, distinct=d,
                             share_of_reachable=d / c1 if c1 else float('nan')))
    sat = next((r for r in acc_rows if r['share_of_reachable'] >= 0.99), acc_rows[-1])

    # the effective budget, and what the repeats cost in accuracy
    eff_rows = []
    for m in BUDGETS:
        if m > n:
            continue
        ne = _s62.rarefaction(cnt, n, S, m)
        en, ee = _s62.expected_max(acc, m), _s62.expected_max(acc, ne)
        eff_rows.append(dict(nominal=m, effective=ne, ratio=ne / m,
                             e_max_nominal=en, e_max_effective=ee, cost=en - ee))

    # the two routes to the total
    ceil_best = _s62.expected_max(per_arch_best, c1)
    ceil_one = strict_ceiling(pool, c1, seed=seed + 1)
    fitted = _s62.endpoint_of(acc)
    fitted_200 = endpoint_k(acc, K_HEAD)

    return dict(
        label=label, n=n, distinct=S, distinct_share=S / n,
        candidates_per_key=n / S, f1=f1, f2=f2,
        coverage=cov, coverage_se=cov_se,
        chao1=c1, chao1_sd=c1_sd, chao1_lo=c1_lo, chao1_hi=c1_hi, ace=ace,
        observed_share_of_reachable=S / c1 if c1 else float('nan'),
        pool_maximum=max(acc),
        counted_ceiling_generous=ceil_best, counted_ceiling_strict=ceil_one,
        counted_ceiling_lo=_s62.expected_max(per_arch_best, c1_lo),
        counted_ceiling_hi=_s62.expected_max(per_arch_best, c1_hi),
        fitted_endpoint=fitted, fitted_endpoint_k200=fitted_200,
        fitted_minus_counted=fitted - ceil_best,
        tail_support=tail_support(pool, K_HEAD),
        accumulation=acc_rows,
        saturation=dict(candidates=sat['candidates'],
                        share_of_reachable=sat['share_of_reachable']),
        effective_budget=eff_rows,
        endpoint_out_of_sample=out_of_sample_endpoint(
            pool, seed=split_seed if split_seed is not None else seed),
        without_best_architecture=without_best_key(pool),
    )


def run(results='analysis/results', data='data'):
    gen, cor = read_pools(data)
    G = describe(gen, 'generated (language model)', seed=SEED,
                 split_seed=SEED_S62_SPLITS)
    C = describe(cor, 'corpus (evolutionary search)', seed=SEED + 100)

    # ---- the three comparisons the two pools together support --------------
    def at(pool_desc, m, field):
        row = next((r for r in pool_desc['effective_budget'] if r['nominal'] == m), None)
        return row[field] if row else float('nan')

    matched = []
    for m in (CYCLE_N, 125, RUN25_N, RUN50_N, 2418):
        matched.append(dict(
            budget=m,
            gen_effective=at(G, m, 'effective'), cor_effective=at(C, m, 'effective'),
            gen_ratio=at(G, m, 'ratio'), cor_ratio=at(C, m, 'ratio'),
            gen_cost=at(G, m, 'cost'), cor_cost=at(C, m, 'cost'),
            cost_factor=(at(G, m, 'cost') / at(C, m, 'cost')
                         if at(C, m, 'cost') > 0 else float('inf'))))

    redundancy = dict(
        coverage=dict(generated=G['coverage'], corpus=C['coverage'],
                      difference=G['coverage'] - C['coverage']),
        distinct_share=dict(generated=G['distinct_share'], corpus=C['distinct_share'],
                            factor=C['distinct_share'] / G['distinct_share']),
        candidates_per_key=dict(generated=G['candidates_per_key'],
                                corpus=C['candidates_per_key'],
                                factor=G['candidates_per_key'] / C['candidates_per_key']),
        reachable=dict(generated=G['chao1'], corpus=C['chao1'],
                       factor=C['chao1'] / G['chao1']),
        effective_budget=matched,
        dedup_lever_run25=dict(generated=at(G, RUN25_N, 'cost'),
                               corpus=at(C, RUN25_N, 'cost'),
                               factor=(at(G, RUN25_N, 'cost') / at(C, RUN25_N, 'cost')
                                       if at(C, RUN25_N, 'cost') > 0 else float('inf'))),
    )

    two_routes = dict(
        generated=dict(fitted=G['fitted_endpoint'], counted=G['counted_ceiling_generous'],
                       gap=G['fitted_minus_counted'],
                       tail_distinct_share=G['tail_support']['distinct_share'],
                       exceedance=G['endpoint_out_of_sample']['rate'],
                       fitted_bounds_maximum_without_best=
                       G['without_best_architecture']['fitted_bounds_maximum']),
        corpus=dict(fitted=C['fitted_endpoint'], counted=C['counted_ceiling_generous'],
                    gap=C['fitted_minus_counted'],
                    tail_distinct_share=C['tail_support']['distinct_share'],
                    exceedance=C['endpoint_out_of_sample']['rate'],
                    fitted_bounds_maximum_without_best=
                    C['without_best_architecture']['fitted_bounds_maximum']),
    )
    two_routes['gap_factor'] = (G['fitted_minus_counted'] / C['fitted_minus_counted']
                                if C['fitted_minus_counted'] else float('inf'))
    two_routes['reading'] = (
        'the two routes to Term 4 differ by %.4f on the pool whose tail rests on '
        '%.0f%% distinct keys and by %.4f on the pool whose tail rests on %.0f%%, '
        'so the gap tracks the redundancy of the tail rather than the estimators'
        % (G['fitted_minus_counted'], 100 * G['tail_support']['distinct_share'],
           C['fitted_minus_counted'], 100 * C['tail_support']['distinct_share']))

    # ---- what the article's own reports say, for continuity ---------------
    prior = {}
    for name, key in (('s39_sampling_ceiling.json', 's39'),
                      ('s62_pool_richness.json', 's62'),
                      ('s63_effective_budget.json', 's63')):
        p = os.path.join(results, name)
        if os.path.exists(p):
            with open(p) as fh:
                prior[key] = json.load(fh)
    continuity = {}
    if 's62' in prior:
        h = prior['s62']['headline']
        continuity['s62_chao1'] = h.get('richness')
        continuity['s62_counted_ceiling'] = h.get('reachable_ceiling_generous')
        continuity['agrees_with_s62'] = bool(
            abs(G['chao1'] - prior['s62']['richness']['chao1']) < 1.0)
    if 's39' in prior:
        continuity['s39_endpoint_k200'] = prior['s39']['headline']['endpoint']
        continuity['s39_corpus_endpoint'] = prior['s39']['corpus']['endpoint']
    if 's63' in prior:
        continuity['s63_dedup_gain_run25'] = prior['s63']['headline']['dedup_gain']

    out = dict(seed=SEED, splits=SPLITS, k_head=K_HEAD,
               pools=dict(generated=G, corpus=C),
               redundancy=redundancy, two_routes=two_routes,
               continuity=continuity,
               headline=dict(
                   gen_coverage=G['coverage'], cor_coverage=C['coverage'],
                   gen_distinct_share=G['distinct_share'],
                   cor_distinct_share=C['distinct_share'],
                   distinct_share_factor=redundancy['distinct_share']['factor'],
                   gen_reachable=G['chao1'], cor_reachable=C['chao1'],
                   reachable_factor=redundancy['reachable']['factor'],
                   gen_effective_625=at(G, RUN25_N, 'effective'),
                   cor_effective_625=at(C, RUN25_N, 'effective'),
                   gen_dedup_625=at(G, RUN25_N, 'cost'),
                   cor_dedup_625=at(C, RUN25_N, 'cost'),
                   dedup_factor=redundancy['dedup_lever_run25']['factor'],
                   gen_gap=G['fitted_minus_counted'], cor_gap=C['fitted_minus_counted'],
                   gap_factor=two_routes['gap_factor'],
                   gen_exceedance=G['endpoint_out_of_sample']['rate'],
                   cor_exceedance=C['endpoint_out_of_sample']['rate'],
                   gen_tail_distinct_share=G['tail_support']['distinct_share'],
                   cor_tail_distinct_share=C['tail_support']['distinct_share'],
               ))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's69_second_pool.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'secondpool.dat'), 'w') as fh:
        fh.write('quantity generated corpus\n')
        fh.write('candidates %d %d\n' % (G['n'], C['n']))
        fh.write('distinct_keys %d %d\n' % (G['distinct'], C['distinct']))
        fh.write('distinct_share %.4f %.4f\n' % (G['distinct_share'], C['distinct_share']))
        fh.write('coverage %.4f %.4f\n' % (G['coverage'], C['coverage']))
        fh.write('reachable %.1f %.1f\n' % (G['chao1'], C['chao1']))
        fh.write('observed_share %.4f %.4f\n'
                 % (G['observed_share_of_reachable'], C['observed_share_of_reachable']))
        fh.write('pool_maximum %.4f %.4f\n' % (G['pool_maximum'], C['pool_maximum']))
        fh.write('counted_ceiling %.4f %.4f\n'
                 % (G['counted_ceiling_generous'], C['counted_ceiling_generous']))
        fh.write('fitted_endpoint %.4f %.4f\n' % (G['fitted_endpoint'], C['fitted_endpoint']))
        fh.write('gap %.4f %.4f\n' % (G['fitted_minus_counted'], C['fitted_minus_counted']))
        fh.write('tail_distinct_share %.4f %.4f\n'
                 % (G['tail_support']['distinct_share'], C['tail_support']['distinct_share']))
        fh.write('exceedance %.4f %.4f\n'
                 % (G['endpoint_out_of_sample']['rate'], C['endpoint_out_of_sample']['rate']))
        fh.write('effective_625 %.1f %.1f\n'
                 % (at(G, RUN25_N, 'effective'), at(C, RUN25_N, 'effective')))
        fh.write('dedup_625 %.5f %.5f\n' % (at(G, RUN25_N, 'cost'), at(C, RUN25_N, 'cost')))

    with open(os.path.join(data, 'redundancy.dat'), 'w') as fh:
        fh.write('candidates gen_distinct gen_share cor_distinct cor_share\n')
        for rg, rc in zip(G['accumulation'], C['accumulation']):
            fh.write('%d %.1f %.4f %.1f %.4f\n'
                     % (rg['candidates'], rg['distinct'], rg['share_of_reachable'],
                        rc['distinct'], rc['share_of_reachable']))

    print('s69 the counting route on a second pool')
    for d in (G, C):
        print('  %s: %d candidates, %d distinct keys (%.1f%%), %.2f candidates per key'
              % (d['label'], d['n'], d['distinct'], 100 * d['distinct_share'],
                 d['candidates_per_key']))
        print('     Good-Turing coverage %.4f; Chao1 richness %.0f (95%% %.0f to %.0f), '
              '%.1f%% of it drawn'
              % (d['coverage'], d['chao1'], d['chao1_lo'], d['chao1_hi'],
                 100 * d['observed_share_of_reachable']))
        print('     counted ceiling %.4f (strict %.4f) against a fitted endpoint of %.4f: '
              'a gap of %+.4f'
              % (d['counted_ceiling_generous'], d['counted_ceiling_strict'],
                 d['fitted_endpoint'], d['fitted_minus_counted']))
        o = d['endpoint_out_of_sample']
        print('     the %d largest scores rest on %d distinct keys (%.0f%%); the endpoint '
              'is passed out of sample in %.1f%% of splits (%.1f to %.1f%%)'
              % (d['tail_support']['k'], d['tail_support']['distinct_keys'],
                 100 * d['tail_support']['distinct_share'],
                 100 * o['rate'], 100 * o['rate_lo'], 100 * o['rate_hi']))
        w = d['without_best_architecture']
        print('     without the best architecture the fit returns %.4f against a maximum '
              'of %.4f, which it does %sbound; the count returns %.4f'
              % (w['fitted_endpoint'], w['pool_maximum'],
                 '' if w['fitted_bounds_maximum'] else 'not ', w['counted_ceiling']))
        e = next(r for r in d['effective_budget'] if r['nominal'] == RUN25_N)
        print('     a budget of %d candidates reaches %.1f distinct architectures (%.1f%%); '
              'the repeats cost %+.5f of accuracy'
              % (RUN25_N, e['effective'], 100 * e['ratio'], e['cost']))
    r = redundancy
    print('  the comparison: the language model draws %.2f candidates per architecture '
          'against the evolutionary search\'s %.2f, a factor of %.2f'
          % (r['candidates_per_key']['generated'], r['candidates_per_key']['corpus'],
             r['candidates_per_key']['factor']))
    print('    so the de-duplication lever is worth %+.5f at %d candidates on the first '
          'pool and %+.5f on the second, a factor of %.1f'
          % (r['dedup_lever_run25']['generated'], RUN25_N,
             r['dedup_lever_run25']['corpus'], r['dedup_lever_run25']['factor']))
    print('  %s' % two_routes['reading'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
