#!/usr/bin/env python3
"""Every effect in the article in one currency: extra candidates sampled.

The results of the article are a trend that is not there, a yield that moves, a
stopping rule that costs something and a design that resolves something, and
they are reported in four different units.  A practitioner deciding whether to
build such a loop needs them in one.  Appendix E already supplies the exchange
rate: taking the valid candidates of each audited run in generation order and
averaging the best-so-far accuracy gives a logarithmic budget curve, so an
accuracy change of d is worth a budget factor of exp(d / b) and a budget factor
of f is worth b * ln f of accuracy.

With that rate, the one thing the fine-tuning demonstrably does -- make more of
the generated code run, 52.2% valid against 34.7% in the frozen-generator
control of Section 5.5 -- is an effective budget multiplier, and its accuracy
equivalent can be put next to what the design can resolve and next to what the
closest prior work reports.  That equivalent is a model-based upper bound and
not a measurement: it holds only if the extra valid candidates are drawn from
the same accuracy distribution as the ones the frozen generator already
produced, which Section 6.6 and the frozen control itself put in doubt, so the
article reports the directly measured best-accuracy difference first and this
conversion as the bound.  The same conversion prices the stopping rules of
Section 6.4, the yield hump of Section 6.6 and the design choices of
Appendix D.

The curve flattens below the fit beyond about 150 candidates (Appendix E), so
every conversion above that range is an upper bound on what the budget buys,
which makes the readings conservative in the direction that matters: they
overstate, not understate, what sampling more would achieve.

Reads only data/budget.dat, data/yieldhump.dat, data/errorpooled.dat,
data/designpower.dat and data/recstop.dat (shipped with the article or written
by s25).  Writes analysis/results/s26_budget_currency.json.

Used in Sections 2 and 6.1 of the article; Sections S15.1 and S15.2 of the
supplement.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The gain the closest prior work reports, derived here from the only figures
# that work states and that Section 2 of the article quotes: a mean first-epoch
# validation accuracy of 28.1% in cycle 1 against 51.0% in cycle 18 (Khalid et
# al., 2026), i.e. +0.229 over 17 cycles.  It is defined once, from those two
# numbers, so that every ratio the article forms against it -- "a fifth of",
# "a twentieth of" -- follows from the quoted source rather than from a
# separate constant.
PRIOR_FROM = 0.281
PRIOR_TO = 0.510
PRIOR_CYCLES = 17
PRIOR_GAIN = PRIOR_TO - PRIOR_FROM

# What the frozen-generator control measured directly, from Section 5.5.  These
# figures come from the stage-1 per-candidate records rather than from the .dat
# files shipped here, so they are stated as inputs: the per-cycle difference in
# best accuracy between the fine-tuned replicates and the frozen run of the same
# generator, with its 95% interval, and the best model each side found over the
# whole run.  The Mistral frozen run accepted a candidate with an accuracy of
# 662.29% (Appendix B), so its accuracy values are not used anywhere.
DIRECT = {
    'qwen': dict(per_cycle_diff=0.0010, ci=(-0.012, 0.014),
                 best_frozen=0.6779, best_finetuned=(0.6681, 0.6839)),
    'deepseek': dict(per_cycle_diff=-0.0276, ci=(-0.062, 0.007),
                     best_frozen=0.6795, best_finetuned=(0.6601, 0.6717)),
}


def _read(path):
    with open(path) as fh:
        hdr = fh.readline().split()
        return hdr, [ln.split() for ln in fh if ln.strip()]


def run(results, data):
    hdr, rows = _read(os.path.join(data, 'budget.dat'))
    n = [int(r[hdr.index('n')]) for r in rows]
    obs = [float(r[hdr.index('mean_best')]) for r in rows]
    fit = [float(r[hdr.index('fit')]) for r in rows]

    # recover the logarithmic fit of Appendix E from its own tabulated values
    x = [math.log(v) for v in n]
    k = len(x)
    sx, sy = sum(x), sum(fit)
    sxx = sum(v * v for v in x)
    sxy = sum(v * y for v, y in zip(x, fit))
    b = (k * sxy - sx * sy) / (k * sxx - sx * sx)
    a = (sy - b * sx) / k
    # R^2 of the fit against the observed curve
    ybar = sum(obs) / len(obs)
    ss_res = sum((o - (a + b * math.log(v))) ** 2 for v, o in zip(n, obs))
    ss_tot = sum((o - ybar) ** 2 for o in obs)
    r2 = 1 - ss_res / ss_tot

    def acc_of_factor(f):
        return b * math.log(f)

    def factor_of_acc(d):
        return math.exp(d / b)

    hdr2, rows2 = _read(os.path.join(data, 'errorpooled.dat'))
    valid = next(r for r in rows2 if r[0] == 'valid')
    v_ft = float(valid[hdr2.index('ft')])
    v_fz = float(valid[hdr2.index('fz')])

    hdr3, rows3 = _read(os.path.join(data, 'yieldhump.dat'))
    gross = [float(r[hdr3.index('gross')]) for r in rows3]
    blocks = [r[0] for r in rows3]

    hdr4, rows4 = _read(os.path.join(data, 'designpower.dat'))
    design = [dict(runs=int(r[hdr4.index('runs')]), cycles=int(r[hdr4.index('cycles')]),
                   mde=float(r[hdr4.index('mde')])) for r in rows4]

    hdr5, rows5 = _read(os.path.join(data, 'recstop.dat'))
    recstop = [dict(k=int(r[0]), forgone=float(r[1]), saved=float(r[4])) for r in rows5]

    conv = dict(
        fine_tuning_yield=dict(
            from_=v_fz, to=v_ft, factor=v_ft / v_fz,
            accuracy_equivalent=acc_of_factor(v_ft / v_fz)),
        yield_hump=dict(
            from_=gross[0], to=max(gross), factor=max(gross) / gross[0],
            accuracy_equivalent=acc_of_factor(max(gross) / gross[0]),
            peak_block=blocks[gross.index(max(gross))]),
        yield_hump_fall=dict(
            from_=max(gross), to=gross[-1], factor=gross[-1] / max(gross),
            accuracy_equivalent=acc_of_factor(gross[-1] / max(gross))),
        doubling=acc_of_factor(2.0),
        tenfold=acc_of_factor(10.0),
    )
    prices = dict(
        stop_rule_hp=dict(accuracy=0.0055, factor=factor_of_acc(0.0055)),
        design_mde=[dict(runs=d['runs'], cycles=d['cycles'], mde=d['mde'],
                         factor=factor_of_acc(d['mde'])) for d in design],
        prior_claim=dict(accuracy=PRIOR_GAIN, factor=factor_of_acc(PRIOR_GAIN),
                         from_=PRIOR_FROM, to=PRIOR_TO, cycles=PRIOR_CYCLES),
        record_patience=[dict(k=r['k'], forgone=r['forgone'],
                              factor=factor_of_acc(r['forgone']) if r['forgone'] > 0 else 1.0,
                              saved_share=r['saved']) for r in recstop],
    )

    # ---- the direct measurement, against the modelled one ----------------
    # The accuracy equivalent above converts a yield difference through the
    # budget curve, which assumes the extra valid candidates are drawn from the
    # accuracy distribution the frozen generator already produced.  Two results
    # of the article say they are not: the runs whose yield rises are the runs
    # whose mean candidate accuracy falls (s13), and the loop's candidates are
    # less accurate than the models they were derived from (Section 7.7).  The
    # frozen control measured the thing itself, so the two are put side by side
    # and the conversion is reported as the upper bound it is.
    direct = dict(per_generator={}, note=(
        'the conversion is an upper bound on what the fine-tuning buys in best '
        'accuracy; the frozen-generator control measured that quantity directly '
        'and found no advantage in either generator that could be compared'))
    for g, d in DIRECT.items():
        lo, hi = d['best_finetuned']
        direct['per_generator'][g] = dict(
            per_cycle_diff=d['per_cycle_diff'], ci=list(d['ci']),
            interval_contains_zero=d['ci'][0] <= 0.0 <= d['ci'][1],
            best_frozen=d['best_frozen'], best_finetuned_lo=lo,
            best_finetuned_hi=hi,
            frozen_at_least_as_good=d['best_frozen'] >= lo,
            frozen_above_all_finetuned=d['best_frozen'] > hi)
    PG = direct['per_generator']
    direct['generators_compared'] = len(PG)
    direct['intervals_containing_zero'] = sum(
        1 for v in PG.values() if v['interval_contains_zero'])
    direct['generators_where_frozen_at_least_as_good'] = sum(
        1 for v in PG.values() if v['frozen_at_least_as_good'])
    direct['generators_where_frozen_beats_all'] = sum(
        1 for v in PG.values() if v['frozen_above_all_finetuned'])
    direct['best_per_cycle_diff'] = max(v['per_cycle_diff'] for v in PG.values())

    # how large a budget the equivalent of the fine-tuning gain would need
    ft_equiv = conv['fine_tuning_yield']['accuracy_equivalent']
    direct['modelled_equivalent'] = ft_equiv
    direct['modelled_exceeds_every_direct_estimate'] = all(
        ft_equiv > v['per_cycle_diff'] for v in PG.values())
    out = dict(fit=dict(a=a, b=b, r2=r2, n_max=max(n)),
               conversions=conv, prices=prices, direct=direct,
               fine_tuning_vs_design=dict(
                   accuracy_equivalent=ft_equiv,
                   smallest_resolvable=min(d['mde'] for d in design),
                   ratio=min(d['mde'] for d in design) / ft_equiv),
               fine_tuning_vs_prior=dict(ratio=PRIOR_GAIN / ft_equiv,
                                         prior_gain=PRIOR_GAIN))

    with open(os.path.join(results, 's26_budget_currency.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    print('s26 one currency: candidates sampled')
    print('  budget curve  acc = %.4f + %.5f ln n  (n <= %d, R2 against the observed curve %.2f)'
          % (a, b, max(n), r2))
    print('  a doubling of the budget buys %+.4f accuracy; tenfold %+.4f'
          % (conv['doubling'], conv['tenfold']))
    c = conv['fine_tuning_yield']
    print('  fine-tuning vs the frozen generator: valid %.1f%% -> %.1f%%, a budget factor of '
          '%.3f, worth %+.4f accuracy -- an upper bound, because the conversion assumes the '
          'extra candidates are no worse'
          % (100 * c['from_'], 100 * c['to'], c['factor'], c['accuracy_equivalent']))
    print('  what the control measured directly, in the same quantity:')
    for g, v in direct['per_generator'].items():
        print('     %-9s per-cycle best accuracy %+.4f (95%% %+.3f to %+.3f); best model over the '
              'run %.4f frozen against %.4f to %.4f fine-tuned'
              % (g, v['per_cycle_diff'], v['ci'][0], v['ci'][1], v['best_frozen'],
                 v['best_finetuned_lo'], v['best_finetuned_hi']))
    print('     %d of %d intervals contain zero, the frozen run matched or beat the fine-tuned '
          'replicates in %d of %d generators, and the modelled %+.4f is above every direct '
          'estimate: %s'
          % (direct['intervals_containing_zero'], direct['generators_compared'],
             direct['generators_where_frozen_at_least_as_good'],
             direct['generators_compared'], ft_equiv,
             direct['modelled_exceeds_every_direct_estimate']))
    print('     the smallest difference any design in Table 27 resolves is %.4f, '
          '%.1f times that' % (out['fine_tuning_vs_design']['smallest_resolvable'],
                               out['fine_tuning_vs_design']['ratio']))
    print('     the gain the closest prior work reports is %+.3f (%.1f%% -> %.1f%% over %d '
          'cycles), %.0f times that'
          % (PRIOR_GAIN, 100 * PRIOR_FROM, 100 * PRIOR_TO, PRIOR_CYCLES,
             out['fine_tuning_vs_prior']['ratio']))
    h = conv['yield_hump']
    print('  the rise of the yield hump (%s): %.1f%% -> %.1f%%, factor %.3f, worth %+.4f accuracy'
          % (h['peak_block'], 100 * h['from_'], 100 * h['to'], h['factor'],
             h['accuracy_equivalent']))
    print('  prices of the stopping rules and designs:')
    print('     the H/P rule costs %.4f accuracy = a budget factor of %.2f'
          % (prices['stop_rule_hp']['accuracy'], prices['stop_rule_hp']['factor']))
    for r in prices['record_patience']:
        print('     record patience k=%2d costs %.4f = factor %.2f, saves %.0f%% of the candidates'
              % (r['k'], r['forgone'], r['factor'], 100 * r['saved_share']))
    for d in prices['design_mde']:
        print('     %2d runs x %2d cycles resolve %.4f = a budget factor of %.2f'
              % (d['runs'], d['cycles'], d['mde'], d['factor']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
