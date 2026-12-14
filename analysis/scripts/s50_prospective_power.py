#!/usr/bin/env python3
"""A powered protocol for the experiments this article cannot run.

Every audit ends with a list of what it could not settle, and such a list is
worth very little without the size of the experiment that would settle it.  The
measurements here fix those sizes: the variance components of s20 fix how many
runs a per-cycle contrast needs, the conditional hit rates of s34 with their
architecture-level design effect fix how many candidates a prospective size
restriction needs, the cluster bootstrap of s39 fixes how many distinct
architectures a second pool needs, s37 fixes how many fully trained models a
proxy validation needs, and the between-run spread of the turn fixes what no
number of runs can do.

So this script states, for each open question, the design that resolves it, the
cost in candidate evaluations, the unit the test treats as independent and the
family it would belong to -- a pre-registration in the sense of Table 1,
written before the data exist rather than after.  Four of the entries are
powered by effects the article measures; the fifth asks for a precision rather
than an effect; the sixth is the one that cannot be bought with runs at all.

Nothing here is a new result about the loop.  It is the design table a reader
needs in order to disagree with this article at a known cost, and the cheapest
entry -- the prospective test of the size prior, about one run of the audited
pipeline -- is the experiment the measurements point to most directly.

Reads the reports of s20, s26, s34, s36, s37, s39, s41, s42, s46, s47 and s48.
Writes analysis/results/s50_prospective_power.json and data/prospective.dat.

Used in Appendix F (app:prospective), its table, the discussion and the
conclusion.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import mean_sd

ZA = 1.959963985           # two-sided alpha = 0.05
ZB = 0.8416212336          # 80% power
PER_CYCLE = 25             # candidates generated per cycle


def _runs_needed(var_between, var_cycle, cycles, target):
    """runs for 80% power at alpha = 0.05 on a per-cycle contrast of the size
    the article measures, from the variance components of s20"""
    se1 = math.sqrt(var_between + var_cycle / float(cycles))
    return ((ZA + ZB) * se1 / target) ** 2


def _two_prop_n(p1, p2):
    """candidates per arm for 80% power at alpha = 0.05"""
    pb = (p1 + p2) / 2.0
    a = ZA * math.sqrt(2 * pb * (1 - pb))
    b = ZB * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return ((a + b) / (p1 - p2)) ** 2


def _tq(df):
    tq = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
          8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131,
          20: 2.086, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}
    if df in tq:
        return tq[df]
    ks = sorted(tq)
    if df < ks[0]:
        return tq[ks[0]]
    if df > ks[-1]:
        return ZA
    lo = max(k for k in ks if k <= df)
    hi = min(k for k in ks if k >= df)
    w = (df - lo) / float(hi - lo)
    return tq[lo] * (1 - w) + tq[hi] * w


def run(results, data):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s20, s26, s34 = L('s20_design_power.json'), L('s26_budget_currency.json'), L('s34_size_budget.json')
    s36, s37 = L('s36_turn_validation.json'), L('s37_proxy_design.json')
    s39, s41 = L('s39_sampling_ceiling.json'), L('s41_run_prediction.json')
    s42, s46 = L('s42_throughput_bestofn.json'), L('s46_corpus_determinants.json')
    s47, s48 = L('s47_allocation.json'), L('s48_yardstick_breakdown.json')

    best = s20['metrics']['best']
    var_between = best['var_generator'] + best['var_arm']
    var_cycle = best['var_cycle']
    entries = []

    # ---- 1. the direct test of what the fine-tuning buys ------------------
    for label, target, src in (
            ('the throughput yardstick, measured directly',
             s42['frozen_pooled']['gain_os'], 's42'),
            ('the throughput prediction for the competence phase',
             s42['order_statistics']['gain_rise'], 's42'),
            ('the step between cycle blocks 1-3 and 4-6',
             s42['competence_phase']['step_1_3_to_4_6'], 's42')):
        for cycles in (25, 50):
            r = _runs_needed(var_between, var_cycle, cycles, target)
            entries.append(dict(
                question=label, kind='runs', effect=target, source=src,
                cycles=cycles, runs=math.ceil(r), runs_exact=r,
                candidates=math.ceil(r) * cycles * PER_CYCLE,
                unit='the run, because the cycle index is shared',
                family='confirmatory, one per contrast',
                outcome='the per-cycle best accuracy, frozen against fine-tuned',
                audited_design_runs=6,
                factor_over_audited=r / 6.0))

    # ---- 2. the prospective test of the size prior ------------------------
    hq = s34['headline']
    band = hq['best_band']
    # the unconstrained rate is 1 - the quantile the hit is defined by, which
    # is 5% by construction over the pool s34 reads
    pool_rate = 1.0 - s34['headline_quantile']
    p_band = band['rate']
    n_cand = _two_prop_n(p_band, pool_rate)
    # the architecture-level design effect: the ratio of the squared widths of
    # the cluster bootstrap and the Wilson interval of the same rate (s34)
    rows = s34['headline'].get('restrictions') or []
    deff = None
    for r in rows:
        if r.get('label') == '10^6-10^7' and r.get('cluster_ci') and r.get('wilson'):
            w_cl = r['cluster_ci'][1] - r['cluster_ci'][0]
            w_wi = r['wilson'][1] - r['wilson'][0]
            deff = (w_cl / w_wi) ** 2
            break
    deff = deff or 1.0
    entries.append(dict(
        question='the size prior, tested prospectively',
        kind='candidates', effect=p_band - pool_rate, source='s34',
        rate_in_band=p_band, rate_unconstrained=pool_rate,
        candidates_if_independent=math.ceil(n_cand),
        design_effect=deff,
        candidates=math.ceil(n_cand * deff),
        cycles=math.ceil(n_cand * deff / PER_CYCLE),
        runs=max(1, math.ceil(n_cand * deff / (PER_CYCLE * 25))),
        unit='the distinct architecture, because the generator writes several '
             'candidates per parameter count',
        family='confirmatory, the cheapest entry in this table',
        outcome='the share of a constrained run\'s candidates reaching the '
                'pool\'s 95th percentile'))

    # ---- 3. a second pool, to separate a raised ceiling from a raised rate -
    cb = s39['cluster_bootstrap']
    width = cb['endpoint_hi'] - cb['endpoint_lo']
    per_cluster = s47['pool']['n'] / float(cb['n_clusters'])
    ceiling = dict(question='a raised ceiling against a raised rate',
                   kind='architectures', source='s39',
                   clusters_now=cb['n_clusters'], width_now=width,
                   targets=[])
    for target in (0.05, 0.02):
        need = cb['n_clusters'] * (width / target) ** 2
        ceiling['targets'].append(dict(
            target_width=target, architectures=math.ceil(need),
            candidates=math.ceil(need * per_cluster),
            factor_over_pool=need * per_cluster / s47['pool']['n']))
    ceiling.update(
        unit='the distinct architecture, as in the cluster bootstrap of s39',
        family='confirmatory',
        outcome='the fitted upper endpoint of the constrained pool against the '
                'unconstrained one',
        candidates=ceiling['targets'][0]['candidates'],
        architectures=ceiling['targets'][0]['architectures'])
    entries.append(ceiling)

    # ---- 4. a proxy validated within a batch ------------------------------
    need = s37['needed']
    entries.append(dict(
        question='a proxy validated within a batch, on enough models to '
                 'resolve what it claims',
        kind='models', source='s37',
        models_if_pairs_independent=need['0.60']['models_if_pairs_independent'],
        models_if_only_models_count=need['0.60']['models_if_only_models_count'],
        models=need['0.60']['models_if_only_models_count'],
        models_055=need['0.55']['models_if_only_models_count'],
        observed_within=s37['headline']['mde_within'],
        unit='the model, because a pair shares both of its models',
        family='confirmatory',
        outcome='the pairwise agreement of the proxy with full training inside '
                'one batch, against a coin toss',
        cost_note='full training, not a one-epoch score, so this is the most '
                  'expensive entry per unit'))

    # ---- 5. what no number of runs can do: the turn location --------------
    minima = s36['original']['minima']
    m0, s0 = mean_sd(minima)
    sweep = []
    for k in (6, 12, 25, 50, 100, 1000):
        half = _tq(k - 1) * s0 * math.sqrt(1 + 1.0 / k)
        sweep.append(dict(runs=k, width=2 * half))
    floor = 2 * ZA * s0
    needed_sd = 10.0 / (2 * ZA)
    entries.append(dict(
        question='a prediction interval for the turn narrow enough to act on',
        kind='floor', source='s36, s41',
        sd_between_runs=s0, mean=m0,
        sweep=sweep, floor_width=floor,
        target_width=10.0, sd_needed=needed_sd,
        sd_reduction=s0 / needed_sd,
        runs=None, candidates=None,
        unit='the run', family='confirmatory',
        outcome='the width of the 95% prediction interval for the cycle of the '
                'held-out minimum',
        reading='the width converges to 2 z sigma = %.1f cycles, so no number '
                'of runs of this design reaches 10 cycles; the between-run '
                'spread would have to fall by a factor of %.1f, which is a '
                'different pipeline or a covariate, not more runs'
                % (floor, s0 / needed_sd)))

    # ---- 6. the two entries the shipped data cannot power ------------------
    unpowered = [
        dict(question='a second dataset and a second loop family',
             why='no estimate of the between-task spread exists here, so the '
                 'design cannot be sized from this article; one further task '
                 'gives the first degree of freedom'),
        dict(question='a loop whose own data is not diluted',
             why='the intervention changes the training distribution, and the '
                 'effect it would have on the held-out trajectory has no '
                 'measured scale here; the dilution ratio of %.1f:1 in rows '
                 'and %.1f:1 in distinct programs (s46) is what it would move'
                 % (s46['headline']['mean_ratio_rows'],
                    s46['headline']['mean_ratio_programs'])),
        dict(question='the displacement the frozen control\'s point estimate '
                      'implies (s48)',
             why='this one needs no new run at all: the frozen control\'s '
                 'per-candidate scores are in the supplementary archive, and '
                 'the comparison is one histogram against another, with %.4f '
                 'as the value to look for'
                 % s48['headline']['delta_deepseek'])]

    cheapest = min((e for e in entries if e.get('candidates')),
                   key=lambda e: e['candidates'])
    out = dict(variance_components=dict(var_between=var_between,
                                        var_cycle=var_cycle,
                                        source='s20, per-cycle best accuracy'),
               power=dict(alpha=0.05, power=0.80, two_sided=True),
               entries=entries, unpowered=unpowered,
               cheapest=dict(question=cheapest['question'],
                             candidates=cheapest['candidates']),
               headline=dict(
                   runs_for_yardstick=[e['runs'] for e in entries
                                       if e['question'].startswith('the throughput yardstick')
                                       and e['cycles'] == 25][0],
                   runs_for_throughput_prediction=[e['runs'] for e in entries
                                                   if e['question'].startswith('the throughput prediction')
                                                   and e['cycles'] == 25][0],
                   runs_for_step=[e['runs'] for e in entries
                                  if e['question'].startswith('the step between')
                                  and e['cycles'] == 25][0],
                   candidates_for_size_prior=[e['candidates'] for e in entries
                                              if e['kind'] == 'candidates'][0],
                   candidates_if_independent=[e['candidates_if_independent'] for e in entries
                                              if e['kind'] == 'candidates'][0],
                   design_effect=deff,
                   architectures_for_ceiling=ceiling['architectures'],
                   candidates_for_ceiling=ceiling['candidates'],
                   models_for_proxy=need['0.60']['models_if_only_models_count'],
                   turn_floor=floor, turn_sd=s0,
                   turn_sd_reduction=s0 / needed_sd,
                   cheapest=cheapest['candidates']))

    with open(os.path.join(results, 's50_prospective_power.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'prospective.dat'), 'w') as fh:
        fh.write('question kind size candidates\n')
        for e in entries:
            size = e.get('runs') or e.get('models') or e.get('architectures') or 0
            fh.write('%s %s %s %s\n' % (
                e['question'][:44].replace(' ', '_'), e['kind'], size,
                e.get('candidates') or 'nan'))
        fh.write('# runs width_of_turn_pi\n')
        for s_ in sweep:
            fh.write('# %d %.2f\n' % (s_['runs'], s_['width']))

    print('s50 a powered protocol for the experiments this article cannot run')
    print('  from the variance components of s20 (between-run %.2e, between-cycle %.2e), at '
          '80%% power and alpha = 0.05:' % (var_between, var_cycle))
    for e in entries:
        if e['kind'] != 'runs' or e['cycles'] != 25:
            continue
        print('    %-52s %+.4f needs %3d runs of 25 cycles (%s candidate evaluations), '
              '%.1f times the audited design'
              % (e['question'][:52], e['effect'], e['runs'],
                 format(e['candidates'], ','), e['factor_over_audited']))
    sp = [e for e in entries if e['kind'] == 'candidates'][0]
    print('  the size prior, tested prospectively: %.1f%% in band against %.1f%% '
          'unconstrained needs %s candidates if they were independent and %s at the '
          'architecture design effect of %.2f -- about %d cycles, or one run'
          % (100 * sp['rate_in_band'], 100 * sp['rate_unconstrained'],
             format(sp['candidates_if_independent'], ','),
             format(sp['candidates'], ','), sp['design_effect'], sp['cycles']))
    print('  a raised ceiling against a raised rate: the endpoint interval is %.3f wide on '
          '%d architectures, so %.3f needs %s architectures and about %s candidates '
          '(%.1f times the whole pool)'
          % (ceiling['width_now'], ceiling['clusters_now'],
             ceiling['targets'][0]['target_width'],
             format(ceiling['targets'][0]['architectures'], ','),
             format(ceiling['targets'][0]['candidates'], ','),
             ceiling['targets'][0]['factor_over_pool']))
    pr = [e for e in entries if e['kind'] == 'models'][0]
    print('  a proxy validated within a batch: %d models if the pairs were independent, '
          '%d if only the models count' % (pr['models_if_pairs_independent'],
                                           pr['models_if_only_models_count']))
    tr = [e for e in entries if e['kind'] == 'floor'][0]
    print('  the turn location: the prediction interval is %s cycles wide at 6, 12, 25 and '
          '1,000 runs, converging to %.1f -- %s'
          % (', '.join('%.0f' % s_['width'] for s_ in sweep if s_['runs'] in (6, 12, 25, 1000)),
             tr['floor_width'],
             'more runs cannot buy it; the between-run spread would have to fall by a '
             'factor of %.1f' % tr['sd_reduction']))
    print('  and one open question needs no new run at all: the displacement of %.4f that '
          'the frozen control\'s point estimate implies (s48) is one histogram against '
          'another in the supplementary archive'
          % s48['headline']['delta_deepseek'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
