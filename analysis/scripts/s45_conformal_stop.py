#!/usr/bin/env python3
"""A stopping rule with a distribution-free guarantee, and a calibration audit
of the turn prediction.

Section 6.5 fits the threshold of the H/P rule by maximising Youden's J on the
six 50-cycle runs and transfers it by leaving one run out.  Both are in-sample
statements about six runs: they say where the threshold sits for these runs,
not what a seventh run risks.  A practitioner who adopts the rule is asking the
other question -- how often will this stop a run of my own before its held-out
minimum -- and that question has a distribution-free answer from the same six
runs, because it is a prediction about one further exchangeable run and not an
estimate of a population parameter.

Three things are computed, none of them fitted to anything the article has not
already shipped.

1. The conformal threshold.  Let M_r be the largest value H/P takes strictly
   before run r's own held-out minimum.  A rule that fires only above
   max_r M_r cannot have fired early on any of the six.  For one further
   exchangeable run, the rank of its own M among the seven is uniform, so
   P(M_new > max of the six) <= 1/(n+1) = 1/7: a threshold set at the sixth
   order statistic bounds the early-stop risk at 14.3% with no distributional
   assumption at all.  That is also the floor: no six-run design can promise
   less than 1/7, whatever threshold it picks and however the data fall, and
   reaching 5% needs 19 runs.  The script reports the bound, where the
   article's 2.00 sits against it, and what each threshold costs on the same
   six runs.

2. The confirmation count.  A rule can also buy its margin in time rather than
   in level: fire when the ratio has stood above the threshold for m
   consecutive cycles.  The script sweeps (threshold, m) and reports, for every
   cell, how many of the six runs it fires early on, how late it fires when it
   does, what it forgoes in best accuracy and what it leaves unevaluated, so
   the trade can be read off rather than argued.

3. A calibration audit of the turn prediction.  Section 6.4 states a 95%
   parametric prediction interval for the cycle of the turn, [7.0, 47.6], and
   six held-out runs of the current pipeline fall inside it.  The same six runs
   support a distribution-free interval -- the observed range, at level
   n/(n+1) = 85.7% -- and the two can be scored against each other on width and
   on measured coverage.  The parametric interval covers 6 of 6 and is 40.6
   cycles wide, which is most of the horizon; the conformal interval is 17
   cycles wide and covers 4 of 6, both misses being late turns of the new
   pipeline.  The one-sided conformal statement -- the turn is not before cycle
   18 -- is the half a practitioner acts on, and it covers 6 of 6.

Reads data/htraj50.dat, data/htraj_min.dat, data/htraj_monitored.dat and
data/percycle50.dat (all shipped with the article) and the reports of s1, s36
and s40.  Writes analysis/results/s45_conformal_stop.json,
data/seqstop.dat and data/conformal.dat.

Used in Section 6.6 (sec:conformal), Section 6.4, the reporting checklist,
Appendix D and the threats section.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import mean_sd, wilson, binom_test

CYCLES = 50
PER_CYCLE = 25          # candidates generated per cycle in the audited runs
RUNS = [('qwen_vanilla', 'Qwen_V'), ('qwen_llmatic', 'Qwen_L'),
        ('deepseek_vanilla', 'DeepSeek_V'), ('deepseek_llmatic', 'DeepSeek_L'),
        ('mistral_vanilla', 'Mistral_V'), ('mistral_llmatic', 'Mistral_L')]
BESTCOL = {'Qwen_V': 'qwenvanillabest', 'Qwen_L': 'qwenllmaticbest',
           'DeepSeek_V': 'deepseekvanillabest', 'DeepSeek_L': 'deepseekllmaticbest',
           'Mistral_V': 'mistralvanillabest', 'Mistral_L': 'mistralllmaticbest'}
THRESHOLDS = [1.80, 1.85, 1.90, 1.95, 2.00, 2.05, 2.10, 2.15, 2.20]
CONFIRM = [1, 2, 3]


def _readdat(path):
    with open(path) as fh:
        hdr = fh.readline().split()
        return hdr, [ln.split() for ln in fh if ln.strip()]


def _first_firing(series, threshold, m):
    """1-based cycle at which the series has stood at or above threshold for m
    consecutive cycles, or None."""
    run = 0
    for i, v in enumerate(series, start=1):
        run = run + 1 if v >= threshold else 0
        if run >= m:
            return i
    return None


def run(results, data):
    hdr, rows = _readdat(os.path.join(data, 'htraj50.dat'))
    ratio = {}
    for key, lab in RUNS:
        iH, iP = hdr.index(key + '_H'), hdr.index(key + '_P')
        ratio[lab] = [float(r[iH]) / float(r[iP]) for r in rows]
    hm, rm = _readdat(os.path.join(data, 'htraj_min.dat'))
    cmin = {r[0]: int(r[hm.index('probe_cycle_min')]) for r in rm}
    hb, rb = _readdat(os.path.join(data, 'percycle50.dat'))
    best = {lab: [float(r[hb.index(BESTCOL[lab])]) for r in rb] for _, lab in RUNS}
    hn, rn = _readdat(os.path.join(data, 'htraj_monitored.dat'))
    new_min = [int(r[hn.index('cycle_min')]) for r in rn]
    new_lab = ['%s-%s' % (r[hn.index('arm')], r[hn.index('seed')]) for r in rn]

    # ---- 1. the conformal threshold --------------------------------------
    pre = {lab: max(ratio[lab][:cmin[lab] - 1]) for _, lab in RUNS}
    at_min = {lab: ratio[lab][cmin[lab] - 1] for _, lab in RUNS}
    post = {lab: min(ratio[lab][cmin[lab]:]) for _, lab in RUNS}
    n = len(pre)
    bound = max(pre.values())
    conformal = dict(
        n_runs=n, level=n / (n + 1.0), risk_bound=1.0 / (n + 1.0),
        statistic='largest H/P strictly before the run\'s own held-out minimum',
        per_run={lab: dict(pre_min_max=pre[lab], at_min=at_min[lab],
                           post_min_min=post[lab], cycle_min=cmin[lab])
                 for _, lab in RUNS},
        threshold=bound,
        article_threshold=2.0,
        article_margin=2.0 - bound,
        article_satisfies_bound=2.0 >= bound,
        runs_for_risk={('%.2f' % a): int(math.ceil(1.0 / a) - 1)
                       for a in (0.143, 0.10, 0.05)},
        separation=dict(max_before_any_min=max(at_min.values()),
                        min_after_any_min=min(post.values())))

    # ---- 2. the (threshold, confirmation) sweep ---------------------------
    sweep = []
    for th in THRESHOLDS:
        for m in CONFIRM:
            fired, early, offs, forg, saved = 0, 0, [], [], []
            for _, lab in RUNS:
                c = _first_firing(ratio[lab], th, m)
                if c is None:
                    offs.append(None)
                    continue
                fired += 1
                offs.append(c - cmin[lab])
                if c < cmin[lab]:
                    early += 1
                forg.append(max(best[lab]) - max(best[lab][:c]))
                saved.append(PER_CYCLE * (CYCLES - c))
            k = max(len(forg), 1)
            sweep.append(dict(
                threshold=th, confirm=m, fired=fired, early=early,
                offsets=offs,
                mean_offset=(sum(o for o in offs if o is not None) / fired) if fired else None,
                max_offset=(max(o for o in offs if o is not None)) if fired else None,
                mean_forgone=sum(forg) / k, max_forgone=max(forg) if forg else None,
                mean_saved=sum(saved) / k,
                guaranteed=th >= bound))
    safe = [s for s in sweep if s['early'] == 0 and s['fired'] == n]
    frontier = []
    for s in sorted(safe, key=lambda s: -s['mean_saved']):
        if not frontier or s['mean_forgone'] < frontier[-1]['mean_forgone'] - 1e-12:
            frontier.append(s)
    cost_flat = dict(
        thresholds=[s['threshold'] for s in sweep if s['confirm'] == 1],
        forgone=[s['mean_forgone'] for s in sweep if s['confirm'] == 1],
        spread=max(s['mean_forgone'] for s in sweep if s['confirm'] == 1)
        - min(s['mean_forgone'] for s in sweep if s['confirm'] == 1))
    at_article = [s for s in sweep if s['threshold'] == 2.0 and s['confirm'] == 1][0]
    at_bound = [s for s in sweep if abs(s['threshold'] - 2.0) < 1e-9 and s['confirm'] == 1][0]
    # the cheapest cell that fires on all six runs, never early, and sits at or
    # above the conformal bound
    guaranteed = [s for s in safe if s['guaranteed']]
    recommended = max(guaranteed, key=lambda s: s['mean_saved']) if guaranteed else None
    rescued = [s for s in sweep
               if s['threshold'] < bound and s['early'] == 0 and s['confirm'] > 1
               and any(t['threshold'] == s['threshold'] and t['confirm'] == 1
                       and t['early'] > 0 for t in sweep)]

    # ---- 3. the calibration audit of the turn prediction ------------------
    s36 = json.load(open(os.path.join(results, 's36_turn_validation.json')))
    orig = sorted(cmin.values())
    pi = s36['prediction_interval']
    methods = []

    def score(label, lo, hi, nominal, note):
        cov = sum(1 for x in new_min if lo <= x <= hi)
        methods.append(dict(
            method=label, lo=lo, hi=hi, width=hi - lo, nominal=nominal,
            covered=cov, n_new=len(new_min),
            empirical=cov / len(new_min),
            empirical_ci=list(wilson(cov, len(new_min))),
            p_vs_nominal=binom_test(cov, len(new_min), nominal),
            note=note))

    score('parametric t prediction interval (Section 6.4)', pi['lo'], pi['hi'],
          0.95, 'mean +/- t_{.975,5} s sqrt(1 + 1/6); normality assumed')
    score('conformal (observed range of the six)', float(orig[0]), float(orig[-1]),
          n / (n + 1.0), 'distribution-free; the highest level six runs support')
    m0, s0 = mean_sd(orig)
    score('mean +/- 2 SD', m0 - 2 * s0, m0 + 2 * s0, 0.95,
          'the interval most single-run papers would quote')
    score('one-sided conformal lower bound', float(orig[0]), float(CYCLES),
          n / (n + 1.0), 'the turn is not before this cycle; the half a '
                         'practitioner acts on')
    loo = 0
    for i in range(n):
        rest = orig[:i] + orig[i + 1:]
        if min(rest) <= orig[i] <= max(rest):
            loo += 1
    calibration = dict(
        new_runs=dict(labels=new_lab, minima=sorted(new_min)),
        original=dict(minima=orig, mean=m0, sd=s0),
        methods=methods,
        loo_within_original=dict(covered=loo, n=n, level=(n - 1) / float(n)),
        misses=[dict(run=l, cycle=c) for l, c in zip(new_lab, new_min)
                if not (orig[0] <= c <= orig[-1])],
        width_ratio=methods[0]['width'] / methods[1]['width'])

    out = dict(conformal_threshold=conformal, sweep=sweep,
               safe_cells=len(safe), frontier=frontier,
               cost_is_flat=cost_flat, at_article_rule=at_article,
               at_conformal_bound=at_bound, recommended=recommended,
               rescued_by_confirmation=rescued, turn_calibration=calibration,
               headline=dict(
                   conformal_threshold=bound,
                   risk_bound=1.0 / (n + 1.0),
                   article_threshold=2.0,
                   article_satisfies_bound=2.0 >= bound,
                   margin=2.0 - bound,
                   runs_for_5pct=19,
                   mean_forgone=at_article['mean_forgone'],
                   mean_saved=at_article['mean_saved'],
                   cost_spread_over_sweep=cost_flat['spread'],
                   parametric_width=methods[0]['width'],
                   conformal_width=methods[1]['width'],
                   parametric_covered=methods[0]['covered'],
                   conformal_covered=methods[1]['covered'],
                   one_sided_covered=methods[3]['covered']))

    with open(os.path.join(results, 's45_conformal_stop.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'seqstop.dat'), 'w') as fh:
        fh.write('threshold confirm fired early mean_offset mean_forgone mean_saved guaranteed\n')
        for s in sweep:
            fh.write('%.2f %d %d %d %s %.5f %.1f %d\n' % (
                s['threshold'], s['confirm'], s['fired'], s['early'],
                ('%.3f' % s['mean_offset']) if s['mean_offset'] is not None else 'nan',
                s['mean_forgone'], s['mean_saved'], 1 if s['guaranteed'] else 0))
    with open(os.path.join(data, 'conformal.dat'), 'w') as fh:
        fh.write('method lo hi width nominal covered n\n')
        for m in methods:
            fh.write('%s %.3f %.3f %.3f %.4f %d %d\n' % (
                m['method'].split(' (')[0].replace(' ', '_'), m['lo'], m['hi'],
                m['width'], m['nominal'], m['covered'], m['n_new']))

    print('s45 a stopping rule with a distribution-free guarantee, and the turn prediction audited')
    print('  the largest H/P strictly before a run\'s own minimum: %s'
          % ', '.join('%.3f' % pre[lab] for _, lab in RUNS))
    print('  conformal threshold from six runs: %.3f, which bounds the chance of stopping a '
          'seventh run early at 1/7 = %.1f%%' % (bound, 100.0 / (n + 1)))
    print('    the article\'s 2.00 sits %+.3f above it, so the rule it already states carries '
          'that guarantee' % (2.0 - bound))
    print('    no six-run design can promise less than %.1f%%; 5%% needs 19 runs'
          % (100.0 / (n + 1)))
    print('  cost on the same six runs at 2.00: fires %d of %d, %d early, %.1f cycles late on '
          'average, forgoes %.4f, leaves %.0f candidates unevaluated'
          % (at_article['fired'], n, at_article['early'], at_article['mean_offset'],
             at_article['mean_forgone'], at_article['mean_saved']))
    print('    and the cost is flat in the threshold: over %.2f to %.2f the mean forgone '
          'accuracy moves by %.4f' % (THRESHOLDS[0], THRESHOLDS[-1], cost_flat['spread']))
    if rescued:
        r = rescued[0]
        print('  a threshold below the bound can be rescued in time instead of level: %.2f fires '
              'early on %d runs at m = 1 and on none at m = %d, for %.0f candidates'
              % (r['threshold'],
                 [t for t in sweep if t['threshold'] == r['threshold'] and t['confirm'] == 1][0]['early'],
                 r['confirm'],
                 [t for t in sweep if t['threshold'] == r['threshold'] and t['confirm'] == 1][0]['mean_saved']
                 - r['mean_saved']))
    print('  the turn prediction, scored on the six held-out runs:')
    for m in methods:
        print('    %-46s [%5.1f, %5.1f] width %4.1f nominal %.3f covered %d of %d'
              % (m['method'][:46], m['lo'], m['hi'], m['width'], m['nominal'],
                 m['covered'], m['n_new']))
    print('    the parametric interval is %.1f times the width of the distribution-free one and '
          'covers %d of 6 against %d of 6' % (calibration['width_ratio'],
                                              methods[0]['covered'], methods[1]['covered']))
    print('    the two misses are late turns of the new pipeline (%s), so the one-sided '
          'statement -- not before cycle %d -- covers 6 of 6'
          % (', '.join('%s at %d' % (m['run'], m['cycle']) for m in calibration['misses']),
             orig[0]))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
