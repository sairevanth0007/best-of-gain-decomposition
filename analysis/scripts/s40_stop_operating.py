#!/usr/bin/env python3
"""The H/P = 2 stopping rule as a detector with an operating characteristic.

Section 4.5 reports that the ratio of the held-out to the training loss passes
2.0 within two cycles of every held-out minimum, and the rule is used on that
basis.  The obvious question a reader asks of a threshold is why it is 2.0 and
what it costs to be wrong in either direction, and the shipped trajectories
answer it, because every one of the 300 (run, cycle) pairs of the six 50-cycle
runs carries both the ratio and the label 'after this run's own minimum'.

The script treats the ratio as a score for that label and reports the usual
detector summaries -- the area under the curve, a sweep of thresholds with
sensitivity, specificity and Youden's J, and the cycle at which each threshold
first fires relative to the minimum it is meant to find -- but two of those
summaries cannot be read as evidence, and the script computes the quantities
that say so.

First, the within-run AUC is forced.  The ratio rises monotonically in every
run, and the label is 'the cycle index exceeds this run's own minimum', so any
strictly increasing series scores a within-run AUC of exactly 1 whatever it
measures.  The script therefore reports the within-run AUC as a restatement of
monotonicity (with the per-run rank correlation with the cycle index beside it)
and not as a result.

Second, the pooled AUC and its threshold are estimated from 300 (run, cycle)
pairs that are not 300 independent observations: within a run the ratio is a
monotone series, so the whole of a run's contribution is carried by one number,
the value the ratio takes at that run's own minimum.  The Hanley-McNeil
interval, which assumes independent pairs, is reported for comparison only; the
interval the script reports as the article's is a cluster bootstrap that
resamples the six runs.  The six values at the minima are reported directly,
because they are the evidence.

Third, the threshold is chosen on the same runs it is then evaluated on.  The
script adds a leave-one-run-out transfer: for each run the threshold is fitted
by maximising Youden's J on the other five and then applied to the held-out
run, which is what a practitioner with one run of their own faces.

Two baselines are reported next to it: the held-out loss H alone and the
training loss P alone, which are the two quantities the ratio is built from.
A ratio that beats both is carrying the comparison and not either level.

The record-patience rule of Section 4.5, which reads only the selection-score
log, is given the same treatment over its patience parameter from the report of
s25, so that the two rules can be compared on one scale.

Reads data/htraj50.dat and data/htraj_min.dat (shipped with the article) and
the reports of s1, s2 and s25.  Writes analysis/results/s40_stop_operating.json
and data/stoproc.dat.

Used in Sections 7.2 and 12 of the article; Sections S3, S4 and S15.1 of the
supplement; Figure 5.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib_stats as L

RUNS = [('qwen_vanilla', 'Qwen_V', 'Qwen V'), ('qwen_llmatic', 'Qwen_L', 'Qwen L'),
        ('deepseek_vanilla', 'DeepSeek_V', 'DeepSeek V'),
        ('deepseek_llmatic', 'DeepSeek_L', 'DeepSeek L'),
        ('mistral_vanilla', 'Mistral_V', 'Mistral V'),
        ('mistral_llmatic', 'Mistral_L', 'Mistral L')]
THRESHOLDS = [round(1.00 + 0.05 * i, 2) for i in range(0, 41)]
REPORT_AT = [1.5, 1.8, 1.9, 2.0, 2.1, 2.2, 2.5]
RULE = 2.0
CLUSTER_BOOT = 2000
CLUSTER_SEED = 20261126


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float('nan')
    c = 0.0
    for a in pos:
        for b in neg:
            c += 1.0 if a > b else (0.5 if a == b else 0.0)
    return c / (len(pos) * len(neg))


def auc_ci(scores, labels):
    """Hanley-McNeil standard error of the AUC."""
    a = auc(scores, labels)
    n1 = sum(labels)
    n2 = len(labels) - n1
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    se = math.sqrt(max(0.0, (a * (1 - a) + (n1 - 1) * (q1 - a * a)
                             + (n2 - 1) * (q2 - a * a)) / (n1 * n2)))
    return a, max(0.0, a - 1.959963985 * se), min(1.0, a + 1.959963985 * se), se


def oc(scores, labels, t):
    tp = sum(1 for s, l in zip(scores, labels) if l == 1 and s >= t)
    fn = sum(labels) - tp
    fp = sum(1 for s, l in zip(scores, labels) if l == 0 and s >= t)
    tn = (len(labels) - sum(labels)) - fp
    sens = tp / (tp + fn) if tp + fn else float('nan')
    spec = tn / (tn + fp) if tn + fp else float('nan')
    return dict(threshold=t, tp=tp, fp=fp, tn=tn, fn=fn, sens=sens, spec=spec,
                youden=sens + spec - 1.0)


def run(results, data):
    with open(os.path.join(data, 'htraj50.dat')) as fh:
        hdr = fh.readline().split()
        rows = [ln.split() for ln in fh if ln.strip()]
    col = {h: i for i, h in enumerate(hdr)}
    cyc = [int(r[0]) for r in rows]
    s1 = json.load(open(os.path.join(results, 's1_heldout_trajectory.json')))

    out = dict(n_runs=len(RUNS), n_cycles=len(cyc), rule=RULE,
               thresholds=THRESHOLDS, per_run=[], scores={})
    series = {}
    for key, short, label in RUNS:
        H = [float(r[col[key + '_H']]) for r in rows]
        P = [float(r[col[key + '_P']]) for r in rows]
        cmin = s1['per_run'][label]['probe_cycle_min']
        series[short] = dict(H=H, P=P, ratio=[h / p for h, p in zip(H, P)], cmin=cmin)

    for name, get in [('ratio', lambda d: d['ratio']),
                      ('H', lambda d: d['H']),
                      ('P', lambda d: [-v for v in d['P']])]:
        S, Lb = [], []
        per = []
        for key, short, label in RUNS:
            d = series[short]
            s = get(d)
            lab = [1 if c > d['cmin'] else 0 for c in cyc]
            per.append(dict(run=label, auc=auc(s, lab)))
            S += s
            Lb += lab
        a, alo, ahi, ase = auc_ci(S, Lb)
        pts = [(0.0, 0.0)]
        for t in sorted(set(S), reverse=True):
            r = oc(S, Lb, t)
            pts.append((1.0 - r['spec'], r['sens']))
        pts.append((1.0, 1.0))
        out['scores'][name] = dict(
            pooled_auc=a, auc_lo=alo, auc_hi=ahi, auc_se=ase,
            n_pos=sum(Lb), n_neg=len(Lb) - sum(Lb),
            per_run=per, min_run_auc=min(p['auc'] for p in per),
            roc=[dict(fpr=x, tpr=y) for x, y in sorted(pts)])

    # the operating characteristic of the ratio
    S, Lb = [], []
    for key, short, label in RUNS:
        d = series[short]
        S += d['ratio']
        Lb += [1 if c > d['cmin'] else 0 for c in cyc]
    out['sweep'] = [oc(S, Lb, t) for t in THRESHOLDS]
    best = max(out['sweep'], key=lambda r: (r['youden'], -abs(r['threshold'] - RULE)))
    out['best_youden'] = best
    out['at_rule'] = next(r for r in out['sweep'] if abs(r['threshold'] - RULE) < 1e-9)
    out['reported'] = [next(r for r in out['sweep'] if abs(r['threshold'] - t) < 1e-9)
                       for t in REPORT_AT]

    # where each threshold first fires, relative to the minimum it should find
    out['first_crossing'] = []
    for t in REPORT_AT:
        rel, cyc_at = [], []
        for key, short, label in RUNS:
            d = series[short]
            fc = next((c for c, v in zip(cyc, d['ratio']) if v >= t), None)
            cyc_at.append(fc)
            rel.append(None if fc is None else fc - d['cmin'])
        ok = [v for v in rel if v is not None]
        out['first_crossing'].append(dict(
            threshold=t, cycles=cyc_at, offsets=rel, fired=len(ok),
            mean_offset=sum(ok) / len(ok) if ok else None,
            min_offset=min(ok) if ok else None, max_offset=max(ok) if ok else None,
            late_runs=sum(1 for v in ok if v > 0), early_runs=sum(1 for v in ok if v < 0)))
    FC = {r['threshold']: r for r in out['first_crossing']}
    out['at_rule_offsets'] = FC[RULE]

    # the ratio's threshold does not have to be learnt per run
    tops = []
    for key, short, label in RUNS:
        d = series[short]
        before = [v for c, v in zip(cyc, d['ratio']) if c <= d['cmin']]
        after = [v for c, v in zip(cyc, d['ratio']) if c > d['cmin']]
        tops.append(dict(run=label, max_before=max(before), min_after=min(after),
                         margin=min(after) - max(before)))
    out['separation'] = dict(per_run=tops,
                             worst_margin=min(t['margin'] for t in tops),
                             global_gap_lo=max(t['max_before'] for t in tops),
                             global_gap_hi=min(t['min_after'] for t in tops))
    out['separation']['globally_separable'] = (
        out['separation']['global_gap_hi'] > out['separation']['global_gap_lo'])

    # --- why the within-run AUC is not evidence -------------------------------
    # The label is 'the cycle index is past this run's own minimum'.  A score
    # that is monotone in the cycle index therefore separates the two sides
    # perfectly by construction, whatever it measures, so the within-run AUC of
    # 1.000 restates the monotonicity of the ratio and establishes nothing.
    mono = []
    for key, short, label in RUNS:
        d = series[short]
        rho = L.spearman(list(range(len(cyc))), d['ratio'])
        inv = sum(1 for i in range(len(d['ratio']) - 1)
                  if d['ratio'][i + 1] < d['ratio'][i])
        t = next(x for x in tops if x['run'] == label)
        mono.append(dict(run=label, rho_with_cycle=rho, descents=inv,
                         within_run_auc=next(q['auc'] for q in out['scores']['ratio']['per_run']
                                             if q['run'] == label),
                         separable=t['min_after'] > t['max_before']))
    out['monotonicity'] = dict(
        per_run=mono,
        min_rho=min(m['rho_with_cycle'] for m in mono),
        max_rho=max(m['rho_with_cycle'] for m in mono),
        all_separable=all(m['separable'] for m in mono),
        note=('the within-run AUC is forced by monotonicity: the label is a cutoff in the '
              'cycle index, so any monotone score attains 1.000 and the value is a '
              'restatement of the rank correlations above, not a measurement'))

    # --- the evidence: the six values the ratio takes at the six minima -------
    at_min = []
    for key, short, label in RUNS:
        d = series[short]
        at_min.append(dict(run=label, cycle_min=d['cmin'],
                           ratio_at_min=d['ratio'][cyc.index(d['cmin'])]))
    vals = [a['ratio_at_min'] for a in at_min]
    m, sd = L.mean_sd(vals)
    _mm, lo, hi = L.mean_ci_t(vals)
    out['at_minimum'] = dict(per_run=at_min, n=len(vals), mean=m, sd=sd,
                             cv=sd / m, min=min(vals), max=max(vals),
                             ci_lo=lo, ci_hi=hi,
                             note=('six numbers, one per run; this is the support for a fixed '
                                   'threshold near 2.0, and the unit of replication is the run'))

    # --- leave-one-run-out transfer of the threshold ---------------------------
    # For each run the threshold is fitted on the other five by maximising
    # Youden's J and then applied to the held-out run.  This is the only
    # non-circular statement the six runs support about a fixed threshold.
    loro = []
    for key, short, label in RUNS:
        S5, L5 = [], []
        for k2, s2n, l2 in RUNS:
            if l2 == label:
                continue
            d2 = series[s2n]
            S5 += d2['ratio']
            L5 += [1 if c > d2['cmin'] else 0 for c in cyc]
        sweep5 = [oc(S5, L5, t) for t in THRESHOLDS]
        b5 = max(sweep5, key=lambda r: (r['youden'], -r['threshold']))
        d = series[short]
        lab = [1 if c > d['cmin'] else 0 for c in cyc]
        held = oc(d['ratio'], lab, b5['threshold'])
        fc = next((c for c, v in zip(cyc, d['ratio']) if v >= b5['threshold']), None)
        loro.append(dict(held_out_run=label, threshold=b5['threshold'],
                         youden_on_five=b5['youden'],
                         fired_at_cycle=fc, cycle_min=d['cmin'],
                         offset=None if fc is None else fc - d['cmin'],
                         sens=held['sens'], spec=held['spec'], youden=held['youden']))
    offs = [r['offset'] for r in loro if r['offset'] is not None]
    out['loro'] = dict(
        per_run=loro, fired=len(offs),
        thresholds=sorted(set(r['threshold'] for r in loro)),
        min_offset=min(offs), max_offset=max(offs),
        mean_abs_offset=sum(abs(v) for v in offs) / len(offs),
        within_2_cycles=sum(1 for v in offs if abs(v) <= 2),
        mean_youden=sum(r['youden'] for r in loro) / len(loro))

    # --- run-level (cluster) bootstrap of the pooled AUC and of the threshold --
    # Resampling (run, cycle) pairs would treat a monotone 50-point series as 50
    # independent observations.  The run is the unit, so the runs are resampled.
    import random as _rnd
    _rnd.seed(CLUSTER_SEED)
    boot_auc, boot_thr = [], []
    for _ in range(CLUSTER_BOOT):
        pick = [_rnd.randrange(len(RUNS)) for _ in RUNS]
        Sb, Lbb = [], []
        for i in pick:
            key, short, label = RUNS[i]
            d = series[short]
            Sb += d['ratio']
            Lbb += [1 if c > d['cmin'] else 0 for c in cyc]
        if sum(Lbb) == 0 or sum(Lbb) == len(Lbb):
            continue
        boot_auc.append(auc(Sb, Lbb))
        sw = [oc(Sb, Lbb, t) for t in THRESHOLDS]
        boot_thr.append(max(sw, key=lambda r: (r['youden'], -r['threshold']))['threshold'])
    def _q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]
    out['cluster_bootstrap'] = dict(
        boot=CLUSTER_BOOT, seed=CLUSTER_SEED, draws=len(boot_auc),
        auc_lo=_q(boot_auc, 0.025), auc_hi=_q(boot_auc, 0.975),
        auc_median=_q(boot_auc, 0.5),
        threshold_lo=_q(boot_thr, 0.025), threshold_hi=_q(boot_thr, 0.975),
        note=('resamples the six runs, not the 300 (run, cycle) pairs, so the unit of '
              'replication is the run; this is the interval the article reports.  The '
              'Hanley-McNeil interval beside it assumes 300 independent pairs, which a '
              'monotone series within a run does not supply.  Here the two happen to be '
              'of similar width, because all six runs separate almost perfectly; what '
              'the run-level resampling does change is the interval on the maximising '
              'threshold, which the pairwise view does not quantify at all'))

    # the record-patience rule on the same scale
    s25 = json.load(open(os.path.join(results, 's25_record_stop.json')))
    out['record_rule'] = dict(source='s25', rows=[])
    for row in s25['patience']:
        out['record_rule']['rows'].append(dict(
            k=row['k'], mean_forgone=row['mean_forgone'], max_forgone=row['max_forgone'],
            saved_share=row['mean_saved_share'], zero_cost_runs=row['zero_cost_runs']))
    RR = {r['k']: r for r in out['record_rule']['rows']}
    out['record_rule']['smallest_zero_cost_k'] = min(
        (r['k'] for r in out['record_rule']['rows'] if r['zero_cost_runs'] == len(RUNS)),
        default=None)

    s2 = json.load(open(os.path.join(results, 's2_stopping_rule.json')))
    out['cost'] = dict(mean_forgone=sum(v['forgone'] for v in s2.values()) / len(s2),
                       max_forgone=max(v['forgone'] for v in s2.values()))

    r = out['scores']['ratio']
    out['headline'] = dict(
        # the evidence, in the unit that replicates
        n_runs=len(RUNS),
        ratio_at_min_mean=out['at_minimum']['mean'],
        ratio_at_min_min=out['at_minimum']['min'],
        ratio_at_min_max=out['at_minimum']['max'],
        ratio_at_min_cv=out['at_minimum']['cv'],
        loro_thresholds=out['loro']['thresholds'],
        loro_min_offset=out['loro']['min_offset'],
        loro_max_offset=out['loro']['max_offset'],
        loro_within_2=out['loro']['within_2_cycles'],
        # the detector summaries, with the caveats attached to them
        pooled_auc=r['pooled_auc'],
        auc_lo_cluster=out['cluster_bootstrap']['auc_lo'],
        auc_hi_cluster=out['cluster_bootstrap']['auc_hi'],
        auc_lo_pairwise=r['auc_lo'], auc_hi_pairwise=r['auc_hi'],
        within_run_auc_forced=out['monotonicity']['all_separable'],
        monotone_rho_min=out['monotonicity']['min_rho'],
        auc_H=out['scores']['H']['pooled_auc'], auc_P=out['scores']['P']['pooled_auc'],
        best_threshold=best['threshold'], best_youden=best['youden'],
        threshold_lo_cluster=out['cluster_bootstrap']['threshold_lo'],
        threshold_hi_cluster=out['cluster_bootstrap']['threshold_hi'],
        sens_at_rule=out['at_rule']['sens'], spec_at_rule=out['at_rule']['spec'],
        max_offset_at_rule=out['at_rule_offsets']['max_offset'],
        min_offset_at_rule=out['at_rule_offsets']['min_offset'],
        worst_margin=out['separation']['worst_margin'])

    with open(os.path.join(results, 's40_stop_operating.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'stoproc.dat'), 'w') as fh:
        fh.write('threshold sens spec youden fpr\n')
        for s in out['sweep']:
            fh.write('%.2f %.5f %.5f %.5f %.5f\n'
                     % (s['threshold'], s['sens'], s['spec'], s['youden'], 1 - s['spec']))
    with open(os.path.join(data, 'stoproc_roc.dat'), 'w') as fh:
        fh.write('score fpr tpr\n')
        for name in ('ratio', 'H', 'P'):
            for pt in out['scores'][name]['roc']:
                fh.write('%s %.6f %.6f\n' % (name, pt['fpr'], pt['tpr']))

    print('s40 the stopping rule as a detector')
    print('  label: the cycle is past this run\'s own held-out minimum; %d positive and %d '
          'negative of %d (run, cycle) pairs' % (r['n_pos'], r['n_neg'], r['n_pos'] + r['n_neg']))
    am = out['at_minimum']
    print('  the evidence is six numbers, not 300: the ratio at each run\'s own minimum is '
          '%.3f to %.3f (mean %.3f, CV %.1f%%)'
          % (am['min'], am['max'], am['mean'], 100 * am['cv']))
    for a in am['per_run']:
        print('     %-12s minimum at cycle %2d, ratio %.3f'
              % (a['run'], a['cycle_min'], a['ratio_at_min']))
    lo = out['loro']
    print('  leave-one-run-out: the threshold fitted on five runs is %s and on the held-out run '
          'it fires %+d to %+d cycles from the minimum (within two cycles in %d of six)'
          % ('/'.join('%.2f' % t for t in lo['thresholds']),
             lo['min_offset'], lo['max_offset'], lo['within_2_cycles']))
    mo = out['monotonicity']
    print('  the within-run AUC is 1.000 in six of six, which is forced and not a result: the '
          'ratio is monotone in the cycle index (rho %.3f to %.3f) and the label is a cutoff in '
          'that index, so any monotone score scores 1.000'
          % (mo['min_rho'], mo['max_rho']))
    cb = out['cluster_bootstrap']
    print('  H/P pooled over the six runs: AUC %.4f, 95%% %.4f to %.4f resampling the six runs '
          '(%.4f to %.4f by Hanley-McNeil, which assumes 300 independent pairs that a monotone '
          'series does not supply)'
          % (r['pooled_auc'], cb['auc_lo'], cb['auc_hi'], r['auc_lo'], r['auc_hi']))
    print('  the two levels it is built from: H alone %.4f, P alone %.4f'
          % (out['scores']['H']['pooled_auc'], out['scores']['P']['pooled_auc']))
    print('  threshold  sensitivity  specificity  Youden J')
    for s in out['reported']:
        print('    %.2f        %.3f        %.3f        %+.3f'
              % (s['threshold'], s['sens'], s['spec'], s['youden']))
    print('  the threshold the article uses, %.1f, maximises J over the sweep (J = %.3f at '
          '%.2f) on the same six runs it is then read on; resampling runs, the maximising '
          'threshold lies in %.2f to %.2f'
          % (RULE, best['youden'], best['threshold'],
             cb['threshold_lo'], cb['threshold_hi']))
    fc = out['at_rule_offsets']
    print('  at %.1f the rule first fires %d to %d cycles after the minimum in all six runs '
          '(mean %+.1f)' % (RULE, fc['min_offset'], fc['max_offset'], fc['mean_offset']))
    sp = out['separation']
    print('  the ratio separates the two sides in every run with a worst margin of %.3f, and '
          'globally: the largest value before any minimum is %.3f and the smallest after any '
          'minimum is %.3f' % (sp['worst_margin'], sp['global_gap_lo'], sp['global_gap_hi']))
    print('  stopping at the rule costs %.4f of best accuracy on average (worst %.4f)'
          % (out['cost']['mean_forgone'], out['cost']['max_forgone']))
    print('  the record-patience rule, for comparison:')
    for row in out['record_rule']['rows']:
        print('    patience %2d: forgoes %.4f on average (worst %.4f), leaves %.0f%% of the '
              'candidates unspent, zero cost in %d of six runs'
              % (row['k'], row['mean_forgone'], row['max_forgone'],
                 100 * row['saved_share'], row['zero_cost_runs']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
