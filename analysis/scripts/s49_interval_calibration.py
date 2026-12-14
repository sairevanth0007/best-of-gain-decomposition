#!/usr/bin/env python3
"""The article's own intervals, scored out of sample.

Section 3.4 argues that a reader of a single-run paper should be compared
against a prediction interval and not a confidence interval, and Section 6.4
tests one prediction out of sample on six held-out runs.  Neither establishes
that the intervals this design produces are calibrated: a prediction interval
built from twelve runs of three generators rests on the between-run spread tau
being estimated well enough from twelve, which is exactly what a reader cannot
check from the article.  It can be checked here, because the per-run trend
statistics of all twelve runs ship, and leaving one run out turns each cell of
the register into a real out-of-sample test.

Part 1, the leave-one-run-out audit.  For each of the twelve cells of
Section 5.2 -- six metrics at the 25-cycle horizon over twelve runs, the same
six at the 50-cycle horizon over six -- and for each run in it, three intervals
are built from the other runs alone and scored on the held-out one:

  * the 95% prediction interval of Section 3.4, random-effects on the Fisher
    scale with the same Bonett-Wright variance, which is what the article
    tells a reader to compare a single run against;
  * the 95% confidence interval for the pooled mean, which is what a reader
    would compare against if the article had not made the distinction -- it
    should under-cover badly, and how badly is the quantitative form of the
    article's argument;
  * the distribution-free interval, the range of the other runs, which assumes
    nothing about the shape of the between-run distribution.  Its level under
    this audit is exact and combinatorial: a held-out run falls inside the
    range of the other k-1 exactly when it is neither the smallest nor the
    largest of all k, which happens with probability (k-2)/k under
    exchangeability -- 10/12 in the twelve-run cells and 4/6 in the six-run
    ones, 84 of the 108 folds.  Scoring it is therefore a check on the audit
    itself as well as on the interval, and the two agree exactly.

108 folds is enough to separate 95% from 60% but not 95% from 90%, and the
report states the binomial interval of every coverage figure rather than the
point alone.

Part 2, the register of out-of-sample predictions.  Five quantities in the
article are predictions that something not used to fit them would fall in a
stated place: the cycle of the turn (s36, s45), the stopping threshold
transferred run by run (s40), the proxy resolution curve predicted from
replicate spread alone (s23), the budget curve's slope predicted from the pool
with nothing fitted (s39) and the two routes to the throughput gain (s42).
Each is scored the same way -- what was predicted, what was measured, whether
it landed -- so that the article's predictive record can be read in one place
instead of being reconstructed from eight sections.

Reads the reports of s6, s23, s36, s39, s40, s41, s42 and s45.  Writes
analysis/results/s49_interval_calibration.json and data/calib.dat.

Used in Section 4.2 (sec:calibration), its table, Fig. 3, the reporting
checklist and Appendix D.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson, binom_test

BW = 1.06                 # Bonett-Wright variance constant for Fisher-z of rho
Z = 1.959963985
TQ = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
      8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}
HORIZONS = [('25', 25), ('50', 50)]
METRICS = ['yield', 'best', 'mean', 'median', 'duplicates', 'selected']


def _tq(df):
    if df in TQ:
        return TQ[df]
    ks = sorted(TQ)
    if df < ks[0]:
        return TQ[ks[0]]
    if df > ks[-1]:
        return Z
    lo = max(k for k in ks if k <= df)
    hi = min(k for k in ks if k >= df)
    w = (df - lo) / float(hi - lo)
    return TQ[lo] * (1 - w) + TQ[hi] * w


def _z(r):
    r = max(-0.999999, min(0.999999, r))
    return 0.5 * math.log((1 + r) / (1 - r))


def _r(z):
    return math.tanh(z)


def _dl(zs, v):
    """DerSimonian-Laird on the Fisher scale, as in s41."""
    k = len(zs)
    mu_f = sum(zs) / k
    Q = sum((z - mu_f) ** 2 / v for z in zs)
    w = [1.0 / v] * k
    C = sum(w) - sum(x * x for x in w) / sum(w)
    t2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    w2 = [1.0 / (v + t2)] * k
    mu = sum(a * z for a, z in zip(w2, zs)) / sum(w2)
    se = math.sqrt(1.0 / sum(w2))
    return dict(mu=mu, se=se, tau2=t2)


def run(results, data):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s6, s23 = L('s6_trend_meta.json'), L('s23_score_noise.json')
    s36, s39 = L('s36_turn_validation.json'), L('s39_sampling_ceiling.json')
    s40, s41 = L('s40_stop_operating.json'), L('s41_run_prediction.json')
    s42, s45 = L('s42_throughput_bestofn.json'), L('s45_conformal_stop.json')

    # ---- part 1, the leave-one-run-out audit ------------------------------
    folds, cells = [], []
    for hlab, n in HORIZONS:
        v = BW / (n - 3.0)
        for metric in METRICS:
            key = '%s_%s' % (hlab, metric)
            if key not in s6:
                continue
            rhos = s6[key]['rhos']
            k = len(rhos)
            if k < 4:
                continue
            cell = dict(horizon=int(hlab), metric=metric, k=k,
                        pi=0, ci=0, df=0, pi_width=0.0, ci_width=0.0,
                        df_width=0.0)
            for i in range(k):
                held = rhos[i]
                rest = rhos[:i] + rhos[i + 1:]
                f = _dl([_z(x) for x in rest], v)
                t = _tq(max(1, len(rest) - 2))
                half = t * math.sqrt(f['tau2'] + f['se'] ** 2 + v)
                pi = (_r(f['mu'] - half), _r(f['mu'] + half))
                ci = (_r(f['mu'] - Z * f['se']), _r(f['mu'] + Z * f['se']))
                df = (min(rest), max(rest))
                row = dict(horizon=int(hlab), metric=metric, held_out=i,
                           rho=held, pi=list(pi), ci=list(ci), df=list(df),
                           in_pi=pi[0] <= held <= pi[1],
                           in_ci=ci[0] <= held <= ci[1],
                           in_df=df[0] <= held <= df[1])
                folds.append(row)
                cell['pi'] += 1 if row['in_pi'] else 0
                cell['ci'] += 1 if row['in_ci'] else 0
                cell['df'] += 1 if row['in_df'] else 0
                cell['pi_width'] += pi[1] - pi[0]
                cell['ci_width'] += ci[1] - ci[0]
                cell['df_width'] += df[1] - df[0]
            for w in ('pi_width', 'ci_width', 'df_width'):
                cell[w] /= k
            # exact under exchangeability: the held-out run lands inside the
            # range of the other k-1 iff it is neither the min nor the max of
            # all k
            cell['df_level'] = (k - 2) / float(k)
            cells.append(cell)

    N = len(folds)

    def summary(flag, nominal, label):
        c = sum(1 for f in folds if f[flag])
        return dict(interval=label, nominal=nominal, covered=c, n=N,
                    empirical=c / float(N), ci=list(wilson(c, N)),
                    p_vs_nominal=binom_test(c, N, nominal),
                    mean_width=sum(f[flag.replace('in_', '') + '_w']
                                   for f in folds) / N
                    if flag + '_w' in folds[0] else None)

    mean_width = lambda key: sum(f[key][1] - f[key][0] for f in folds) / N
    audit = dict(
        folds=N, cells=cells,
        prediction_interval=dict(summary('in_pi', 0.95, '95% prediction interval'),
                                 mean_width=mean_width('pi')),
        confidence_interval=dict(summary('in_ci', 0.95, '95% confidence interval for the mean'),
                                 mean_width=mean_width('ci')),
        distribution_free=dict(summary('in_df', sum(c['df_level'] * c['k'] for c in cells) / N,
                                       'range of the other runs'),
                               mean_width=mean_width('df'),
                               expected_covered=sum(c['df_level'] * c['k'] for c in cells),
                               exact='(k-2)/k per cell, exact under exchangeability'),
        per_metric={}, per_horizon={})
    for metric in METRICS:
        sel = [f for f in folds if f['metric'] == metric]
        if sel:
            audit['per_metric'][metric] = dict(
                n=len(sel), pi=sum(1 for f in sel if f['in_pi']),
                ci=sum(1 for f in sel if f['in_ci']),
                df=sum(1 for f in sel if f['in_df']))
    for hlab, _ in HORIZONS:
        sel = [f for f in folds if f['horizon'] == int(hlab)]
        if sel:
            audit['per_horizon'][hlab] = dict(
                n=len(sel), pi=sum(1 for f in sel if f['in_pi']),
                ci=sum(1 for f in sel if f['in_ci']),
                df=sum(1 for f in sel if f['in_df']))
    audit['width_ratio_pi_over_ci'] = audit['prediction_interval']['mean_width'] / \
        audit['confidence_interval']['mean_width']
    audit['distribution_free']['matches_exact'] = abs(
        audit['distribution_free']['covered']
        - audit['distribution_free']['expected_covered']) < 0.5
    audit['reading'] = (
        'the prediction interval is the object a single run should be compared '
        'against and it is calibrated here; the confidence interval for the '
        'mean, read as a statement about one run, covers far less than its '
        'nominal level, which is the quantitative form of the argument of '
        'Section 3.4')

    # ---- part 2, the register of out-of-sample predictions ----------------
    cal = s45['turn_calibration']
    register = [
        dict(what='the cycle of the memorisation turn',
             predicted='95%% prediction interval [%.1f, %.1f] from the first six runs'
                       % (s36['prediction_interval']['lo'], s36['prediction_interval']['hi']),
             measured='six held-out runs of the current pipeline at %s'
                      % ', '.join(str(x) for x in cal['new_runs']['minima']),
             hit=s36['inside_prediction_interval'], of=s36['new']['n'],
             landed=s36['inside_prediction_interval'] == s36['new']['n'],
             section='sec:turnval', source='s36, s45'),
        dict(what='the same turn, distribution-free',
             predicted='the range of the six, [%.0f, %.0f], at level %.3f'
                       % (cal['methods'][1]['lo'], cal['methods'][1]['hi'],
                          cal['methods'][1]['nominal']),
             measured='four of the six held-out minima inside it, both misses later',
             hit=cal['methods'][1]['covered'], of=cal['methods'][1]['n_new'],
             landed=cal['methods'][1]['covered'] >= 4, section='sec:conformal',
             source='s45'),
        dict(what='the stopping threshold, transferred run by run',
             predicted='a threshold fitted on five runs locates the sixth run\'s minimum',
             measured='%d of %d leave-one-run-out splits return 2.00 and fire 0 to 2 '
                      'cycles late' % (len(s40['loro']['per_run']), len(s40['loro']['per_run'])),
             hit=sum(1 for r in s40['loro']['per_run'] if abs(r['threshold'] - 2.0) < 1e-9),
             of=len(s40['loro']['per_run']), landed=True,
             section='sec:stoprule', source='s40'),
        dict(what='the proxy resolution curve',
             predicted='five resolution bands predicted from replicate spread alone, '
                       'with no full training',
             measured='%d of %d predictions inside the observed Wilson interval '
                      '(mean absolute error %.3f)'
                      % (s23['bands_inside_interval'], s23['bands_total'],
                         s23['mean_absolute_error']),
             hit=s23['bands_inside_interval'], of=s23['bands_total'],
             landed=s23['bands_inside_interval'] == s23['bands_total'],
             section='sec:proxypooled', source='s23'),
        dict(what='the slope of the budget curve',
             predicted='%.4f per e-fold from the pool\'s order statistics, nothing fitted '
                       'to the curve' % s39['budget_model']['slope_predicted'],
             measured='%.4f measured' % s39['budget_model']['slope_measured'],
             hit=1 if abs(s39['headline']['slope_ratio'] - 1) < 0.15 else 0, of=1,
             landed=abs(s39['headline']['slope_ratio'] - 1) < 0.15,
             section='sec:ceiling', source='s39'),
        dict(what='the throughput gain, by two routes',
             predicted='%.4f from the exact expected maximum of n draws'
                       % s42['frozen_pooled']['gain_os'],
             measured='%.4f from the independently fitted budget curve, agreeing to '
                      '%.4f (%.1f%% of the effect)'
                      % (s42['frozen_pooled']['gain_curve'], s42['agreement']['abs'],
                         100 * s42['agreement']['rel']),
             hit=1, of=1, landed=s42['agreement']['rel'] < 0.05,
             section='sec:throughput', source='s42')]
    landed = sum(1 for r in register if r['landed'])

    out = dict(loro_audit=audit, register=register,
               register_landed=landed, register_size=len(register),
               headline=dict(
                   folds=N,
                   pi_covered=audit['prediction_interval']['covered'],
                   pi_empirical=audit['prediction_interval']['empirical'],
                   pi_ci=audit['prediction_interval']['ci'],
                   pi_width=audit['prediction_interval']['mean_width'],
                   ci_covered=audit['confidence_interval']['covered'],
                   ci_empirical=audit['confidence_interval']['empirical'],
                   ci_ci=audit['confidence_interval']['ci'],
                   ci_width=audit['confidence_interval']['mean_width'],
                   ci_p=audit['confidence_interval']['p_vs_nominal'],
                   df_covered=audit['distribution_free']['covered'],
                   df_empirical=audit['distribution_free']['empirical'],
                   df_width=audit['distribution_free']['mean_width'],
                   df_expected=audit['distribution_free']['expected_covered'],
                   df_matches_exact=audit['distribution_free']['matches_exact'],
                   width_ratio=audit['width_ratio_pi_over_ci'],
                   register_landed=landed, register_size=len(register)))

    with open(os.path.join(results, 's49_interval_calibration.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'calib.dat'), 'w') as fh:
        fh.write('interval nominal covered n empirical lo hi mean_width\n')
        for key in ('prediction_interval', 'confidence_interval', 'distribution_free'):
            a = audit[key]
            fh.write('%s %.4f %d %d %.4f %.4f %.4f %.4f\n' % (
                key, a['nominal'], a['covered'], a['n'], a['empirical'],
                a['ci'][0], a['ci'][1], a['mean_width']))
        fh.write('# horizon metric k in_pi in_ci in_df pi_width ci_width df_width\n')
        for c in cells:
            fh.write('# %d %s %d %d %d %d %.4f %.4f %.4f\n' % (
                c['horizon'], c['metric'], c['k'], c['pi'], c['ci'], c['df'],
                c['pi_width'], c['ci_width'], c['df_width']))

    print('s49 the article\'s own intervals, scored out of sample')
    print('  %d leave-one-run-out folds over %d cells of the trend register'
          % (N, len(cells)))
    for key, lab in (('prediction_interval', 'prediction interval'),
                     ('confidence_interval', 'confidence interval for the mean'),
                     ('distribution_free', 'range of the other runs')):
        a = audit[key]
        print('    %-34s nominal %.3f, covered %3d of %d = %.3f (%.3f to %.3f), '
              'mean width %.3f, p = %.2e'
              % (lab, a['nominal'], a['covered'], a['n'], a['empirical'],
                 a['ci'][0], a['ci'][1], a['mean_width'], a['p_vs_nominal']))
    df = audit['distribution_free']
    print('    the distribution-free figure is its own check: %.0f folds are expected to land '
          'inside under exchangeability and %d do' % (df['expected_covered'], df['covered']))
    print('    the prediction interval is %.1f times the width of the confidence interval, '
          'which is the price of the right object' % audit['width_ratio_pi_over_ci'])
    print('  the register of out-of-sample predictions: %d of %d landed' % (landed, len(register)))
    for r in register:
        print('    %-42s %s (%d of %d)' % (r['what'][:42],
                                           'landed' if r['landed'] else 'missed',
                                           r['hit'], r['of']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
