#!/usr/bin/env python3
"""Do the six held-out trajectories have a common shape?

Section 5.3 reports that each of the six 50-cycle runs has a minimum of the
start-of-cycle held-out loss and rises monotonically after it, and that the
cycle of the minimum ranges from 18 to 35 and the depth of the minimum from
0.032 to 0.048.  Those two run-specific numbers are the only thing that
separates the runs: rescaling the cycle axis by the cycle of the minimum and
the loss axis by the loss at the minimum puts the six curves on top of each
other.

The script measures that.  It interpolates every run onto a grid of
t = cycle / cycle_min, reports the coefficient of variation across the six runs
at each t against the coefficient of variation of the raw loss over the same
cycles, fits the one-parameter rise H/H_min = 1 + k (t - 1) over the band in
which all six runs have data, and tests the resulting curve out of sample on
the six monitored-loop runs of Section 5.7, which come from a different
pipeline and are not used in the fit.  The naive forecast -- no rise after the
minimum -- is the comparison.

Reads only data/htraj50.dat, data/htraj_min.dat, data/htraj_monitored.dat and
analysis/results/s1_heldout_trajectory.json (all shipped with the article).
Writes analysis/results/s19_trajectory_collapse.json and data/collapse.dat.

Used in Section 5.3 (sec:collapse) and Section 5.4.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RUNS = [('Qwen_V', 'qwen_vanilla'), ('Qwen_L', 'qwen_llmatic'),
        ('DeepSeek_V', 'deepseek_vanilla'), ('DeepSeek_L', 'deepseek_llmatic'),
        ('Mistral_V', 'mistral_vanilla'), ('Mistral_L', 'mistral_llmatic')]
GRID = [0.5 + 0.05 * i for i in range(19)]      # 0.50 to 1.40
TFIT = 1.4                                       # all six runs reach this t
NC = 50


def _tab(path):
    rows = [l.split() for l in open(path) if l.strip()]
    return rows[0], rows[1:]


def _interp(series, c):
    """linear interpolation of a 1-indexed per-cycle series at a real cycle c"""
    c = max(1.0, min(float(NC), c))
    j = int(math.floor(c))
    if j >= NC:
        return series[NC - 1]
    t = c - j
    return (1 - t) * series[j - 1] + t * series[j]


def run(results, data):
    hdr, rows = _tab(os.path.join(data, 'htraj50.dat'))
    H = {k: [float(r[hdr.index(k + '_H')]) for r in rows] for _, k in RUNS}
    mh, mr = _tab(os.path.join(data, 'htraj_min.dat'))
    cmin = {r[0]: int(r[mh.index('probe_cycle_min')]) for r in mr}

    # the collapse
    curve, raw = [], []
    for g in GRID:
        vals = [_interp(H[k], g * cmin[lab]) / H[k][cmin[lab] - 1]
                for lab, k in RUNS]
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        curve.append({'t': g, 'mean': m, 'sd': sd, 'cv': sd / m,
                      'min': min(vals), 'max': max(vals)})
    lo_c = min(cmin.values())
    for c in range(lo_c, NC + 1):
        vals = [H[k][c - 1] for _, k in RUNS]
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        raw.append(sd / m)
    band = [p for p in curve if 0.8 <= p['t'] <= TFIT]
    cv_norm = sum(p['cv'] for p in band) / len(band)
    cv_raw = sum(raw) / len(raw)

    # the one-parameter rise, fitted where all six runs have data
    X, Y, ks = [], [], {}
    for lab, k in RUNS:
        cm = cmin[lab]
        hm = H[k][cm - 1]
        xs = [c / cm - 1.0 for c in range(cm, NC + 1) if c / cm <= TFIT]
        ys = [H[k][c - 1] / hm - 1.0 for c in range(cm, NC + 1) if c / cm <= TFIT]
        ks[lab] = sum(a * b for a, b in zip(xs, ys)) / sum(a * a for a in xs)
        X += xs
        Y += ys
    kk = sum(a * b for a, b in zip(X, Y)) / sum(a * a for a in X)
    # the same fit over every post-minimum cycle, which runs out to t = 2.8 for
    # the two earliest minima: it is smaller, so the rise is sublinear in t.
    Xf, Yf = [], []
    for lab, k in RUNS:
        cm = cmin[lab]
        hm = H[k][cm - 1]
        Xf += [c / cm - 1.0 for c in range(cm, NC + 1)]
        Yf += [H[k][c - 1] / hm - 1.0 for c in range(cm, NC + 1)]
    kf = sum(a * b for a, b in zip(Xf, Yf)) / sum(a * a for a in Xf)
    n = len(X)
    sse = sum((b - kk * a) ** 2 for a, b in zip(X, Y))
    sxx = sum(a * a for a in X)
    sek = math.sqrt(sse / (n - 1) / sxx)
    r2 = 1 - sse / sum(b * b for b in Y)

    # out of sample: the monitored-loop runs
    mdh, mdr = _tab(os.path.join(data, 'htraj_monitored.dat'))
    oos = []
    for r in mdr:
        arm = r[mdh.index('arm')]
        cm = int(r[mdh.index('cycle_min')])
        hmin = float(r[mdh.index('H_min')])
        h50 = float(r[mdh.index('H_50')])
        t = NC / cm
        obs = h50 / hmin
        pred = 1 + kk * (t - 1)
        oos.append({'arm': arm, 'seed': r[mdh.index('seed')], 'cycle_min': cm,
                    't': t, 'observed': obs, 'predicted': pred,
                    'extrapolated': t > TFIT,
                    'err_pct': 100 * (obs - pred) / pred,
                    'naive_err_pct': 100 * (obs - 1.0)})
    def summ(sel):  # noqa: E306
        s = [o for o in oos if sel(o)]
        if not s:
            return None
        return {'n': len(s),
                'mean_abs_err_pct': sum(abs(o['err_pct']) for o in s) / len(s),
                'max_abs_err_pct': max(abs(o['err_pct']) for o in s),
                'mean_abs_naive_pct': sum(abs(o['naive_err_pct']) for o in s) / len(s),
                'max_abs_naive_pct': max(abs(o['naive_err_pct']) for o in s)}

    out = {'cycle_min': cmin,
           'H_min': {lab: H[k][cmin[lab] - 1] for lab, k in RUNS},
           'curve': curve,
           'collapse': {'cv_normalised_mean': cv_norm,
                        'cv_normalised_max': max(p['cv'] for p in band),
                        'cv_raw_mean': cv_raw, 'cv_raw_max': max(raw),
                        'raw_cycles': [lo_c, NC],
                        'reduction': cv_raw / cv_norm,
                        'band': [0.8, TFIT]},
           'rise': {'k': kk, 'ci': [kk - 1.959963985 * sek, kk + 1.959963985 * sek],
                    'n_points': n, 'r2_through_origin': r2,
                    'per_run_k': ks,
                    'per_run_k_range': [min(ks.values()), max(ks.values())],
                    't_max_fitted': TFIT,
                    'k_all_cycles': kf, 't_max_all': max(Xf) + 1.0,
                    'sublinear_ratio': kf / kk},
           'milestones': {('%.1f' % p['t']): {'mean': p['mean'], 'sd': p['sd'],
                                              'min': p['min'], 'max': p['max']}
                          for p in curve if abs(p['t'] * 10 - round(p['t'] * 10)) < 1e-9
                          and abs(round(p['t'] * 10) % 1) < 1e-9
                          and round(p['t'] * 100) % 10 == 0},
           'out_of_sample': {'runs': oos, 'all': summ(lambda o: True),
                             'plain': summ(lambda o: o['arm'] == 'plain'),
                             'monitored': summ(lambda o: o['arm'] == 'monitored'),
                             'within_band': summ(lambda o: not o['extrapolated']),
                             'extrapolated': summ(lambda o: o['extrapolated'])}}

    os.makedirs(results, exist_ok=True)
    json.dump(out, open(os.path.join(results, 's19_trajectory_collapse.json'), 'w'),
              indent=1)
    with open(os.path.join(data, 'collapse.dat'), 'w') as fh:
        fh.write('t mean sd lo hi cv ' +
                 ' '.join(lab for lab, _ in RUNS) + '\n')
        for p in curve:
            per = [_interp(H[k], p['t'] * cmin[lab]) / H[k][cmin[lab] - 1]
                   for lab, k in RUNS]
            fh.write('%.2f %.5f %.5f %.5f %.5f %.5f %s\n'
                     % (p['t'], p['mean'], p['sd'], p['min'], p['max'], p['cv'],
                        ' '.join('%.5f' % v for v in per)))

    co, ri = out['collapse'], out['rise']
    print('s19 collapse of the held-out trajectories')
    print('  rescaling by (cycle_min, H_min) only; cycle_min %d to %d, '
          'H_min %.4f to %.4f'
          % (min(cmin.values()), max(cmin.values()),
             min(out['H_min'].values()), max(out['H_min'].values())))
    print('  spread across the six runs over %.1f <= t <= %.1f: '
          'CV %.4f (max %.4f) rescaled against %.4f (max %.4f) raw over '
          'cycles %d-%d, a factor of %.1f'
          % (co['band'][0], co['band'][1], co['cv_normalised_mean'],
             co['cv_normalised_max'], co['cv_raw_mean'], co['cv_raw_max'],
             co['raw_cycles'][0], co['raw_cycles'][1], co['reduction']))
    for p in curve:
        if round(p['t'] * 100) % 10 == 0 and p['t'] >= 0.8:
            print('    t=%.1f: H/H_min = %.4f +/- %.4f  [%.4f, %.4f]'
                  % (p['t'], p['mean'], p['sd'], p['min'], p['max']))
    print('  one-parameter rise H/H_min = 1 + k (t-1), fitted for t <= %.1f: '
          'k = %.4f [%.4f, %.4f], R2 = %.4f, per-run k %.3f to %.3f'
          % (ri['t_max_fitted'], ri['k'], ri['ci'][0], ri['ci'][1],
             ri['r2_through_origin'], ri['per_run_k_range'][0],
             ri['per_run_k_range'][1]))
    print('    over every post-minimum cycle (out to t = %.1f) the same fit '
          'gives k = %.4f, %.0f%% of the within-band value, so the rise is '
          'sublinear and the band is where the law holds'
          % (ri['t_max_all'], ri['k_all_cycles'], 100 * ri['sublinear_ratio']))
    oo = out['out_of_sample']
    print('  out of sample on the six monitored-loop runs (different pipeline):')
    for o in oo['runs']:
        print('    %-9s seed %s: t=%.2f observed %.4f predicted %.4f (%+.2f%%)%s'
              % (o['arm'], o['seed'], o['t'], o['observed'], o['predicted'],
                 o['err_pct'], '  extrapolated' if o['extrapolated'] else ''))
    for nm in ('within_band', 'extrapolated', 'plain', 'monitored', 'all'):
        s = oo[nm]
        if s is None:
            continue
        print('    %-12s mean |error| %.2f%% (max %.2f%%) against %.2f%% '
              '(max %.2f%%) for a no-rise forecast'
              % (nm, s['mean_abs_err_pct'], s['max_abs_err_pct'],
                 s['mean_abs_naive_pct'], s['max_abs_naive_pct']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
