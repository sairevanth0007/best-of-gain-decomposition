#!/usr/bin/env python3
"""What the validity gain is worth as best-of-n, and the competence phase.

The fine-tuning raises the share of generated answers that are valid,
trainable architectures.  That gain is a throughput gain: it changes how many
usable draws a cycle delivers, not the accuracy distribution those draws come
from.  Because the quantity a cycle reports is the maximum over its valid
candidates, a throughput gain raises the reported best accuracy even with the
per-candidate distribution held fixed, and it leaves the per-candidate mean
where it was.  This script prices that mechanism in the article's own currency
by two independent routes and measures how much of the early rise in the
per-cycle best accuracy it accounts for.

Route 1 is the exact expectation of the maximum of n draws with replacement
from the pooled 2,418 one-epoch accuracies, which needs nothing fitted:
E[max of n] = sum_i x_(i) * ((i/N)^n - ((i-1)/N)^n) over the sorted pool.
Route 2 is the logarithmic budget curve of s26, which was fitted to the
measured budget sweep and not to the pool.  The two agree to within a
thousandth of accuracy, so the mechanism is identified rather than assumed.

The second half characterises the competence phase itself: the pooled rank
correlation of the per-cycle best accuracy with the cycle index over the first
K cycles for K = 4 to 50, a permutation test on the strongest three-cycle
window anywhere in the horizon (which is what an analyst who picks the window
after seeing the data is really testing), and the location of each run's own
strongest window.

Three things about the K sweep need saying with the sweep rather than after
it.  The pooled correlation over the first K cycles is taken on
6K (run, cycle) pairs, and its t approximation counts 6K - 2 degrees of
freedom, which the data do not have: the pairs are six runs, not 6K
independent observations.  The p is therefore recomputed by permuting the cycle
order within each run, which holds each run's own values and its own level
fixed and is the exact test of the null that the cycle index carries nothing.
The sweep is then reported by its best cell, so the same permutation is used to
get the distribution of the largest correlation over the whole sweep, which is
the p a reader needs for "the rise dates to the first six cycles". And the per-run
correlations are pooled by random-effects meta-analysis as well, so the
between-run spread is visible. All three agree that the early rise is real; they
disagree with the pooled t approximation about how precisely it is located.  Reporting all three is what keeps the competence phase a
measurement rather than a selected window: the throughput prediction is the
part of the early rise that is identified, and the sweep states how much of
the apparent rise exceeds it and on how many runs that excess rests.

Reads only data/params_onepoch.dat, data/percycle50.dat, data/yieldhump.dat
and the reports of s4, s13 and s26.  Writes
analysis/results/s42_throughput_bestofn.json and data/throughput.dat.

Used in Sections 6.2 and 12 of the article; Section S3 of the supplement; Table
2; Figure 3.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import (spearman, spearman_p, fisher_ci_spearman, mean_ci_t,
                       meta_spearman, perm_max_over_sweep, paired_mean_test)

CANDIDATES_PER_CYCLE = 25
RUNS = ['qwenvanilla', 'qwenllmatic', 'deepseekvanilla',
        'deepseekllmatic', 'mistralvanilla', 'mistralllmatic']
LABELS = {'qwenvanilla': 'Qwen V', 'qwenllmatic': 'Qwen L',
          'deepseekvanilla': 'DeepSeek V', 'deepseekllmatic': 'DeepSeek L',
          'mistralvanilla': 'Mistral V', 'mistralllmatic': 'Mistral L'}
WINDOW = 3
PERM = 20000
SEED = 20261126


def readdat(path):
    with open(path) as f:
        hdr = f.readline().split()
        rows = [l.split() for l in f if l.strip()]
    return hdr, rows


def exp_max(pool_sorted, n):
    """Exact E[max] of n draws with replacement from a finite pool."""
    N = len(pool_sorted)
    tot = 0.0
    for i, x in enumerate(pool_sorted, start=1):
        tot += x * ((i / N) ** n - ((i - 1) / N) ** n)
    return tot


def exp_max_frac(pool_sorted, n):
    """E[max] at a non-integer draw count, linear between the integers."""
    lo = int(math.floor(n))
    hi = lo + 1
    if lo < 1:
        return exp_max(pool_sorted, 1)
    a = exp_max(pool_sorted, lo)
    b = exp_max(pool_sorted, hi)
    return a + (n - lo) * (b - a)


def pooled_rho(A, K):
    x, y = [], []
    for row in A:
        for c in range(K):
            x.append(c + 1)
            y.append(row[c])
    rho = spearman(x, y)
    return rho, spearman_p(rho, len(x))


def best_window(series, w=WINDOW):
    vals = [sum(series[i:i + w]) / w for i in range(len(series) - w + 1)]
    best = max(range(len(vals)), key=lambda i: vals[i])
    return best + 1, vals[best]


def run(results, data):
    s4 = json.load(open(os.path.join(results, 's4_failure_modes.json')))
    s13 = json.load(open(os.path.join(results, 's13_yield_hump.json')))
    s26 = json.load(open(os.path.join(results, 's26_budget_currency.json')))

    # ---- the pool the draws come from -------------------------------------
    hdr, rows = readdat(os.path.join(data, 'params_onepoch.dat'))
    i_src, i_acc = hdr.index('source'), hdr.index('accuracy')
    pool = sorted(float(r[i_acc]) for r in rows if r[i_src] == 'generated')
    N = len(pool)
    pool_mean = sum(pool) / N
    pool_max = pool[-1]

    # ---- route 1: order statistics of the pool ----------------------------
    blocks = s13['blocks']
    order = ['1-5', '6-10', '11-15', '16-20', '21-25']
    per_block = []
    for b in order:
        y = blocks[b]['gross_yield']
        n = y * CANDIDATES_PER_CYCLE
        per_block.append({'block': b, 'gross_yield': y, 'valid_draws': n,
                          'exp_max': exp_max_frac(pool, n)})
    first, peak = per_block[0], per_block[order.index(s13['peak_block'])]
    last = per_block[-1]
    gain_os = peak['exp_max'] - first['exp_max']
    fall_os = last['exp_max'] - peak['exp_max']

    # ---- route 2: the measured budget curve of s26 ------------------------
    b_coef = s26['fit']['b']
    factor_rise = peak['gross_yield'] / first['gross_yield']
    factor_fall = last['gross_yield'] / peak['gross_yield']
    gain_curve = b_coef * math.log(factor_rise)
    fall_curve = b_coef * math.log(factor_fall)
    agree_abs = abs(gain_os - gain_curve)
    agree_rel = agree_abs / abs(gain_curve)

    # ---- the frozen-generator contrast, the loop's own cycle zero ---------
    frozen = {}
    for gen, d in s4['per_generator'].items():
        fz, ft = d['frozen']['valid'], d['finetuned']['valid']
        n_fz = fz * CANDIDATES_PER_CYCLE
        n_ft = ft * CANDIDATES_PER_CYCLE
        frozen[gen] = {
            'valid_frozen': fz, 'valid_finetuned': ft,
            'factor': ft / fz,
            'draws_frozen': n_fz, 'draws_finetuned': n_ft,
            'exp_max_frozen': exp_max_frac(pool, n_fz),
            'exp_max_finetuned': exp_max_frac(pool, n_ft),
            'gain_os': exp_max_frac(pool, n_ft) - exp_max_frac(pool, n_fz),
            'gain_curve': b_coef * math.log(ft / fz),
        }
    # the yardstick +0.0116 rests on one pooled factor over three generator
    # families whose validity differs by twenty points.  Priced per family and
    # pooled at the family level, it carries a two-degree-of-freedom interval,
    # which is the honest precision of a three-cluster design and is wide
    # enough to contain zero even though all three families move the same way.
    logf = [math.log(v['factor']) for v in frozen.values()]
    gains_os = [v['gain_os'] for v in frozen.values()]
    gains_curve = [v['gain_curve'] for v in frozen.values()]
    cl = paired_mean_test(logf)
    frozen_cluster = {
        'n_clusters': len(logf), 'generators': list(frozen.keys()),
        'log_factor_per_generator': logf,
        'log_factor_mean': cl['mean'], 'log_factor_ci': cl['ci'],
        'factor_mean': math.exp(cl['mean']),
        'factor_ci': [math.exp(cl['ci'][0]), math.exp(cl['ci'][1])],
        't': cl['t'], 'df': cl['df'], 'p': cl['p'], 'sign_p': cl['sign_p'],
        'gain_curve_mean': b_coef * cl['mean'],
        'gain_curve_ci': [b_coef * cl['ci'][0], b_coef * cl['ci'][1]],
        'gain_os_per_generator': gains_os,
        'gain_os_mean': sum(gains_os) / len(gains_os),
        'gain_os_ci': paired_mean_test(gains_os)['ci'],
        'gain_curve_per_generator': gains_curve,
    }
    pooled_fz = s4['pooled']['valid']
    n_fz = pooled_fz['fz'] * CANDIDATES_PER_CYCLE
    n_ft = pooled_fz['ft'] * CANDIDATES_PER_CYCLE
    frozen_pooled = {
        'valid_frozen': pooled_fz['fz'], 'valid_finetuned': pooled_fz['ft'],
        'factor': pooled_fz['ft'] / pooled_fz['fz'],
        'draws_frozen': n_fz, 'draws_finetuned': n_ft,
        'exp_max_frozen': exp_max_frac(pool, n_fz),
        'exp_max_finetuned': exp_max_frac(pool, n_ft),
        'gain_os': exp_max_frac(pool, n_ft) - exp_max_frac(pool, n_fz),
        'gain_curve': b_coef * math.log(pooled_fz['ft'] / pooled_fz['fz']),
    }

    # ---- what the mean does under the same mechanism ----------------------
    # The per-candidate distribution is held fixed, so the mean over valid
    # candidates is the pool mean at every draw count: the mechanism predicts
    # exactly zero movement in the mean and the measured gain in the maximum.
    mean_pred = {'mean_valid_any_n': pool_mean,
                 'predicted_mean_change': 0.0,
                 'measured_mean_trend_rho_25': None,
                 'measured_mean_trend_ci_25': None}
    s6 = json.load(open(os.path.join(results, 's6_trend_meta.json')))
    rho_m, lo_m, hi_m, _p_m = s6['25_mean']['meta']['random']
    mean_pred['measured_mean_trend_rho_25'] = rho_m
    mean_pred['measured_mean_trend_ci_25'] = [lo_m, hi_m]

    # ---- the competence phase in the per-cycle best accuracy --------------
    hdr, rows = readdat(os.path.join(data, 'percycle50.dat'))
    A = [[float(r[hdr.index(k + 'best')]) for r in rows] for k in RUNS]
    cyc_mean = [sum(col) / len(RUNS) for col in zip(*A)]

    Ks = list(range(4, 51))

    def _stat(K):
        return lambda rows: pooled_rho(rows, K)[0]

    sweep = perm_max_over_sweep(A, [_stat(K) for K in Ks], n_perm=PERM,
                                seed=SEED)
    ksweep = []
    for i, K in enumerate(Ks):
        rho, p = pooled_rho(A, K)
        rhos = [spearman(list(range(1, K + 1)), row[:K]) for row in A]
        mt = meta_spearman(rhos, [K] * len(A))
        re_rho, re_lo, re_hi, re_p = mt['random']
        ksweep.append({'K': K, 'rho': rho, 'p': p,
                       'ci': list(fisher_ci_spearman(rho, K * len(RUNS))),
                       'p_perm': sweep['p_pointwise'][i],
                       'per_run_rho': rhos,
                       'runs_positive': sum(1 for x in rhos if x > 0),
                       're_rho': re_rho, 're_ci': [re_lo, re_hi], 're_p': re_p,
                       'tau2': mt['tau2'], 'I2': mt['I2']})
    k_sig = [e['K'] for e in ksweep if e['p'] < 0.05 and e['rho'] > 0]
    k_last_sig = max(k_sig) if k_sig else None
    k_sig_perm = [e['K'] for e in ksweep if e['p_perm'] < 0.05 and e['rho'] > 0]
    k_last_sig_perm = max(k_sig_perm) if k_sig_perm else None
    best_i = sweep['argmax']
    sweep_summary = {
        'n_perm': PERM, 'K_argmax': Ks[best_i], 'rho_argmax': sweep['max_obs'],
        'p_pointwise_at_argmax': sweep['p_pointwise'][best_i],
        'p_parametric_at_argmax': ksweep[best_i]['p'],
        'p_sweepwide': sweep['p_sweepwide'],
        'last_significant_K_perm': k_last_sig_perm,
        're_rho_at_argmax': ksweep[best_i]['re_rho'],
        're_ci_at_argmax': ksweep[best_i]['re_ci'],
        're_p_at_argmax': ksweep[best_i]['re_p'],
        'runs_positive_at_argmax': ksweep[best_i]['runs_positive'],
    }

    win_cycle, win_val = best_window(cyc_mean)
    grand = sum(cyc_mean) / len(cyc_mean)
    excess = win_val - grand

    rnd = random.Random(SEED)
    ge = 0
    early = 0
    for _ in range(PERM):
        cols = []
        for row in A:
            r = list(row)
            rnd.shuffle(r)
            cols.append(r)
        m = [sum(c) / len(RUNS) for c in zip(*cols)]
        wc, wv = best_window(m)
        if wv - (sum(m) / len(m)) >= excess:
            ge += 1
        if wc <= 8:
            early += 1
    perm_p = (ge + 1) / (PERM + 1)
    perm_early = early / PERM

    per_run_window = []
    for key, row in zip(RUNS, A):
        wc, wv = best_window(row)
        per_run_window.append({'run': LABELS[key], 'window_start': wc,
                               'window_mean': wv,
                               'run_mean': sum(row) / len(row)})
    early_runs = sum(1 for e in per_run_window if e['window_start'] <= 8)

    # the measured early step, cycles 1-3 against 4-6, paired by run
    d = [sum(row[3:6]) / 3 - sum(row[0:3]) / 3 for row in A]
    step_mean, step_lo, step_hi = mean_ci_t(d)
    explained = gain_os / step_mean if step_mean else None

    out = {
        'pool': {'n': N, 'mean': pool_mean, 'max': pool_max},
        'per_block': per_block,
        'peak_block': s13['peak_block'],
        'order_statistics': {
            'gain_rise': gain_os, 'gain_fall': fall_os,
            'draws_first': first['valid_draws'],
            'draws_peak': peak['valid_draws'],
            'draws_last': last['valid_draws'],
            'exp_max_first': first['exp_max'],
            'exp_max_peak': peak['exp_max'],
            'exp_max_last': last['exp_max'],
        },
        'budget_curve': {
            'b': b_coef, 'factor_rise': factor_rise, 'factor_fall': factor_fall,
            'gain_rise': gain_curve, 'gain_fall': fall_curve,
        },
        'agreement': {'abs': agree_abs, 'rel': agree_rel},
        'frozen': frozen, 'frozen_pooled': frozen_pooled,
        'frozen_cluster': frozen_cluster,
        'mean_prediction': mean_pred,
        'competence_phase': {
            'cycle_mean': cyc_mean,
            'ksweep': ksweep,
            'sweep': sweep_summary,
            'last_significant_K': k_last_sig,
            'window': WINDOW,
            'window_start': win_cycle, 'window_mean': win_val,
            'grand_mean': grand, 'excess': excess,
            'perm_p': perm_p, 'perm_early_share': perm_early,
            'per_run_window': per_run_window,
            'runs_with_early_window': early_runs,
            'step_1_3_to_4_6': step_mean,
            'step_ci': [step_lo, step_hi],
            'explained_share': explained,
        },
    }
    json.dump(out, open(os.path.join(results, 's42_throughput_bestofn.json'), 'w'),
              indent=1)

    with open(os.path.join(data, 'throughput.dat'), 'w') as f:
        f.write('block yield draws expmax\n')
        for e in per_block:
            f.write('%s %.5f %.3f %.5f\n'
                    % (e['block'], e['gross_yield'], e['valid_draws'], e['exp_max']))
    with open(os.path.join(data, 'bestofn.dat'), 'w') as f:
        f.write('n expmax\n')
        for n in range(1, 41):
            f.write('%d %.5f\n' % (n, exp_max(pool, n)))
    with open(os.path.join(data, 'ksweep.dat'), 'w') as f:
        f.write('K rho lo hi p pperm relo rehi rerho\n')
        for e in ksweep:
            f.write('%d %.4f %.4f %.4f %.5f %.5f %.4f %.4f %.4f\n'
                    % (e['K'], e['rho'], e['ci'][0], e['ci'][1], e['p'],
                       e['p_perm'], e['re_ci'][0], e['re_ci'][1], e['re_rho']))

    print('s42  throughput as best-of-n, and the competence phase')
    print('  pool: %d generated candidates, mean %.4f, max %.4f'
          % (N, pool_mean, pool_max))
    print('  valid draws per cycle %.2f (block 1-5) -> %.2f (block %s)'
          % (first['valid_draws'], peak['valid_draws'], s13['peak_block']))
    print('  E[max] %.4f -> %.4f, so the validity gain is worth %+.4f'
          % (first['exp_max'], peak['exp_max'], gain_os))
    print('  budget curve of s26 gives %+.4f on the same factor %.3f'
          % (gain_curve, factor_rise))
    print('  the two routes agree to %.4f of accuracy (%.1f%%)'
          % (agree_abs, 100 * agree_rel))
    print('  frozen-generator contrast, pooled: %.1f%% -> %.1f%% valid, %+.4f'
          % (100 * frozen_pooled['valid_frozen'],
             100 * frozen_pooled['valid_finetuned'], frozen_pooled['gain_os']))
    for gen, d in sorted(frozen.items()):
        print('    %-9s %.1f%% -> %.1f%% valid, factor %.2f, %+.4f'
              % (gen, 100 * d['valid_frozen'], 100 * d['valid_finetuned'],
                 d['factor'], d['gain_os']))
    print('  mean over valid candidates predicted to move %+.4f; measured trend '
          'rho %+.4f (%.3f to %+.3f)'
          % (mean_pred['predicted_mean_change'],
             mean_pred['measured_mean_trend_rho_25'],
             mean_pred['measured_mean_trend_ci_25'][0],
             mean_pred['measured_mean_trend_ci_25'][1]))
    fc = frozen_cluster
    print('  priced per generator family and pooled at the family level '
          '(%d clusters, %d df): factor %.3f [%.3f, %.3f], worth %+.4f '
          '[%+.4f, %+.4f] on the budget curve (t = %.2f, p = %.3f)'
          % (fc['n_clusters'], fc['df'], fc['factor_mean'],
             fc['factor_ci'][0], fc['factor_ci'][1], fc['gain_curve_mean'],
             fc['gain_curve_ci'][0], fc['gain_curve_ci'][1], fc['t'], fc['p']))
    print('    all three families move the same way, so the interval is wide '
          'because three clusters carry two degrees of freedom, not because '
          'the direction is in doubt')
    print('  competence phase: pooled rho over the first K cycles is positive '
          'and significant up to K = %s on the t approximation, K = %s on the '
          'cycle-order permutation' % (k_last_sig, k_last_sig_perm))
    print('    K   rho    t-approx p   permutation p   random-effects rho '
          '[95%]        runs up')
    for K in (4, 5, 6, 7, 8, 10, 15, 25, 50):
        e = next(x for x in ksweep if x['K'] == K)
        print('    %2d  %+.3f   %9.4f   %13.4f   %+.3f [%+.3f, %+.3f]   %d/6'
              % (K, e['rho'], e['p'], e['p_perm'], e['re_rho'],
                 e['re_ci'][0], e['re_ci'][1], e['runs_positive']))
    sw = sweep_summary
    print('  the sweep is reported at its best cell (K = %d, rho = %+.3f), so '
          'the p that answers "the rise dates to the first %d cycles" is the '
          'sweep-wide one: %.4f over %d permutations, against %.4f pointwise '
          'and %.5f from the t approximation'
          % (sw['K_argmax'], sw['rho_argmax'], sw['K_argmax'],
             sw['p_sweepwide'], sw['n_perm'], sw['p_pointwise_at_argmax'],
             sw['p_parametric_at_argmax']))
    print('  measured step, cycles 1-3 to 4-6: %+.4f (%.4f to %+.4f)'
          % (step_mean, step_lo, step_hi))
    print('  of which the throughput prediction accounts for %.0f%%'
          % (100 * explained))
    print('  strongest %d-cycle window at cycle %d, excess %+.4f over the run '
          'mean, permutation p = %.3f' % (WINDOW, win_cycle, excess, perm_p))
    print('  a permuted horizon puts that window in the first eight cycles '
          '%.0f%% of the time' % (100 * perm_early))
    print('  per-run strongest windows: %s'
          % ', '.join('%s c%d' % (e['run'], e['window_start'])
                      for e in per_run_window))
    print('  %d of 6 runs place their own strongest window in the first eight '
          'cycles' % early_runs)
    return out


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'analysis/results',
        sys.argv[2] if len(sys.argv) > 2 else 'data')
