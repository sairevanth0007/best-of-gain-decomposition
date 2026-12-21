#!/usr/bin/env python3
"""What the null results accept, not only what they fail to reject.

Every null result of the article is reported with an interval, which says that
zero is not excluded.  The complementary statement, which an interval does not
make explicit, is the largest effect that *is* excluded.  This script runs two
one-sided tests (TOST) against symmetric equivalence bounds on the pooled trend
estimates and on the pooled proxy correlation, and reports for each the
smallest bound that is rejected at the 5% level.  It also measures whether the
held-out loss carries any information about the quality of the candidates
generated in the same cycle, which is what makes stopping at the turning point
nearly free.

Reads only analysis/results/s6_trend_meta.json, s7_proxy_pooled.json,
s1_heldout_trajectory.json and data/percycle50.dat.  Writes
analysis/results/s15_equivalence.json.

Used in Sections 7.1 and 7.2 of the article; Section S15.1 of the supplement.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf, spearman, meta_spearman

KEYS = [('25_best', 'best accuracy, 25 cycles'),
        ('25_yield', 'yield, 25 cycles'),
        ('25_mean', 'mean accuracy, 25 cycles'),
        ('25_median', 'median accuracy, 25 cycles'),
        ('50_best', 'best accuracy, 50 cycles')]
RUNS = [('Qwen V', 'qwenvanilla'), ('Qwen L', 'qwenllmatic'),
        ('DeepSeek V', 'deepseekvanilla'), ('DeepSeek L', 'deepseekllmatic'),
        ('Mistral V', 'mistralvanilla'), ('Mistral L', 'mistralllmatic')]


def z_of(rho):
    rho = max(-0.999999, min(0.999999, rho))
    return 0.5 * math.log((1 + rho) / (1 - rho))


def tost(zest, se, bound):
    b = z_of(bound)
    return max(1 - norm_cdf((zest + b) / se), norm_cdf((zest - b) / se))


def smallest_bound(zest, se, alpha=0.05):
    lo, hi = 1e-4, 0.999
    for _ in range(200):
        mid = (lo + hi) / 2
        if tost(zest, se, mid) < alpha:
            hi = mid
        else:
            lo = mid
    return hi


def pooled_z_se(entry):
    zs = [z_of(r) for r in entry['rhos']]
    vs = [1.06 / (n - 3) for n in entry['ns']]
    t2 = entry['meta']['tau2']
    w = [1.0 / (v + t2) for v in vs]
    z = sum(wi * zi for wi, zi in zip(w, zs)) / sum(w)
    return z, math.sqrt(1.0 / sum(w))


def run(results, data):
    s6 = json.load(open(os.path.join(results, 's6_trend_meta.json')))
    s7 = json.load(open(os.path.join(results, 's7_proxy_pooled.json')))
    s1 = json.load(open(os.path.join(results, 's1_heldout_trajectory.json')))
    out = {'tost': {}}
    for key, lab in KEYS:
        z, se = pooled_z_se(s6[key])
        out['tost'][key] = dict(label=lab, rho=math.tanh(z),
                                bound=smallest_bound(z, se),
                                p_at_02=tost(z, se, 0.2),
                                p_at_03=tost(z, se, 0.3))
    r, n = s7['rho_delta'], s7['n']
    z, se = z_of(r), math.sqrt(1.06 / (n - 3))
    out['tost']['proxy_pooled'] = dict(
        label='one-epoch score against full training, 19 models',
        rho=r, bound=smallest_bound(z, se), p_at_02=tost(z, se, 0.2),
        p_at_03=tost(z, se, 0.3))

    # does the held-out loss say anything about the candidates of the cycle?
    with open(os.path.join(data, 'percycle50.dat')) as f:
        hdr = f.readline().split()
        rows = [[float(x) for x in l.split()] for l in f if l.strip()]
    col = {h: i for i, h in enumerate(hdr)}
    best = {lab: [r_[col[p + 'best']] for r_ in rows] for lab, p in RUNS}
    H = {lab: [s1['per_run'][lab]['H'][str(c)] for c in range(1, 51)]
         for lab, _ in RUNS}
    P = {lab: [s1['per_run'][lab]['P'][str(c)] for c in range(1, 51)]
         for lab, _ in RUNS}
    out['decoupling'] = {}
    for name, series in [('H', H),
                         ('H/P', {k: [a / b for a, b in zip(H[k], P[k])] for k in H})]:
        rhos = [spearman(series[lab], best[lab]) for lab, _ in RUNS]
        m = meta_spearman(rhos, [50] * len(RUNS))
        z, se = z_of(m['random'][0]), (z_of(m['random'][2]) - z_of(m['random'][1])) / (2 * 1.959963985)
        out['decoupling'][name] = dict(
            per_run=rhos, rho=m['random'][0], ci=[m['random'][1], m['random'][2]],
            p=m['random'][3], I2=m['I2'], bound=smallest_bound(z, se),
            p_at_02=tost(z, se, 0.2), p_at_03=tost(z, se, 0.3))

    # what a protocol with checkpoints only at cycles 25 and 50 would have seen
    det = [k for k, v in s1['per_run'].items() if v['rise_25_to_last_pct'] > 0]
    under = [v['rise_min_to_last_pct'] - v['rise_25_to_last_pct']
             for v in s1['per_run'].values()]
    out['sparse_checkpoints'] = dict(
        n_runs=len(s1['per_run']), n_detected=len(det), detected=det,
        underestimate=under,
        underestimate_mean=sum(under) / len(under),
        underestimate_min=min(under), underestimate_max=max(under))

    with open(os.path.join(results, 's15_equivalence.json'), 'w') as f:
        json.dump(out, f, indent=1)

    print('S15  equivalence bounds of the main null results')
    for key in list(out['tost']):
        v = out['tost'][key]
        print('  %-48s rho = %+.3f, equivalent to zero within +/-%.3f '
              '(TOST p < 0.05); p at |rho| = 0.3 is %.4f'
              % (v['label'], v['rho'], v['bound'], v['p_at_03']))
    print('  the held-out loss against the best accuracy of the same cycle '
          '(6 runs, 50 cycles):')
    for name, v in out['decoupling'].items():
        print('    %-4s pooled rho = %+.3f [%+.3f, %+.3f], p = %.3f, I2 = %.0f%%, '
              'equivalent within +/-%.3f (p at |rho| = 0.3 is %.4f)'
              % (name, v['rho'], v['ci'][0], v['ci'][1], v['p'], v['I2'],
                 v['bound'], v['p_at_03']))
        print('         per run %s' % ' '.join('%+.3f' % x for x in v['per_run']))
    sc = out['sparse_checkpoints']
    print('  a protocol with checkpoints only at cycles 25 and 50 sees the rise '
          'in %d of %d runs' % (sc['n_detected'], sc['n_runs']))
    print('    and understates it by %.1f to %.1f percentage points '
          '(mean %.1f)' % (sc['underestimate_min'], sc['underestimate_max'],
                           sc['underestimate_mean']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
