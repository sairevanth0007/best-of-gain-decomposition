#!/usr/bin/env python3
"""An error budget for the one-epoch selection score.

Section 7.1 measures how often full training orders two of the 19 pooled models
as the one-epoch score does, and the agreement is a coin toss for pairs whose
scores differ by less than 0.01.  A reviewer can answer that with the obvious
alternative: full training is itself a noisy measurement, so part of that
disagreement is the criterion's and not the score's.  This script settles the
question, because the data needed are already in the project.

Table 4 reports the three-seed standard deviation of the final accuracy of
seven fully trained models (data/params_full.dat), which is the only
seed-replicate information the shipped data hold: pooled over them a single
seed has sigma_f = 0.0026 and the three-seed mean that every entry of
Table 21 reports has 0.0015.  An *oracle* proxy -- one that knows each model's
expected final accuracy exactly -- would still disagree with that measured
criterion, at the rate Phi(|d_full| / se) for each pair, where se is the
standard error of the measured difference: the in-batch reference cancels for a
pair inside one funnel and does not for a pair across two, so se is
sigma_f sqrt(2)/sqrt(3) within a funnel and 2 sigma_f/sqrt(3) across funnels.
Averaging that over the pairs gives the highest agreement any proxy could
reach against this criterion, and the gap between it and the measured agreement
is what the score itself costs.

The same pairs give a second, independent reading of the score's noise.  If the
score differs from the full-training ordering by a normal error of scale
sigma_e in score units, the agreement in a band of score gaps is
Phi(d / (sigma_e sqrt 2)); fitting that one parameter to the five measured
bands of Table 22 gives sigma_e without any candidate log.  Section 7.1
estimates the same quantity from the other end, as the spread of the score
among candidates of identical parameter count (sigma_w = 0.0490 over 2,418
candidates that were never trained in full).  The two estimates come from
disjoint data and neither is fitted to the other.

Reads data/proxy_pooled.dat, data/params_full.dat, data/scoreres.dat (all
shipped with the article) and the reports of s18 and s23.  Writes
analysis/results/s30_proxy_error_budget.json and data/errbudget.dat.

Used in Section 7.1 (sec:errbudget), its table, Fig. 16, the reporting
checklist, Appendix D and the threats section.
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf, wilson, binom_test

BANDS = [(0.00, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.04), (0.04, 1.00)]
SEEDS = 3


def _read(path):
    with open(path) as fh:
        hdr = fh.readline().split()
        return [dict(zip(hdr, ln.split())) for ln in fh if ln.strip()]


def run(results, data):
    models = _read(os.path.join(data, 'proxy_pooled.dat'))
    full = [float(r['full']) for r in models]
    proxy = [float(r['proxy']) for r in models]
    delta = [float(r['delta']) for r in models]
    batch = [r['batch'] for r in models]
    n = len(models)

    sds = [float(r['final_sd']) for r in _read(os.path.join(data, 'params_full.dat'))]
    sigma_seed = math.sqrt(sum(s * s for s in sds) / len(sds))
    sigma_mean = sigma_seed / math.sqrt(SEEDS)

    # the same pairs as s18: a pair tied on either quantity carries no ordering
    pairs = [(i, j) for i, j in itertools.combinations(range(n), 2)
             if delta[i] != delta[j] and proxy[i] != proxy[j]]
    ties = n * (n - 1) // 2 - len(pairs)

    def se(i, j):
        return sigma_mean * math.sqrt(2) if batch[i] == batch[j] else sigma_mean * 2

    def agrees(i, j):
        return (proxy[i] - proxy[j]) * (delta[i] - delta[j]) > 0

    # --- sigma_e calibrated on the five measured bands (one free parameter)
    measured = _read(os.path.join(data, 'scoreres.dat'))
    span = max(proxy) - min(proxy)
    obs_bands = []
    for r in measured:
        lo, hi = float(r['lo']), float(r['hi'])
        obs_bands.append(dict(lo=lo, hi=min(hi, span), n=int(r['n']),
                              agree=int(r['agree']), rate=int(r['agree']) / int(r['n'])))
    best = None
    s = 0.0005
    while s < 0.2:
        sse = sum(b['n'] * (norm_cdf(((b['lo'] + b['hi']) / 2) / (s * math.sqrt(2))) - b['rate']) ** 2
                  for b in obs_bands)
        if best is None or sse < best[1]:
            best = (s, sse)
        s += 0.0005
    sigma_e, sse = best
    s23 = json.load(open(os.path.join(results, 's23_score_noise.json')))
    sigma_w = s23['sigma_within']

    rows = []
    for lo, hi in BANDS:
        sel = [(i, j) for i, j in pairs if lo <= abs(proxy[i] - proxy[j]) < hi]
        a = sum(1 for i, j in sel if agrees(i, j))
        ceiling = sum(norm_cdf(abs(delta[i] - delta[j]) / se(i, j)) for i, j in sel) / len(sel)
        mid = (lo + min(hi, span)) / 2
        rows.append(dict(lo=lo, hi=hi, n=len(sel), agree=a, observed=a / len(sel),
                         wilson=wilson(a, len(sel)), oracle_ceiling=ceiling,
                         shortfall=ceiling - a / len(sel),
                         predicted_sigma_e=norm_cdf(mid / (sigma_e * math.sqrt(2))),
                         predicted_sigma_w=norm_cdf(mid / (sigma_w * math.sqrt(2))),
                         median_full_gap=sorted(abs(delta[i] - delta[j]) for i, j in sel)[len(sel) // 2]))

    a_all = sum(1 for i, j in pairs if agrees(i, j))
    ceil_all = sum(norm_cdf(abs(delta[i] - delta[j]) / se(i, j)) for i, j in pairs) / len(pairs)
    indist = sum(1 for i, j in pairs if abs(delta[i] - delta[j]) < 1.959963985 * se(i, j))

    out = dict(n_models=n, n_pairs=len(pairs), n_ties=ties,
               sigma_seed=sigma_seed, sigma_mean=sigma_mean, n_seeds=SEEDS,
               n_sd_models=len(sds),
               se_within=sigma_mean * math.sqrt(2), se_between=sigma_mean * 2,
               observed_all=a_all / len(pairs), observed_all_wilson=wilson(a_all, len(pairs)),
               oracle_all=ceil_all, shortfall_all=ceil_all - a_all / len(pairs),
               criterion_share_of_shortfall=(1 - ceil_all) / (1 - a_all / len(pairs)),
               indistinguishable=indist, indistinguishable_share=indist / len(pairs),
               sigma_e=sigma_e, sigma_e_sse=sse, sigma_w=sigma_w,
               sigma_ratio=sigma_e / sigma_w, bands=rows)

    with open(os.path.join(results, 's30_proxy_error_budget.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'errbudget.dat'), 'w') as fh:
        fh.write('lo hi n observed obs_lo obs_hi oracle pred_e pred_w\n')
        for r in rows:
            fh.write('%.3f %.3f %d %.5f %.5f %.5f %.5f %.5f %.5f\n' % (
                r['lo'], r['hi'], r['n'], r['observed'], r['wilson'][0], r['wilson'][1],
                r['oracle_ceiling'], r['predicted_sigma_e'], r['predicted_sigma_w']))

    print('s30 an error budget for the one-epoch score')
    print('  three-seed SD of full training over %d models: single seed %.5f, three-seed mean %.5f'
          % (len(sds), sigma_seed, sigma_mean))
    print('  standard error of a measured pair difference: %.5f within a funnel, %.5f across funnels'
          % (out['se_within'], out['se_between']))
    print('  %d comparable pairs (%d tied on the score or after full training)' % (len(pairs), ties))
    print('  score gap        n   observed            oracle ceiling   shortfall  pred sigma_e  pred sigma_w')
    for r in rows:
        hi = '%.2f' % r['hi'] if r['hi'] < 1 else ' all'
        print('  %.2f-%s  %3d   %.4f [%.3f,%.3f]   %.4f           %+.4f     %.4f        %.4f'
              % (r['lo'], hi, r['n'], r['observed'], r['wilson'][0], r['wilson'][1],
                 r['oracle_ceiling'], r['shortfall'], r['predicted_sigma_e'], r['predicted_sigma_w']))
    print('  over all pairs: observed %.4f, oracle ceiling %.4f, so the criterion accounts for '
          '%.1f%% of the disagreement' % (out['observed_all'], out['oracle_all'],
                                          100 * out['criterion_share_of_shortfall']))
    print('  pairs whose full-training difference is inside its own 95%% interval: %d of %d (%.1f%%)'
          % (indist, len(pairs), 100 * out['indistinguishable_share']))
    print('  score noise, calibrated on the five bands: sigma_e = %.4f (weighted SSE %.4f)'
          % (sigma_e, sse))
    print('  score noise from equal-size candidates (s23, no full training): sigma_w = %.4f'
          % sigma_w)
    print('  the two independent estimates differ by a factor of %.2f' % (sigma_w / sigma_e))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
