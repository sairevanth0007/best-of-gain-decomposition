#!/usr/bin/env python3
"""Does the per-cycle output change in any way, monotone or not?

The trend tests of Section 5 and the record test of Section 5.1 are both blind
to a run that improves and degrades within the same horizon.  This script adds
three distribution-free checks that are not: a Kruskal-Wallis test of the best
one-epoch accuracy across five ten-cycle blocks of each 50-cycle run, combined
over the runs with Fisher's method; the lag-1 autocorrelation of the same
series, which a loop with momentum would raise; and a Wald-Wolfowitz runs test.
The net change between the two halves of the horizon is reported with an
interval.  The same block test on the held-out loss of the same runs is the
positive control: it shows that the test resolves a change of the size this
design can produce.

Reads only data/percycle50.dat and analysis/results/s1_heldout_trajectory.json.
Writes analysis/results/s12_stationarity.json and data/blockbest.dat.

Used in Sections S7.1 and S15.1 of the supplement.
"""
import json, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import (chi2_cdf, norm_cdf, mean_ci_t, sign_test, holm,
                       brown_combination)

RUNS = [('Qwen V', 'qwenvanilla'), ('Qwen L', 'qwenllmatic'),
        ('DeepSeek V', 'deepseekvanilla'), ('DeepSeek L', 'deepseekllmatic'),
        ('Mistral V', 'mistralvanilla'), ('Mistral L', 'mistralllmatic')]
NB = 5          # blocks
BL = 10         # cycles per block


def _ranks(v):
    n = len(v)
    s = sorted(range(n), key=lambda i: v[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[s[j + 1]] == v[s[i]]:
            j += 1
        a = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[s[k]] = a
        i = j + 1
    return r


def kruskal(groups):
    allv = [x for g in groups for x in g]
    n = len(allv)
    r = _ranks(allv)
    s, off = 0.0, 0
    for g in groups:
        rs = sum(r[off:off + len(g)])
        off += len(g)
        s += rs * rs / len(g)
    Hs = 12.0 / (n * (n + 1)) * s - 3 * (n + 1)
    return Hs, 1 - chi2_cdf(Hs, len(groups) - 1)


def acf1(v):
    n = len(v)
    m = st.mean(v)
    num = sum((v[i] - m) * (v[i + 1] - m) for i in range(n - 1))
    den = sum((x - m) ** 2 for x in v)
    return num / den if den else 0.0


def runs_test(v):
    med = st.median(v)
    s = [1 if x > med else 0 for x in v if x != med]
    n1, n2 = sum(s), len(s) - sum(s)
    R = 1 + sum(1 for i in range(len(s) - 1) if s[i] != s[i + 1])
    mu = 2.0 * n1 * n2 / (n1 + n2) + 1
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (R - mu) / math.sqrt(var)
    return R, mu, z, 2 * (1 - norm_cdf(abs(z)))


def fisher_comb(ps):
    X = -2 * sum(math.log(max(p, 1e-300)) for p in ps)
    return X, 2 * len(ps), 1 - chi2_cdf(X, 2 * len(ps))


def run(results, data):
    with open(os.path.join(data, 'percycle50.dat')) as f:
        hdr = f.readline().split()
        rows = [[float(x) for x in l.split()] for l in f if l.strip()]
    col = {h: i for i, h in enumerate(hdr)}
    best = {lab: [r[col[p + 'best']] for r in rows] for lab, p in RUNS}
    s1 = json.load(open(os.path.join(results, 's1_heldout_trajectory.json')))
    Hs = {lab: [s1['per_run'][lab]['H'][str(c)] for c in range(1, 51)]
          for lab, _ in RUNS}

    out = {'per_run': {}}
    ps, psH = [], []
    for lab, _ in RUNS:
        gb = [best[lab][i * BL:(i + 1) * BL] for i in range(NB)]
        kb, pb = kruskal(gb)
        gh = [Hs[lab][i * BL:(i + 1) * BL] for i in range(NB)]
        kh, ph = kruskal(gh)
        R, mu, z, pr = runs_test(best[lab])
        ps.append(pb)
        psH.append(ph)
        out['per_run'][lab] = dict(
            block_means=[st.mean(g) for g in gb],
            kw_best=kb, p_best=pb, kw_H=kh, p_H=ph,
            acf1=acf1(best[lab]),
            runs=R, runs_expected=mu, runs_z=z, runs_p=pr,
            half_diff=st.mean(best[lab][25:]) - st.mean(best[lab][:25]))
    out['n_reject_best'] = sum(1 for p in ps if p < 0.05)
    out['n_reject_H'] = sum(1 for p in psH if p < 0.05)
    X, df, p = fisher_comb(ps)
    out['fisher_best'] = dict(X=X, df=df, p=p)
    X, df, p = fisher_comb(psH)
    out['fisher_H'] = dict(X=X, df=df, p=p)
    out['max_p_H'] = max(psH)
    # Fisher's combination assumes the six per-run p values are independent.
    # They are not: the runs share a corpus schedule, and s35 finds that the
    # cycle index alone takes 85% of the variance of the held-out loss and 90%
    # of the training loss across runs, so the per-run statistics move
    # together.  Brown's correction rescales the statistic and its degrees of
    # freedom by the covariance implied by the observed correlation between the
    # series the tests are run on, which is the combination this design
    # supports.  The six p values are also one family, so each one carries a
    # Holm-adjusted value: that is what "nominally significant in k of six"
    # should be read against.
    series_best = [best[lab] for lab, _ in RUNS]
    series_H = [Hs[lab] for lab, _ in RUNS]
    out['brown_best'] = brown_combination(ps, series_best)
    out['brown_H'] = brown_combination(psH, series_H)
    out['holm_best'] = dict(labels=[lab for lab, _ in RUNS], p_raw=ps,
                            p_holm=holm(ps),
                            n_reject=sum(1 for a in holm(ps) if a < 0.05))
    out['holm_H'] = dict(labels=[lab for lab, _ in RUNS], p_raw=psH,
                         p_holm=holm(psH),
                         n_reject=sum(1 for a in holm(psH) if a < 0.05))
    out['holm_runs_test'] = dict(
        labels=[lab for lab, _ in RUNS],
        p_raw=[out['per_run'][lab]['runs_p'] for lab, _ in RUNS],
        p_holm=holm([out['per_run'][lab]['runs_p'] for lab, _ in RUNS]),
        n_reject=sum(1 for a in holm([out['per_run'][lab]['runs_p']
                                      for lab, _ in RUNS]) if a < 0.05))
    a = [out['per_run'][lab]['acf1'] for lab, _ in RUNS]
    m, lo, hi = mean_ci_t(a)
    out['acf1_mean_ci'] = [m, lo, hi]
    out['acf1_null_se'] = 1 / math.sqrt(50)
    d = [out['per_run'][lab]['half_diff'] for lab, _ in RUNS]
    m, lo, hi = mean_ci_t(d)
    out['half_diff_mean_ci'] = [m, lo, hi]
    out['half_diff_positive'] = sum(1 for x in d if x > 0)
    out['half_diff_sign_p'] = sign_test(out['half_diff_positive'], len(d))
    out['n_runs_sig_runs_test'] = sum(
        1 for lab, _ in RUNS if out['per_run'][lab]['runs_p'] < 0.05)

    with open(os.path.join(results, 's12_stationarity.json'), 'w') as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(data, 'blockbest.dat'), 'w') as f:
        f.write('block ' + ' '.join(lab.replace(' ', '_') for lab, _ in RUNS) + '\n')
        for i in range(NB):
            f.write('%d-%d ' % (i * BL + 1, (i + 1) * BL) + ' '.join(
                '%.5f' % out['per_run'][lab]['block_means'][i] for lab, _ in RUNS) + '\n')

    print('S12  stationarity of the per-cycle best accuracy (6 runs, 50 cycles)')
    for lab, _ in RUNS:
        v = out['per_run'][lab]
        print('  %-11s KW over 5 blocks H=%5.2f p=%.3f | blocks %s'
              % (lab, v['kw_best'], v['p_best'],
                 ' '.join('%.4f' % x for x in v['block_means'])))
        print('              lag-1 autocorr %+.3f; runs %d vs %.1f expected '
              '(z=%+.2f, p=%.2f)'
              % (v['acf1'], v['runs'], v['runs_expected'], v['runs_z'], v['runs_p']))
    print('  blocks differ in %d of 6 runs; Fisher combination X2=%.2f, df=%d, p=%.4f'
          % (out['n_reject_best'], out['fisher_best']['X'],
             out['fisher_best']['df'], out['fisher_best']['p']))
    print('  positive control, same test on the held-out loss: %d of 6 runs, '
          'largest p %.2e, Fisher p %.2e'
          % (out['n_reject_H'], out['max_p_H'], out['fisher_H']['p']))
    for key, lbl in (('best', 'per-cycle best accuracy'),
                     ('H', 'held-out loss')):
        bb = out['brown_' + key]
        hh = out['holm_' + key]
        print('  %s: the six runs are not independent (mean pairwise rho '
              '%+.3f), so Fisher p = %.2e becomes Brown p = %.4f on %.1f df; '
              'Holm over the same six p values rejects %d'
              % (lbl, bb['mean_rho'], bb['p_fisher'], bb['p'],
                 bb['df_brown'], hh['n_reject']))
        print('    ' + '  '.join('%s %.3f/%.3f' % (l, a, b)
              for l, a, b in zip(hh['labels'], hh['p_raw'], hh['p_holm'])))
    hr = out['holm_runs_test']
    print('  runs test, Holm over the six runs: %d reject (raw %s)'
          % (hr['n_reject'], ', '.join('%.3f' % x for x in hr['p_raw'])))
    print('  lag-1 autocorrelation: mean %+.4f, 95%% CI %+.4f to %+.4f '
          '(SE under independence %.3f)'
          % (out['acf1_mean_ci'][0], out['acf1_mean_ci'][1],
             out['acf1_mean_ci'][2], out['acf1_null_se']))
    print('  cycles 26-50 minus cycles 1-25: mean %+.4f, 95%% CI %+.4f to %+.4f, '
          '%d of 6 positive (sign p=%.2f)'
          % (out['half_diff_mean_ci'][0], out['half_diff_mean_ci'][1],
             out['half_diff_mean_ci'][2], out['half_diff_positive'],
             out['half_diff_sign_p']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
