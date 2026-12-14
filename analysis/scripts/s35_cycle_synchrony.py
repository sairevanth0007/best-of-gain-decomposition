#!/usr/bin/env python3
"""Does the cycle index reach the candidates at all?

Every objection to a null result of this kind has the same form: the measurement
may be too coarse to see what is there.  Section 6.1 answers it once, with a
block test on the held-out loss as a positive control.  The design answers it
again, and more directly, because the six 50-cycle runs are a crossed layout -
the same 50 cycle indices in every run - and all six share the one thing the
cycle index names: the schedule that retrains the static corpus every cycle.

So the cycle index can be treated as a factor shared by the runs, and the share
of the variance it takes is estimable for every per-cycle quantity the article
records.  If the schedule left a common imprint on what the loop generates, the
cycle main effect on the per-cycle best accuracy would be large.  If the
measurement were simply too coarse, the cycle main effect would be small for
every quantity, including the ones the schedule obviously moves.

The script runs the two-way decomposition (cycle x run, one observation per
cell) for the per-cycle best accuracy, its five-cycle average, the held-out
loss, the training loss and their ratio, and reports the share of the total sum
of squares taken by the cycle effect, by the run effect and by the residual,
with the F of the cycle effect.  As a second, assumption-free reading it also
reports the 15 pairwise rank correlations between runs of the same per-cycle
series: two runs that moved together over the cycles would correlate, whatever
the shape of the movement.

The logs are on a log scale, as elsewhere in the article, so that the
decomposition is of relative and not absolute change.

Reads data/percycle50.dat (shipped with the article).  Writes
analysis/results/s35_cycle_synchrony.json and data/synchrony.dat.

Used in Section 6.1 (sec:synchrony), its table, Fig. 6, the reporting
checklist, Appendix D and the threats section.
"""
import itertools, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import (anova2_shares, spearman, mean_ci_t,
                       fisher_ci_spearman, jackknife_ci,
                       perm_within_rows)

RUNS = [('qwenvanilla', 'Qwen V'), ('qwenllmatic', 'Qwen L'),
        ('deepseekvanilla', 'DeepSeek V'), ('deepseekllmatic', 'DeepSeek L'),
        ('mistralvanilla', 'Mistral V'), ('mistralllmatic', 'Mistral L')]
PERM = 4000
SEED = 20261126
QUANTITIES = [('best accuracy per cycle', 'best', None),
              ('best accuracy, 5-cycle average', 'bestma', None),
              ('held-out loss log H', 'H', 'log'),
              ('training loss log P', 'P', 'log'),
              ('log H/P', 'HP', 'log')]


def run(results, data):
    with open(os.path.join(data, 'percycle50.dat')) as fh:
        hdr = fh.readline().split()
        rows = [ln.split() for ln in fh if ln.strip()]
    col = {h: i for i, h in enumerate(hdr)}

    def series(run_, suffix):
        if suffix == 'HP':
            return [math.log(float(r[col[run_ + 'H']]) / float(r[col[run_ + 'P']])) for r in rows]
        v = [float(r[col[run_ + suffix]]) for r in rows]
        return v

    out = dict(n_cycles=len(rows), n_runs=len(RUNS), quantities=[])
    for label, suffix, tf in QUANTITIES:
        cols = []
        for key, _ in RUNS:
            v = series(key, suffix)
            if tf == 'log' and suffix != 'HP':
                v = [math.log(x) for x in v]
            cols.append(v)
        M = [[cols[j][i] for j in range(len(RUNS))] for i in range(len(rows))]
        dec = anova2_shares(M)
        nr = len(RUNS)
        rhos = [spearman(cols[a], cols[b]) for a, b in itertools.combinations(range(nr), 2)]
        same = [spearman(cols[a], cols[a + 1]) for a in (0, 2, 4)]
        diff = [spearman(cols[a], cols[b]) for a, b in itertools.combinations(range(nr), 2)
                if a // 2 != b // 2]
        m, lo, hi = mean_ci_t(rhos)
        # The fifteen pairwise correlations come from six runs, so a t
        # interval over the fifteen counts units the design does not have.
        # Deleting one run at a time removes five of the fifteen pairs with
        # it, which is what makes the jackknife the right interval here: it is
        # about twice as wide as the naive one.
        loo = []
        for d in range(nr):
            idx = [i for i in range(nr) if i != d]
            loo.append(sum(spearman(cols[a], cols[b])
                           for a, b in itertools.combinations(idx, 2))
                       / math.comb(nr - 1, 2))
        jk_ci, jk_se = jackknife_ci(m, loo)
        # a correlation cannot leave [-1, 1]; the jackknife can, at the boundary
        jk_ci = [max(-1.0, jk_ci[0]), min(1.0, jk_ci[1])]
        # The F of the cycle effect is taken on 49 and 245 degrees of freedom
        # from a layout with one observation per cell, where the residual is
        # the run-by-cycle interaction and is not serially independent within a
        # run.  Shuffling the cycle order inside each run gives the exact null
        # for "the cycle index carries nothing" and a p that cannot be smaller
        # than one over the number of permutations, which is the honest
        # precision of six runs: the parametric tail of 10^-78 is not.
        pw = perm_within_rows(
            cols,
            lambda C: anova2_shares(
                [[C[j][i] for j in range(nr)] for i in range(len(C[0]))])['F_row'],
            n_perm=PERM, seed=SEED, side='greater')
        out['quantities'].append(dict(
            label=label, key=suffix, transform=tf or 'none',
            share_cycle=dec['share_row'], share_run=dec['share_col'],
            share_resid=dec['share_resid'], F_cycle=dec['F_row'],
            df1=dec['df1'], df2=dec['df2'], p_cycle=dec['p_row'],
            p_cycle_perm=pw['p'], n_perm=pw['n_perm'],
            pairwise_mean=m, pairwise_ci=[lo, hi],
            pairwise_ci_jackknife=list(jk_ci), pairwise_jackknife_se=jk_se,
            pairwise_median=sorted(rhos)[len(rhos) // 2],
            pairwise_min=min(rhos), pairwise_max=max(rhos),
            pairwise_same_generator=sum(same) / len(same),
            pairwise_other_generator=sum(diff) / len(diff),
            pairwise=rhos))

    Q = {q['key']: q for q in out['quantities']}
    out['headline'] = dict(
        share_cycle_best=Q['best']['share_cycle'], p_best=Q['best']['p_cycle'],
        p_best_perm=Q['best']['p_cycle_perm'],
        p_bestma_perm=Q['bestma']['p_cycle_perm'],
        p_H_perm=Q['H']['p_cycle_perm'], p_P_perm=Q['P']['p_cycle_perm'],
        n_perm=Q['best']['n_perm'],
        pairwise_best_ci_jk=Q['best']['pairwise_ci_jackknife'],
        pairwise_H_ci_jk=Q['H']['pairwise_ci_jackknife'],
        F_best=Q['best']['F_cycle'],
        share_cycle_bestma=Q['bestma']['share_cycle'], p_bestma=Q['bestma']['p_cycle'],
        share_cycle_H=Q['H']['share_cycle'], p_H=Q['H']['p_cycle'], F_H=Q['H']['F_cycle'],
        share_cycle_P=Q['P']['share_cycle'], p_P=Q['P']['p_cycle'], F_P=Q['P']['F_cycle'],
        ratio_H_to_best=Q['H']['share_cycle'] / Q['best']['share_cycle'],
        pairwise_best=Q['best']['pairwise_mean'], pairwise_best_ci=Q['best']['pairwise_ci'],
        pairwise_H=Q['H']['pairwise_mean'], pairwise_P=Q['P']['pairwise_mean'])

    with open(os.path.join(results, 's35_cycle_synchrony.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'synchrony.dat'), 'w') as fh:
        fh.write('key share_cycle share_run share_resid F p pperm pairwise_mean '
                 'pairwise_lo pairwise_hi jk_lo jk_hi\n')
        for q in out['quantities']:
            fh.write('%s %.5f %.5f %.5f %.4f %.3e %.5f %.5f %.5f %.5f %.5f %.5f\n' % (
                q['key'], q['share_cycle'], q['share_run'], q['share_resid'],
                q['F_cycle'], q['p_cycle'], q['p_cycle_perm'],
                q['pairwise_mean'], q['pairwise_ci'][0], q['pairwise_ci'][1],
                q['pairwise_ci_jackknife'][0], q['pairwise_ci_jackknife'][1]))

    print('s35 does the cycle index reach the candidates?')
    print('  crossed layout: %d cycles x %d runs, one observation per cell' % (len(rows), len(RUNS)))
    print('  quantity                          cycle    run   resid        F (%d, %d)   '
          'parametric p   permutation p (%d)'
          % (out['quantities'][0]['df1'], out['quantities'][0]['df2'],
             out['quantities'][0]['n_perm']))
    for q in out['quantities']:
        print('  %-32s %5.1f%%  %5.1f%%  %5.1f%%   %9.2f   %12.3g   %8.4f'
              % (q['label'], 100 * q['share_cycle'], 100 * q['share_run'],
                 100 * q['share_resid'], q['F_cycle'], q['p_cycle'],
                 q['p_cycle_perm']))
    print('  the permutation p shuffles the cycle order inside each run and is '
          'bounded below by 1/%d, which is what six runs can resolve; the '
          'parametric tails below that are an artefact of counting %d residual '
          'degrees of freedom from a layout with one observation per cell'
          % (out['quantities'][0]['n_perm'] + 1, out['quantities'][0]['df2']))
    print('  pairwise rank correlation between runs of the same per-cycle series (15 pairs):')
    for q in out['quantities']:
        print('  %-32s mean %+.3f  over pairs [%+.3f, %+.3f]  over runs '
              '[%+.3f, %+.3f]  median %+.3f  range %+.3f to %+.3f  '
              'same generator %+.3f'
              % (q['label'], q['pairwise_mean'], q['pairwise_ci'][0],
                 q['pairwise_ci'][1], q['pairwise_ci_jackknife'][0],
                 q['pairwise_ci_jackknife'][1],
                 q['pairwise_median'], q['pairwise_min'], q['pairwise_max'],
                 q['pairwise_same_generator']))
    print('  the interval over runs is the delete-one-run jackknife and is the '
          'one the article states: the fifteen pairs are six runs')
    h = out['headline']
    print('  the cycle index takes %.1f%% of the variance of the held-out loss and %.1f%% of the '
          'training loss (permutation p %.4f and %.4f), against %.1f%% of the '
          'best accuracy per cycle (F = %.2f, permutation p = %.3f) and '
          '%.1f%% of its five-cycle average'
          % (100 * h['share_cycle_H'], 100 * h['share_cycle_P'],
             h['p_H_perm'], h['p_P_perm'], 100 * h['share_cycle_best'],
             h['F_best'], h['p_best_perm'], 100 * h['share_cycle_bestma']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
