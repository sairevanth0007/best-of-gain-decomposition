#!/usr/bin/env python3
"""Does the held-out trajectory depend on the loop's own data?

The two 50-cycle runs of one generator differ in the seeding arm, in which
models they admit to the corpus and in the archive, but share the base model
and the 444 static base pairs.  If the self-generated pairs drove the
generator's trajectory, the two arms would separate; if the static corpus
drives it, they would not.  This script compares the per-cycle held-out loss of
the two arms of each generator with the spread between generators, and relates
the agreement to how much self-generated data each arm actually admitted.

Reads only the reports of the earlier analyses (no supplementary material
needed): analysis/results/s1_heldout_trajectory.json and
analysis/results/s8_corpus_dilution.json.  Writes
analysis/results/s11_arm_invariance.json and data/arminv.dat.

Used in Section 5.7 (Table 9, Fig. 8).
"""
import json, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import spearman, spearman_p, mean_ci_t

PAIRS = [('qwen', 'Qwen V', 'Qwen L'),
         ('deepseek', 'DeepSeek V', 'DeepSeek L'),
         ('mistral', 'Mistral V', 'Mistral L')]


def reldiff(a, b):
    return abs(a - b) / ((a + b) / 2.0) * 100.0


def run(results, data):
    s1 = json.load(open(os.path.join(results, 's1_heldout_trajectory.json')))
    s8 = json.load(open(os.path.join(results, 's8_corpus_dilution.json')))['dilution']
    pr = s1['per_run']
    H = {k: [pr[k]['H'][str(c)] for c in range(1, 51)] for k in pr}
    P = {k: [pr[k]['P'][str(c)] for c in range(1, 51)] for k in pr}

    out = {'per_generator': {}, 'cycles': list(range(2, 51))}
    within_all = []
    for gen, a, b in PAIRS:
        # cycle 1 carries the untouched base model in both arms, so it is
        # identical by construction and is excluded from the comparison.
        rel = [reldiff(H[a][i], H[b][i]) for i in range(1, 50)]
        relP = [reldiff(P[a][i], P[b][i]) for i in range(1, 50)]
        within_all += rel
        va, vb = s8['p4-%s-vanilla-r1' % gen], s8['p4-%s-llmatic-r1' % gen]
        out['per_generator'][gen] = dict(
            arms=[a, b],
            rel_median=st.median(rel), rel_p90=sorted(rel)[int(0.9 * len(rel))],
            rel_max=max(rel), rel_c50=rel[-1],
            relP_median=st.median(relP), relP_max=max(relP),
            rho_curves=spearman(H[a], H[b]),
            min_a=pr[a]['probe_cycle_min'], min_b=pr[b]['probe_cycle_min'],
            Hmin_a=pr[a]['H_min'], Hmin_b=pr[b]['H_min'],
            Hmin_reldiff=reldiff(pr[a]['H_min'], pr[b]['H_min']),
            added_a=va['added'], added_b=vb['added'],
            added_ratio_pct=(va['added'] - vb['added']) / vb['added'] * 100.0,
            own_pres_a=va['own_presentations'], own_pres_b=vb['own_presentations'],
            own_pres_ratio_pct=(va['own_presentations'] - vb['own_presentations'])
            / vb['own_presentations'] * 100.0,
            own_share_a=va['own_share'], own_share_b=vb['own_share'])

    # spread between generators at matched cycles: largest pairwise relative
    # difference of the two-arm means
    between = []
    for i in range(1, 50):
        g = [st.mean([H[a][i], H[b][i]]) for _, a, b in PAIRS]
        between.append(max(reldiff(x, y) for x in g for y in g))

    # variance decomposition over all 50 cycles
    num, den = [], []
    for i in range(50):
        groups = [[H[a][i], H[b][i]] for _, a, b in PAIRS]
        gm = [st.mean(x) for x in groups]
        num.append(st.pvariance(gm))
        den.append(st.mean([st.pvariance(x) for x in groups]))

    out['within_median'] = st.median(within_all)
    out['within_max'] = max(within_all)
    out['between_median'] = st.median(between)
    out['between_min'] = min(between)
    out['between_max'] = max(between)
    out['median_ratio'] = st.median(between) / st.median(within_all)
    out['var_between'] = st.mean(num)
    out['var_within'] = st.mean(den)
    out['var_ratio'] = st.mean(num) / st.mean(den)
    out['max_min_gap'] = max(abs(v['min_a'] - v['min_b'])
                             for v in out['per_generator'].values())
    out['max_Hmin_reldiff'] = max(v['Hmin_reldiff']
                                  for v in out['per_generator'].values())
    # dose-response within a generator: does the arm that trained on more
    # self-generated presentations end with a lower held-out loss?
    sd = []
    for gen, a, b in PAIRS:
        v = out['per_generator'][gen]
        more, less = (a, b) if v['own_pres_a'] > v['own_pres_b'] else (b, a)
        sd.append(H[more][49] - H[less][49])
    m, lo, hi = mean_ci_t(sd)
    out['H50_more_minus_less'] = sd
    out['H50_diff_mean_ci'] = [m, lo, hi]

    with open(os.path.join(results, 's11_arm_invariance.json'), 'w') as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(data, 'arminv.dat'), 'w') as f:
        f.write('cycle qwen_within deepseek_within mistral_within between_max\n')
        for j, c in enumerate(range(2, 51)):
            vals = [reldiff(H[a][c - 1], H[b][c - 1]) for _, a, b in PAIRS]
            f.write('%d %.4f %.4f %.4f %.4f\n' % (c, vals[0], vals[1], vals[2],
                                                  between[j]))

    print('S11  the held-out trajectory against the loop\'s own data')
    print('  within one generator (two seeding arms), cycles 2-50:')
    for gen, v in out['per_generator'].items():
        print('    %-9s |dH|/H median %.2f%%  p90 %.2f%%  max %.2f%%  at c50 %.2f%%'
              % (gen, v['rel_median'], v['rel_p90'], v['rel_max'], v['rel_c50']))
        print('              minima %d / %d, H at the minimum differs by %.2f%%'
              % (v['min_a'], v['min_b'], v['Hmin_reldiff']))
        print('              admitted pairs %d vs %d (%+.0f%%), own presentations '
              '%d vs %d (%+.0f%%)'
              % (v['added_a'], v['added_b'], v['added_ratio_pct'],
                 v['own_pres_a'], v['own_pres_b'], v['own_pres_ratio_pct']))
    print('  pooled within-generator |dH|/H: median %.2f%%, max %.2f%%'
          % (out['within_median'], out['within_max']))
    print('  between generators: median %.1f%% (min %.1f%%, max %.1f%%)'
          % (out['between_median'], out['between_min'], out['between_max']))
    print('  ratio of the medians %.0fx; ratio of the variances %.0fx'
          % (out['median_ratio'], out['var_ratio']))
    print('  more self-generated presentations -> H at cycle 50 changes by %s'
          % ', '.join('%+.4f' % d for d in out['H50_more_minus_less']))
    print('    mean %+.4f, 95%% CI %+.4f to %+.4f'
          % tuple(out['H50_diff_mean_ci']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
