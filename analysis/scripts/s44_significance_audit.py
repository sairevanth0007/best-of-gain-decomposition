#!/usr/bin/env python3
"""Every test the analysis sections state, in its family, with the statistic
the design supports.

Three assumptions that an analysis assembled one question at a time tends to
make are not ones this design supports.  This script is the register that makes
all three visible in one place, and it is the only place from which the article
quotes an adjusted p.

1. *The independent unit.*  Several quantities are counted per candidate or per
   pair and tested as if those were independent draws.  They are not: a cycle
   block pools 1,500 candidates written by twelve runs of three generator
   families whose validity differs by twenty points, the 169 ordered pairs of
   the error budget come from 19 models, the 24 probe-by-run values of s28 are
   four measurements of six runs, and the 15 pairwise correlations of s35 are
   six runs.  Where the cluster-level test exists it is reported here beside
   the pooled one, and the ratio of the two z values -- the square root of the
   design effect -- is the factor by which the pooled version overstated the
   evidence.

2. *The multiplicity.*  The article's register (Table 11) names the family each
   test belongs to, but several families were reported with raw p values only.
   Each family is given here with Holm-adjusted p values, which hold the
   family-wise error rate under any dependence, and the whole exploratory set
   is given with Benjamini-Hochberg adjusted values as well, which is the
   control a set this size can afford.  Tests reported at the maximum of a
   sweep carry a sweep-wide permutation p from the script that computes them.

3. *The approximation.*  Normal and t approximations were used at sizes where
   they are not reliable -- a rank-sum of five values against fourteen, a
   Welch comparison of six against six, a Spearman correlation of six runs, an
   F on 49 and 245 degrees of freedom from a layout with one observation per
   cell.  Each of those is recomputed exactly or by permutation in its own
   script and the pair of values is tabulated here.

What the audit changes and what it leaves standing is the point of it: a
correction that moved nothing is as much a result as one that moved something,
and the article reports both.

Reads the reports of the scripts named in REGISTER (all shipped with the
article).  Writes analysis/results/s44_significance_audit.json and
data/sigaudit.dat.

Used in Sections 4 and 4.1 of the article; Sections S3 and S15.1 of the
supplement; Table S31; Figure S12.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import holm, benjamini_hochberg

# ---------------------------------------------------------------------------
# The register.  Each entry is a test the analysis sections state, with the
# family it belongs to for multiplicity, whether it was pre-registered, and
# where its p lives in the shipped reports.  `unit` names what the test treats
# as independent, which is the field a pooled test leaves implicit; the paths
# point at the version that counts the runs, models or generator families
# rather than the candidates or pairs inside them.
# ---------------------------------------------------------------------------
# family, claim, registered, source, path-to-p, unit
REGISTER = [
    # -- confirmatory: the loop acquires validity ---------------------------
    ('validity', 'valid share rises from block 1-5 to the maximum', True,
     's13_yield_hump', 'cycle15_vs_first_cluster/p', 'run cluster'),
    ('validity', 'valid share falls from the maximum to block 21-25', True,
     's13_yield_hump', 'peak_vs_last_cluster/p', 'run cluster'),
    ('validity', 'fine-tuned beats the frozen generator on validity', True,
     's42_throughput_bestofn', 'frozen_cluster/p', 'generator family'),
    ('validity', 'shape errors fall over the cycles', True,
     's4_failure_modes', 'trends/shape/sign_p', 'run'),
    ('validity', 'answers with no code rise over the cycles', True,
     's4_failure_modes', 'trends/no code/sign_p', 'run'),

    # -- confirmatory: where the learning is not ----------------------------
    ('no-trend', 'pooled best-accuracy trend over 25 cycles', True,
     's6_trend_meta', '25_best/meta/random/3', 'run'),
    ('no-trend', 'pooled mean-accuracy trend over 25 cycles', True,
     's6_trend_meta', '25_mean/meta/random/3', 'run'),
    ('no-trend', 'pooled best-accuracy trend over 50 cycles', True,
     's6_trend_meta', '50_best/meta/random/3', 'run'),
    ('no-trend', 'the cycle index reaches the per-cycle best accuracy', True,
     's35_cycle_synchrony', 'headline/p_best_perm', 'run'),
    ('no-trend', 'the cycle index reaches its five-cycle average', True,
     's35_cycle_synchrony', 'headline/p_bestma_perm', 'run'),
    ('no-trend', 'records arrive faster than a fixed sampler over 25 cycles',
     True, 's5_record_test', 'h25/p', 'run'),
    ('no-trend', 'records arrive faster than a fixed sampler over 50 cycles',
     True, 's5_record_test', 'h50/p', 'run'),

    # -- confirmatory: the losses do move ----------------------------------
    ('losses', 'the cycle index reaches the held-out loss', True,
     's35_cycle_synchrony', 'headline/p_H_perm', 'run'),
    ('losses', 'the cycle index reaches the training loss', True,
     's35_cycle_synchrony', 'headline/p_P_perm', 'run'),
    ('losses', 'the held-out loss turns in every run of both pipelines', False,
     's36_turn_validation', 'all_turn/sign_p', 'run'),
    ('losses', 'the turn location shifts between pipelines', False,
     's36_turn_validation', 'shift_exact/p_perm', 'run'),
    ('losses', 'the turn depth differs between pipelines', False,
     's36_turn_validation', 'depth_exact/p_perm', 'run'),

    # -- exploratory: the selection score ----------------------------------
    ('score', 'the score agrees with full training over all pairs', False,
     's31_funnel_decomposition', 'split/all/p_holm', 'ordered pair'),
    ('score', 'agreement inside one funnel differs from chance', False,
     's31_funnel_decomposition', 'split/within/p_holm', 'ordered pair'),
    ('score', 'agreement across two funnels differs from chance', False,
     's31_funnel_decomposition', 'split/between/p_holm', 'ordered pair'),
    ('score', 'the outcome differs between funnels', False,
     's31_funnel_decomposition', 'kruskal/p', 'model'),
    ('score', 'the frozen funnel ends lowest', False,
     's31_funnel_decomposition', 'frozen_vs_rest/p_exact', 'model'),
    ('score', 'agreement clears chance above a score gap of 0.01', False,
     's18_score_resolution', 'cumulative/0/sign_p_holm', 'ordered pair'),
    ('score', 'the score orders architecture size', False,
     's17_size_score', 'generated_distinct/p', 'parameter count'),
    ('score', 'the proxy orders the one-epoch score by size', False,
     's14_size_proxy', 'size/p', 'model'),

    # -- exploratory: the mechanism ----------------------------------------
    ('mechanism', 'the competence phase dates to the first six cycles', False,
     's42_throughput_bestofn', 'competence_phase/sweep/p_sweepwide', 'run'),
    ('mechanism', 'the strongest three-cycle window is stronger than chance',
     False, 's42_throughput_bestofn', 'competence_phase/perm_p', 'run'),
    ('mechanism', 'the yield trend runs against the mean-accuracy trend', False,
     's13_yield_hump', 'yield_vs/mean/p_perm', 'run'),
    ('mechanism', 'the memorisation rise survives decontaminating the probe',
     False, 's28_probe_contamination', 'run_level/clean_probes/sign_p', 'run'),
    ('mechanism', 'a contaminated probe understates the rise', False,
     's28_probe_contamination', 'run_level/paired/sign_p', 'run'),

    # -- exploratory: the shape of the per-cycle series ---------------------
    ('series', 'the per-cycle best accuracy is non-stationary in some run',
     False, 's12_stationarity', 'brown_best/p', 'run'),
    ('series', 'the parameter count drifts over the cycles', False,
     's10_param_drift', 'sign_p', 'run'),
    ('series', 'the per-cycle series is serially correlated', False,
     's12_stationarity', 'holm_runs_test/p_holm/0', 'run'),
]

# The tests whose statistic was replaced, with the value the old one returned.
# `old` and `new` are paths into the same report; the point of the pair is the
# size of the correction, not either number on its own.
REPAIRED = [
    ('the valid share rises to its maximum', 's13_yield_hump',
     'pooled binomial z over 1,500 candidates', 'peak_vs_first/p',
     'two-proportion z at the run-cluster design effect',
     'peak_vs_first_cluster/p'),
    ('the valid share falls from its maximum', 's13_yield_hump',
     'pooled binomial z over 1,500 candidates', 'peak_vs_last/p',
     'two-proportion z at the run-cluster design effect',
     'peak_vs_last_cluster/p'),
    ('block 16-20 against block 21-25', 's13_yield_hump',
     'pooled binomial z over 1,500 candidates', 'penultimate_vs_last/p',
     'two-proportion z at the run-cluster design effect',
     'penultimate_vs_last_cluster/p'),
    ('the competence phase dates to the first six cycles',
     's42_throughput_bestofn',
     't approximation on 6K pooled (run, cycle) pairs',
     'competence_phase/sweep/p_parametric_at_argmax',
     'cycle-order permutation, corrected over the whole K sweep',
     'competence_phase/sweep/p_sweepwide'),
    ('the cycle index reaches the held-out loss', 's35_cycle_synchrony',
     'F on 49 and 245 df, one observation per cell', 'headline/p_H',
     'cycle-order permutation within each run', 'headline/p_H_perm'),
    ('the cycle index reaches the per-cycle best accuracy',
     's35_cycle_synchrony', 'F on 49 and 245 df, one observation per cell',
     'headline/p_best', 'cycle-order permutation within each run',
     'headline/p_best_perm'),
    ('the frozen funnel ends lowest', 's31_funnel_decomposition',
     'rank-sum normal approximation, 5 against 14', 'frozen_vs_rest/p',
     'exact rank-sum over all 11,628 assignments',
     'frozen_vs_rest/p_exact'),
    ('the turn location shifts between pipelines', 's36_turn_validation',
     'Welch t, 6 against 6', 'welch/p',
     'exact permutation over all 924 assignments', 'shift_exact/p_perm'),
    ('the per-cycle best accuracy is non-stationary somewhere', 's12_stationarity',
     "Fisher's combination, which assumes the six runs independent",
     'fisher_best/p', "Brown's combination at the observed between-run "
     'correlation', 'brown_best/p'),
    ('the memorisation rise survives decontamination',
     's28_probe_contamination',
     'sign test over 12 probe-by-run values', 'clean_probes/sign_p',
     'sign test over the 6 runs, probes averaged within run',
     'run_level/clean_probes/sign_p'),
    ('a contaminated probe understates the rise', 's28_probe_contamination',
     'sign test over 12 pairs', 'paired/sign_p',
     'sign test over the 6 runs, splits averaged within run',
     'run_level/paired/sign_p'),
    ('the yield trend runs against the mean-accuracy trend', 's13_yield_hump',
     't approximation to Spearman on 12 runs', 'yield_vs/mean/p',
     'permutation distribution of Spearman', 'yield_vs/mean/p_perm'),
]

# Intervals whose width changed because the independent unit changed.  Each is
# (claim, report, label and path of the narrow version, label and path of the
# one the design supports).
WIDENED = [
    ('valid share of block 1-5', 's13_yield_hump',
     'binomial over 1,500 candidates', 'blocks/1-5/ci',
     'effective sample size at the run-cluster design effect',
     'blocks/1-5/ci_cluster'),
    ('valid share of the maximum block', 's13_yield_hump',
     'binomial over 1,500 candidates', 'blocks/11-15/ci',
     'effective sample size at the run-cluster design effect',
     'blocks/11-15/ci_cluster'),
    ('between-run agreement of the held-out loss profile',
     's35_cycle_synchrony', 't interval over the 15 pairs',
     'quantities/2/pairwise_ci',
     'delete-one-run jackknife', 'quantities/2/pairwise_ci_jackknife'),
    ('between-run agreement of the best-accuracy profile',
     's35_cycle_synchrony', 't interval over the 15 pairs',
     'quantities/0/pairwise_ci',
     'delete-one-run jackknife', 'quantities/0/pairwise_ci_jackknife'),
    ('what the validity gain is worth as best-of-n',
     's42_throughput_bestofn', 'one pooled factor over all candidates',
     'frozen_cluster/gain_curve_point',
     'pooled over the three generator families, 2 df',
     'frozen_cluster/gain_curve_ci'),
]


def dig(doc, path):
    """Follow a slash-separated path through dicts and lists."""
    cur = doc
    for part in path.split('/'):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def run(results, data):
    cache = {}

    def report(name):
        if name not in cache:
            with open(os.path.join(results, name + '.json')) as fh:
                cache[name] = json.load(fh)
        return cache[name]

    # ---- the register, family by family ----------------------------------
    rows = []
    for fam, claim, reg, src, path, unit in REGISTER:
        try:
            p = dig(report(src), path)
        except (KeyError, IndexError, FileNotFoundError, TypeError):
            p = float('nan')
        rows.append({'family': fam, 'claim': claim, 'registered': reg,
                     'source': src, 'path': path, 'unit': unit, 'p': p})

    families = {}
    for fam in dict.fromkeys(r['family'] for r in rows):
        mem = [r for r in rows if r['family'] == fam and r['p'] == r['p']]
        adj = holm([r['p'] for r in mem])
        for r, a in zip(mem, adj):
            r['p_holm'] = a
        families[fam] = {
            'size': len(mem),
            'registered': sum(1 for r in mem if r['registered']),
            'n_reject_raw': sum(1 for r in mem if r['p'] < 0.05),
            'n_reject_holm': sum(1 for r in mem if r['p_holm'] < 0.05),
            'members': [r['claim'] for r in mem],
        }

    # Benjamini-Hochberg over everything that is not pre-registered: the
    # exploratory set is large enough that holding the family-wise error rate
    # across it would leave no power, and the false discovery rate is the
    # control such a set can afford.
    expl = [r for r in rows if not r['registered'] and r['p'] == r['p']]
    bh = benjamini_hochberg([r['p'] for r in expl])
    for r, b in zip(expl, bh):
        r['p_bh'] = b
    conf = [r for r in rows if r['registered'] and r['p'] == r['p']]
    conf_holm = holm([r['p'] for r in conf])
    for r, a in zip(conf, conf_holm):
        r['p_holm_confirmatory'] = a

    overall = {
        'n_tests': len(rows),
        'n_with_p': sum(1 for r in rows if r['p'] == r['p']),
        'n_confirmatory': len(conf),
        'n_exploratory': len(expl),
        'confirmatory_reject_raw': sum(1 for r in conf if r['p'] < 0.05),
        'confirmatory_reject_holm':
            sum(1 for r in conf if r['p_holm_confirmatory'] < 0.05),
        'exploratory_reject_raw': sum(1 for r in expl if r['p'] < 0.05),
        'exploratory_reject_bh': sum(1 for r in expl if r['p_bh'] < 0.05),
    }
    overall['n_changed_by_adjustment'] = (
        (overall['confirmatory_reject_raw'] - overall['confirmatory_reject_holm'])
        + (overall['exploratory_reject_raw'] - overall['exploratory_reject_bh']))

    # ---- the repaired statistics -----------------------------------------
    repaired = []
    for claim, src, old_lbl, old_path, new_lbl, new_path in REPAIRED:
        d = report(src)
        try:
            po = dig(d, old_path)
        except (KeyError, IndexError, TypeError):
            po = float('nan')
        try:
            pn = dig(d, new_path)
        except (KeyError, IndexError, TypeError):
            pn = float('nan')
        ratio = (pn / po) if (po and po == po and pn == pn) else float('nan')
        repaired.append({
            'claim': claim, 'source': src,
            'old_method': old_lbl, 'p_old': po,
            'new_method': new_lbl, 'p_new': pn,
            'ratio': ratio,
            'crosses_005': (po < 0.05) != (pn < 0.05) if po == po and pn == pn
                           else None})
    n_cross = sum(1 for r in repaired if r['crosses_005'])

    # ---- the widened intervals -------------------------------------------
    widened = []
    for claim, src, old_lbl, old_path, new_lbl, new_path in WIDENED:
        d = report(src)
        def _iv(path):
            try:
                v = dig(d, path)
            except (KeyError, IndexError, TypeError):
                return None
            return list(v) if isinstance(v, list) else None
        a, b = _iv(old_path), _iv(new_path)
        if a is None and old_path.endswith('gain_curve_point'):
            a = None
        row = {'claim': claim, 'source': src,
               'narrow_method': old_lbl, 'narrow': a,
               'wide_method': new_lbl, 'wide': b}
        if a and b:
            wa, wb = a[1] - a[0], b[1] - b[0]
            row['width_narrow'] = wa
            row['width_wide'] = wb
            row['widening'] = wb / wa if wa else float('nan')
            row['contains_null_narrow'] = None
            row['contains_null_wide'] = None
        widened.append(row)

    # the one widened quantity whose null is zero rather than a rate
    fc = report('s42_throughput_bestofn')['frozen_cluster']
    throughput = {
        'point_pooled': report('s42_throughput_bestofn')['frozen_pooled']['gain_curve'],
        'point_cluster': fc['gain_curve_mean'],
        'ci_cluster': fc['gain_curve_ci'],
        'contains_zero': fc['gain_curve_ci'][0] <= 0 <= fc['gain_curve_ci'][1],
        'n_clusters': fc['n_clusters'], 'df': fc['df'],
        'all_same_sign': all(x > 0 for x in fc['log_factor_per_generator']),
    }

    # ---- the design effects in one place ---------------------------------
    s13 = report('s13_yield_hump')
    clustering = dict(s13['clustering'])
    clustering['z_shrinkage'] = math.sqrt(clustering['deff'])

    out = {'register': rows, 'families': families, 'overall': overall,
           'repaired': repaired, 'n_repaired_crossing_005': n_cross,
           'widened': widened, 'throughput_yardstick': throughput,
           'clustering': clustering}
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's44_significance_audit.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'sigaudit.dat'), 'w') as fh:
        fh.write('i p_old p_new crosses claim\n')
        for i, r in enumerate(repaired):
            fh.write('%d %.6g %.6g %d %s\n'
                     % (i + 1, max(r['p_old'], 1e-300), max(r['p_new'], 1e-300),
                        1 if r['crosses_005'] else 0,
                        r['claim'].replace(' ', '_')))

    # ---- report ----------------------------------------------------------
    print('s44  the significance audit: every stated test in its family, with '
          'the statistic the design supports')
    c = clustering
    print('  the clustering that the pooled tests ignored: ICC %.4f between the '
          '%d generator families, %.0f candidates per run per block, design '
          'effect %.2f, so a pooled z is %.2f times too large and a pooled '
          'interval about %.2f times too narrow'
          % (c['icc_finetuned'], c['n_clusters'], c['cluster_size'], c['deff'],
             c['z_shrinkage'], c['z_shrinkage']))
    print()
    print('  statistics replaced, with the p each method returns:')
    print('    %-52s %11s %11s  %s' % ('claim', 'old', 'new', 'crosses 0.05'))
    for r in repaired:
        print('    %-52s %11.2e %11.4f  %s'
              % (r['claim'][:52], r['p_old'], r['p_new'],
                 'yes' if r['crosses_005'] else 'no'))
    print('    %d of %d cross the conventional 0.05 when the appropriate '
          'statistic is used; the rest change the precision and not the '
          'conclusion' % (n_cross, len(repaired)))
    print()
    print('  intervals whose width changed because the independent unit changed:')
    for r in widened:
        if r.get('narrow') and r.get('wide'):
            print('    %-50s [%+.4f, %+.4f] -> [%+.4f, %+.4f]  (%.1f times wider)'
                  % (r['claim'][:50], r['narrow'][0], r['narrow'][1],
                     r['wide'][0], r['wide'][1], r['widening']))
    t = throughput
    print('    %-50s %+.4f -> %+.4f [%+.4f, %+.4f] on %d df%s'
          % ('the validity gain priced as best-of-n', t['point_pooled'],
             t['point_cluster'], t['ci_cluster'][0], t['ci_cluster'][1],
             t['df'], ', which contains zero' if t['contains_zero'] else ''))
    print('      all %d generator families move the same way, so the interval '
          'is wide because three clusters carry two degrees of freedom'
          % t['n_clusters'])
    print()
    print('  the families, with Holm inside each one.  Holm is the right '
          'control for a family of related hypotheses; where a family collects '
          'tests of different things it is a bound and the Benjamini-Hochberg '
          'figure over the whole exploratory set is the one to read:')
    print('    %-10s %5s %5s %12s %12s' % ('family', 'tests', 'reg.',
                                           'reject raw', 'reject Holm'))
    for fam, v in families.items():
        print('    %-10s %5d %5d %12d %12d'
              % (fam, v['size'], v['registered'], v['n_reject_raw'],
                 v['n_reject_holm']))
    o = overall
    print('  %d stated tests: %d pre-registered, of which %d reject raw and %d '
          'after Holm; %d exploratory, of which %d reject raw and %d after '
          'Benjamini-Hochberg'
          % (o['n_with_p'], o['n_confirmatory'], o['confirmatory_reject_raw'],
             o['confirmatory_reject_holm'], o['n_exploratory'],
             o['exploratory_reject_raw'], o['exploratory_reject_bh']))
    print('  %d conclusions change when the adjustment is applied'
          % o['n_changed_by_adjustment'])
    print()
    print('  every stated test, with its unit of independence:')
    for r in rows:
        if r['p'] != r['p']:
            print('    %-9s %-56s %-18s   not in the shipped reports'
                  % (r['family'], r['claim'][:56], r['unit']))
            continue
        tag = ('BH %.4f' % r['p_bh']) if 'p_bh' in r else \
              ('Holm %.4f over the pre-registered set'
               % r['p_holm_confirmatory'])
        print('    %-9s %-56s %-18s p = %-9.4g  family Holm %-7.4f %s'
              % (r['family'], r['claim'][:56], r['unit'], r['p'],
                 r['p_holm'], tag))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
