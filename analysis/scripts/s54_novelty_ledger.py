#!/usr/bin/env python3
"""The five things this article adds, and the take-aways, assembled from the reports.

Derives nothing new from the raw data.  Every quantity here is read from the
reports of s1, s2, s4, s22, s36, s39, s42, s44, s45, s46, s47, s49, s50, s51,
s52 and s53 and attached to the claim it carries, so that what is new, the
results that carry it, and the theoretical and practical consequences are
stated in one place, in the same units as the sections that establish them, and
can be checked one number at a time.

Three things the article asserts about itself become computed quantities here.
Each novelty is given the factor by which it changes the picture against the
alternative a reader would otherwise use -- the logarithmic budget fit, a
testbed chosen for convenience, the usual attribution to the learner, the
confidence interval for the mean.  Each of the five predictions of the identity
is given its discrepancy on the scale of the quantity it predicts, so the five
are comparable.  And every number the Conclusion states is collected into one
flat block, so the verifier checks the Conclusion the same way it checks the
analysis sections.

Writes analysis/results/s54_novelty_ledger.json, data/novelty.dat and
data/predictions.dat.
"""
import json, os


def run(R='analysis/results', D='data'):
    L = lambda n: json.load(open(os.path.join(R, n)))

    s1, s2, s4 = L('s1_heldout_trajectory.json'), L('s2_stopping_rule.json'), L('s4_failure_modes.json')
    s22, s36, s39 = L('s22_single_run_risk.json'), L('s36_turn_validation.json'), L('s39_sampling_ceiling.json')
    s42, s44, s45 = L('s42_throughput_bestofn.json'), L('s44_significance_audit.json'), L('s45_conformal_stop.json')
    s46, s47 = L('s46_corpus_determinants.json'), L('s47_allocation.json')
    s49, s50 = L('s49_interval_calibration.json'), L('s50_prospective_power.json')
    s51, s52, s53 = L('s51_accounting_ledger.json'), L('s52_identifiability.json'), L('s53_replication_units.json')

    out = {}
    led = s51['ledger_run25']
    pred = s51['predictions']
    ar = s52['at_risk']
    surv = {r['key']: r for r in s47['survival']}

    # ------------------------------------------------------------------ the five predictions
    # Each prediction is scored as a discrepancy on the scale of the quantity it
    # predicts, so that five statements in five different units can be read on
    # one axis.  The scale is named for every entry rather than assumed.
    p1 = pred['P1_mean_unchanged']
    half = (p1['ci'][1] - p1['ci'][0]) / 2.0
    p3 = pred['P3_exchange_rate']
    smallest_share = min(s51['non_additivity']['from_s47']['headroom_share_corpus'],
                         s51['non_additivity']['from_s47']['headroom_share_yield'],
                         s51['non_additivity']['from_s47']['headroom_share_band67'],
                         s51['non_additivity']['from_s47']['headroom_share_band657_25'])
    predictions = [
        {'id': 'P1', 'claim': 'a pure throughput gain leaves the per-candidate mean where it was',
         'predicted': 0.0, 'measured': p1['measured_rho'], 'ci': p1['ci'],
         'scale': 'half-width of the measured interval', 'scale_value': half,
         'discrepancy': abs(p1['measured_rho'] - p1['predicted']) / half,
         'alternative': None, 'holds': p1['holds']},
        {'id': 'P2', 'claim': 'two routes with no fitted quantity in common price the same gain alike',
         'predicted': pred['P2_two_routes_agree']['order_statistics'],
         'measured': pred['P2_two_routes_agree']['budget_curve'],
         'ci': None, 'scale': 'the effect being priced',
         'scale_value': pred['P2_two_routes_agree']['budget_curve'],
         'discrepancy': pred['P2_two_routes_agree']['rel'],
         'alternative': None, 'holds': pred['P2_two_routes_agree']['holds']},
        {'id': 'P3', 'claim': "the exchange rate follows from the loop's own logged scores",
         'predicted': p3['predicted'], 'measured': p3['measured'], 'ci': None,
         'scale': 'the measured exchange rate', 'scale_value': p3['measured'],
         'discrepancy': abs(p3['predicted'] / p3['measured'] - 1.0),
         'alternative': abs(p3['logfit'] / p3['measured'] - 1.0),
         'alternative_label': 'the logarithmic fit an observed sweep invites',
         'holds': p3['holds']},
        {'id': 'P4', 'claim': 'each lever keeps a constant share of a shrinking headroom',
         'predicted': 0.0, 'measured': pred['P4_constant_share']['max_share_spread'],
         'ci': None, 'scale': "the smallest lever's own share",
         'scale_value': smallest_share,
         'discrepancy': pred['P4_constant_share']['max_share_spread'] / smallest_share,
         'alternative': None, 'holds': pred['P4_constant_share']['holds']},
        {'id': 'P5', 'claim': 'the candidate pool has a finite upper endpoint',
         'predicted': 1.0, 'measured': pred['P5_bounded']['bounded_share_architectures'],
         'ci': None, 'scale': 'the share of resampled fits required to be bounded',
         'scale_value': 1.0,
         'discrepancy': 1.0 - pred['P5_bounded']['bounded_share_architectures'],
         'alternative': None, 'holds': pred['P5_bounded']['holds']},
    ]
    out['predictions'] = predictions
    out['predictions_summary'] = {
        'n': len(predictions), 'n_hold': sum(1 for p in predictions if p['holds']),
        'worst_discrepancy': max(p['discrepancy'] for p in predictions),
        'worst_id': max(predictions, key=lambda p: p['discrepancy'])['id'],
        'all_below_one_scale': all(p['discrepancy'] < 1.0 for p in predictions),
    }

    # ------------------------------------------------------------------ what quoting on the bounded curve costs
    # Every price in the article is quoted on the bounded curve rather than on
    # the logarithmic fit a budget sweep invites.  The ratio of the two is the
    # size of that decision, and it is the same decision for all four levers.
    ratios = {k: surv[k]['logfit'] / surv[k]['at_625'] for k in surv}
    out['price_deflation'] = {
        'per_lever': ratios,
        'min': min(ratios.values()), 'max': max(ratios.values()),
        'mean': sum(ratios.values()) / len(ratios),
        'reading': 'quoting on the bounded curve instead of the logarithmic fit '
                   'divides every price in the ledger by this factor at a 25-cycle run',
    }

    # ------------------------------------------------------------------ the five novelties
    novelties = [
        {'id': 'N1',
         'headline': 'the reported outcome is an order statistic, so the accounting is exhaustive '
                     'and testable before it is used',
         'what_was_available': 'a verdict on one pipeline, with the gain attributed to the '
                               'fine-tuning in the aggregate',
         'what_is_added': 'four terms that exhaust the ways a best-of can move, and five '
                          'predictions that can fail before any price is believed',
         'factor': p3['tail_improvement'],
         'factor_label': 'times closer to the measured budget curve than the logarithmic fit, '
                         'beyond 150 candidates',
         'carries': ['s42', 's39', 's51'],
         'numbers': {'terms': 4, 'predictions': len(predictions),
                     'predictions_hold': sum(1 for p in predictions if p['holds']),
                     'two_route_abs': pred['P2_two_routes_agree']['abs'],
                     'two_route_rel': pred['P2_two_routes_agree']['rel'],
                     'exchange_rate_ratio': p3['ratio'],
                     'tail_improvement': p3['tail_improvement']}},
        {'id': 'N2',
         'headline': 'one currency with a ceiling, both read off the scores the loop already logs',
         'what_was_available': 'gains reported in their own units, and budget curves fitted to an '
                               'observed sweep, which no finite budget ever reaches the end of',
         'what_is_added': 'every effect quoted as the sampling multiplier that would buy it and '
                          'converted on the expected maximum of n draws from the loop\'s own pool, '
                          'whose fitted upper endpoint supplies the total the other terms are '
                          'shares of',
         'factor': sum(ratios.values()) / len(ratios),
         'factor_label': 'the factor by which the bounded curve deflates every price the '
                         'logarithmic fit would report at a 25-cycle run',
         'carries': ['s26', 's39', 's47'],
         'numbers': {'endpoint': s39['headline']['endpoint'],
                     'headroom_run25': led['headroom'],
                     'spent_share_run50': s39['headroom']['spent_at_1250'],
                     'gamma': s51['terms']['T4']['gamma'],
                     'bounded_share': pred['P5_bounded']['bounded_share_architectures'],
                     'deflation_mean': sum(ratios.values()) / len(ratios)}},
        {'id': 'N3',
         'headline': 'five conditions decide whether a ledger has four rows, so the testbed is a '
                     'requirement and not a sample',
         'what_was_available': 'a setting chosen for convenience, and no statement of what it has '
                               'to admit before an attribution is identified',
         'what_is_added': 'the observability condition of every row, the one most settings fail, '
                          'and the price of failing it',
         'factor': ar['share_of_headroom_lo'],
         'factor_label': 'times the whole headroom, the worth of the row a testbed that cannot '
                         'measure its own criterion loses',
         'carries': ['s52', 's53'],
         'numbers': {'conditions': s52['summary']['n_conditions'], 'met': s52['summary']['n_met'],
                     'rows_covered': s52['summary']['n_rows_covered'],
                     'rows_without_i2': ar['rows_measurable_without'],
                     'at_risk_share_lo': ar['share_of_headroom_lo'],
                     'at_risk_share_hi': ar['share_of_headroom_hi'],
                     'stated_tests': s53['not_a_unit']['n_tests'],
                     'tests_with_task_unit': s53['not_a_unit']['n_tests_with_task_unit']}},
        {'id': 'N4',
         'headline': 'one ledger filled in completely, with the learner smallest and the measuring '
                     'instrument largest',
         'what_was_available': 'the fine-tuning credited with the result, and the selection score '
                               'treated as a fixed part of the apparatus',
         'what_is_added': 'all four terms priced at one operating point, the learner at 11% of the '
                          'headroom and the resolution of the one-epoch score above the whole of it',
         'factor': led['T2_over_T1_bounded_lo'],
         'factor_label': "times the fine-tuning, the worth of the selection score's own resolution",
         'carries': ['s51', 's30', 's33', 's34'],
         'numbers': {'budget': led['budget'], 'headroom': led['headroom'],
                     'T1': led['T1_throughput'], 'T3_free': led['T3_free_lever'],
                     'T3_best': led['T3_best_single'],
                     'T2_lo': led['T2_resolution_lo'], 'T2_hi': led['T2_resolution_hi'],
                     'T2_over_T1_lo': led['T2_over_T1_bounded_lo'],
                     'T2_over_T1_hi': led['T2_over_T1_bounded_hi'],
                     'T2_over_headroom_lo': ar['share_of_headroom_lo'],
                     'T2_over_headroom_hi': ar['share_of_headroom_hi'],
                     'learner_share_of_headroom': led['learner_share_of_headroom'],
                     'learner_share_of_purchasable': led['learner_share_of_purchasable'],
                     'share_spread': pred['P4_constant_share']['max_share_spread']}},
        {'id': 'N5',
         'headline': 'the instruments turned on the measurement itself, at no cost in runs',
         'what_was_available': 'a threshold the reporting runs happen to maximise, intervals '
                               'offered without coverage, two estimates of one quantity both '
                               'reported, and open questions left unpriced',
         'what_is_added': 'a stopping rule with the distribution-free risk its runs support, every '
                          "interval scored by leaving one run out, the article's two estimates of "
                          'the learner reconciled, and every remaining question priced in runs, '
                          'candidates, architectures or models',
         'factor': s49['headline']['pi_covered'] / s49['headline']['ci_covered'],
         'factor_label': 'times the coverage of the confidence interval for the mean, over the same '
                         '108 leave-one-run-out folds',
         'carries': ['s45', 's49', 's48', 's50', 's22'],
         'numbers': {'folds': s49['headline']['folds'], 'pi_covered': s49['headline']['pi_covered'],
                     'ci_covered': s49['headline']['ci_covered'],
                     'df_covered': s49['headline']['df_covered'],
                     'conformal_threshold': s45['headline']['conformal_threshold'],
                     'risk_bound': s45['headline']['risk_bound'],
                     'article_threshold': s45['headline']['article_threshold'],
                     'single_run_rate': s22['family_rate_positive'],
                     'single_run_nominal': s22['nominal'],
                     'runs_for_yardstick': s50['headline']['runs_for_yardstick'],
                     'candidates_for_ceiling': s50['headline']['candidates_for_ceiling'],
                     'unpowered': len(s50['unpowered'])}},
    ]
    out['novelties'] = novelties

    # ------------------------------------------------------------------ the results that carry them
    bright = [
        {'id': 'R1', 'what': 'the learner is the smallest purchasable term',
         'value': led['T1_throughput'], 'unit': 'best one-epoch accuracy at 625 candidates',
         'context': led['learner_share_of_headroom'], 'context_label': 'share of the headroom',
         'section': 'ledger'},
        {'id': 'R2', 'what': "the selection score's own resolution is the largest term",
         'value': led['T2_resolution_lo'], 'value_hi': led['T2_resolution_hi'],
         'unit': 'best one-epoch accuracy over a 50-cycle run',
         'context': ar['share_of_headroom_lo'], 'context_hi': ar['share_of_headroom_hi'],
         'context_label': 'multiples of the whole headroom', 'section': 'ledger'},
        {'id': 'R3', 'what': 'what the fine-tuning buys is validity, not quality',
         'value': s4['pooled']['valid']['ft'], 'value_from': s4['pooled']['valid']['fz'],
         'unit': 'share of generated answers that are trainable architectures',
         'context': pred['P1_mean_unchanged']['measured_rho'],
         'context_label': 'pooled per-candidate accuracy trend', 'section': 'T1'},
        {'id': 'R4', 'what': 'the term the loop does move expires, and the loop can see it coming',
         'value': min(v['probe_cycle_min'] for v in s1['per_run'].values()),
         'value_hi': max(v['probe_cycle_min'] for v in s1['per_run'].values()),
         'unit': 'cycle of the held-out minimum',
         'context': s36['all_turn']['sign_p'], 'context_label': 'sign test over 12 of 12 runs',
         'section': 'clock'},
        {'id': 'R5', 'what': 'one run of this loop with a free choice of metric reports an improvement',
         'value': s22['family_rate_positive'], 'unit': 'share of single-run horizons',
         'context': s22['nominal'], 'context_label': 'nominal rate', 'section': 'design'},
    ]
    out['bright_results'] = bright

    # ------------------------------------------------------------------ the take-aways
    fr = s51['non_additivity']['from_s47']
    out['takeaways'] = {
        'theory': [
            {'id': 'TH1', 'claim': 'a reported self-improvement is an order statistic, so four '
                                   'terms exhaust it and a loop that does not separate them has '
                                   'not located its own result',
             'numbers': {'terms': 4, 'predictions_hold': sum(1 for p in predictions if p['holds'])}},
            {'id': 'TH2', 'claim': 'the total is finite and mostly spent, so the levers compete for '
                                   'a known quantity rather than accumulating',
             'numbers': {'endpoint': s39['headline']['endpoint'],
                         'headroom_run25': led['headroom'],
                         'spent_share_run50': s39['headroom']['spent_at_1250']}},
            {'id': 'TH3', 'claim': 'a term that is partly a displacement of the score rather than '
                                   'a spread cannot be bought off by sampling at any budget',
             'numbers': {'T2_over_headroom_lo': ar['share_of_headroom_lo'],
                         'T2_over_headroom_hi': ar['share_of_headroom_hi'],
                         'oracle_agreement': s51['terms']['T2']['oracle_agreement']}},
            {'id': 'TH4', 'claim': 'each lever keeps a near-constant share of a shrinking headroom, '
                                   'so the amounts depend on the budget and the ordering does not',
             'numbers': {'share_spread': pred['P4_constant_share']['max_share_spread'],
                         'budget_lo': 25, 'budget_hi': 5000}},
            {'id': 'TH5', 'claim': 'identifiability, not sample size, decides where a second ledger '
                                   'is worth filling in',
             'numbers': {'conditions': s52['summary']['n_conditions'],
                         'rows_without_i2': ar['rows_measurable_without'],
                         'tests_with_task_unit': s53['not_a_unit']['n_tests_with_task_unit']}},
        ],
        'practice': [
            {'id': 'PR1', 'claim': 'measure the resolution of the score before buying anything; it '
                                   'needs no full training',
             'numbers': {'T2_lo': led['T2_resolution_lo'], 'T2_hi': led['T2_resolution_hi'],
                         'observed_agreement': s51['terms']['T2']['observed_agreement']}},
            {'id': 'PR2', 'claim': 'spend on the distribution the generator writes, because the '
                                   'ceiling is a property of it',
             'numbers': {'T3_best': led['T3_best_single'], 'T1': led['T1_throughput'],
                         'T3_over_T1': led['T3_over_T1']}},
            {'id': 'PR3', 'claim': 'curate the corpus by the covariate the generator inherits: the '
                                   'one entry in the ledger that costs no GPU',
             'numbers': {'factor': s46['headline']['corpus_factor'],
                         'worth': led['T3_free_lever'],
                         'unknown_size_share': s46['headline']['unknown_share']}},
            {'id': 'PR4', 'claim': 'cap the fine-tuning at the turn, which the loop can detect from '
                                   'what it already logs',
             'numbers': {'threshold': s45['headline']['article_threshold'],
                         'conformal_threshold': s45['headline']['conformal_threshold'],
                         'risk_bound': s45['headline']['risk_bound'],
                         'forgone': sum(v['forgone'] for v in s2.values()) / len(s2),
                         'saved_lo': min(v['candidates_saved'] for v in s2.values()),
                         'saved_hi': max(v['candidates_saved'] for v in s2.values())}},
            {'id': 'PR5', 'claim': 'do not add the rows, and decide depth against breadth on the '
                                   'breakeven rather than on a preference',
             'numbers': {'pair_loss': fr['stack_share_lost_25'],
                         'lam_star_run': fr['lam_star_1250'],
                         'per_cycle_never_pays': fr['per_cycle_never_pays']}},
            {'id': 'PR6', 'claim': 'report a ledger and replicate runs, because one run of such a '
                                   'loop can be made to report an improvement',
             'numbers': {'single_run_rate': s22['family_rate_positive'],
                         'cells_significant': s22['significant'], 'cells': s22['cells'],
                         'pi_covered': s49['headline']['pi_covered'],
                         'ci_covered': s49['headline']['ci_covered'],
                         'folds': s49['headline']['folds']}},
        ],
    }

    # ------------------------------------------------------------------ what the Conclusion states
    out['headline'] = {
        'novelties': len(novelties),
        'predictions': len(predictions),
        'predictions_hold': sum(1 for p in predictions if p['holds']),
        'worst_prediction_discrepancy': max(p['discrepancy'] for p in predictions),
        'deflation_mean': sum(ratios.values()) / len(ratios),
        'deflation_min': min(ratios.values()), 'deflation_max': max(ratios.values()),
        'budget': led['budget'], 'headroom': led['headroom'],
        'endpoint': s39['headline']['endpoint'],
        'spent_share_run50': s39['headroom']['spent_at_1250'],
        'T1': led['T1_throughput'], 'T3_free': led['T3_free_lever'],
        'T3_best': led['T3_best_single'],
        'T2_lo': led['T2_resolution_lo'], 'T2_hi': led['T2_resolution_hi'],
        'T2_over_T1_lo': led['T2_over_T1_bounded_lo'],
        'T2_over_T1_hi': led['T2_over_T1_bounded_hi'],
        'T2_over_headroom_lo': ar['share_of_headroom_lo'],
        'T2_over_headroom_hi': ar['share_of_headroom_hi'],
        'learner_share_of_headroom': led['learner_share_of_headroom'],
        'learner_share_of_purchasable': led['learner_share_of_purchasable'],
        'T3_over_T1': led['T3_over_T1'],
        'share_spread': pred['P4_constant_share']['max_share_spread'],
        'two_route_abs': pred['P2_two_routes_agree']['abs'],
        'two_route_rel': pred['P2_two_routes_agree']['rel'],
        'exchange_rate_ratio': p3['ratio'], 'tail_improvement': p3['tail_improvement'],
        'bounded_share': pred['P5_bounded']['bounded_share_architectures'],
        'valid_ft': s4['pooled']['valid']['ft'], 'valid_fz': s4['pooled']['valid']['fz'],
        'mean_trend': pred['P1_mean_unchanged']['measured_rho'],
        'turn_lo': min(v['probe_cycle_min'] for v in s1['per_run'].values()),
        'turn_hi': max(v['probe_cycle_min'] for v in s1['per_run'].values()),
        'turn_sign_p': s36['all_turn']['sign_p'], 'turn_runs': s36['all_turn']['n'],
        'hp_lo': min(v['hp_at_min'] for v in s1['per_run'].values()),
        'hp_hi': max(v['hp_at_min'] for v in s1['per_run'].values()),
        'conformal_threshold': s45['headline']['conformal_threshold'],
        'risk_bound': s45['headline']['risk_bound'],
        'forgone': sum(v['forgone'] for v in s2.values()) / len(s2),
        'pi_covered': s49['headline']['pi_covered'], 'ci_covered': s49['headline']['ci_covered'],
        'folds': s49['headline']['folds'],
        'single_run_rate': s22['family_rate_positive'],
        'pair_loss': fr['stack_share_lost_25'], 'lam_star_run': fr['lam_star_1250'],
        'corpus_factor': s46['headline']['corpus_factor'],
        'conditions': s52['summary']['n_conditions'], 'conditions_met': s52['summary']['n_met'],
        'rows_without_i2': ar['rows_measurable_without'],
        'stated_tests': s53['not_a_unit']['n_tests'],
        'tests_with_task_unit': s53['not_a_unit']['n_tests_with_task_unit'],
        'confirmatory': s44['overall']['n_confirmatory'],
        'exploratory': s44['overall']['n_exploratory'],
        'runs_for_yardstick': s50['headline']['runs_for_yardstick'],
        'candidates_for_ceiling': s50['headline']['candidates_for_ceiling'],
    }

    with open(os.path.join(R, 's54_novelty_ledger.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(D, 'novelty.dat'), 'w') as fh:
        fh.write('id factor label\n')
        for n in novelties:
            fh.write('%s %.4f "%s"\n' % (n['id'], n['factor'], n['factor_label']))

    with open(os.path.join(D, 'predictions.dat'), 'w') as fh:
        fh.write('id discrepancy alternative scale\n')
        for p in predictions:
            fh.write('%s %.6f %s "%s"\n'
                     % (p['id'], p['discrepancy'],
                        ('%.6f' % p['alternative']) if p['alternative'] is not None else 'NA',
                        p['scale']))

    print('s54 what this article adds, and the take-aways, in one place')
    print('  %d novelties, %d predictions, %d hold; the worst discrepancy is %s at %.3f of its '
          'own scale' % (len(novelties), len(predictions),
                         sum(1 for p in predictions if p['holds']),
                         out['predictions_summary']['worst_id'],
                         out['predictions_summary']['worst_discrepancy']))
    for n in novelties:
        print('    %s %-72s %6.2f x %s' % (n['id'], n['headline'][:72], n['factor'],
                                           n['factor_label'][:58]))
    print('  at %d candidates, headroom %.4f to an endpoint of %.4f, %.1f%% of it already spent '
          'at a 50-cycle run' % (led['budget'], led['headroom'], s39['headline']['endpoint'],
                                 100 * s39['headroom']['spent_at_1250']))
    print('    the learner %+.4f (%.1f%% of the headroom, %.1f%% of what sampling can buy), the '
          'free corpus lever %+.4f, the tightest size band %+.4f, the score\'s resolution %+.4f '
          'to %+.4f (%.0f%% to %.0f%% of the headroom, %.0f to %.0f times the learner)'
          % (led['T1_throughput'], 100 * led['learner_share_of_headroom'],
             100 * led['learner_share_of_purchasable'], led['T3_free_lever'],
             led['T3_best_single'], led['T2_resolution_lo'], led['T2_resolution_hi'],
             100 * ar['share_of_headroom_lo'], 100 * ar['share_of_headroom_hi'],
             led['T2_over_T1_bounded_lo'], led['T2_over_T1_bounded_hi']))
    print('  quoting on the bounded curve rather than the logarithmic fit deflates every price by '
          '%.2f to %.2f (mean %.2f)' % (min(ratios.values()), max(ratios.values()),
                                        sum(ratios.values()) / len(ratios)))
    print('  take-aways: %d theoretical, %d practical, every one of them carrying its own numbers'
          % (len(out['takeaways']['theory']), len(out['takeaways']['practice'])))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
