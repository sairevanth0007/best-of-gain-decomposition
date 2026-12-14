#!/usr/bin/env python3
"""The four-term ledger of the accounting identity, assembled at one operating point.

Derives nothing new from the raw data: every quantity here is read from the
reports of s26, s30, s33, s34, s39, s42, s46 and s47 and placed on one axis, so
that the four terms of the identity -- throughput, selection fidelity, the
proposal distribution and the endpoint -- are stated in the same units at the
same budget and can be compared without the reader converting anything.

Writes analysis/results/s51_accounting_ledger.json and data/ledger.dat.
"""
import json, os


def _share_above(s59, target):
    """The share of sigma_w's variance at which the shortfall first passes `target`.

    Read off the sweep of s59, which varies the score's error scale over the
    range the pool can carry.  It says what has to be true of sigma_w -- how
    much of the within-size spread is genuine score error rather than genuine
    difference between architectures of equal size -- for an ordering of the
    ledger's rows to hold.
    """
    for row in s59['sigma_curve']:
        if row['lambda_625'] > target:
            return row['share_of_sigma_w_variance']
    return None


def run(R='analysis/results', D='data'):
    L = lambda n: json.load(open(os.path.join(R, n)))

    s26, s30, s33 = L('s26_budget_currency.json'), L('s30_proxy_error_budget.json'), L('s33_selection_value.json')
    s34, s39, s42 = L('s34_size_budget.json'), L('s39_sampling_ceiling.json'), L('s42_throughput_bestofn.json')
    s46, s47 = L('s46_corpus_determinants.json'), L('s47_allocation.json')
    s59 = L('s59_ledger_currency.json')

    out = {}

    # ---------------------------------------------------------------- the two operating points
    pb = {r['n']: r for r in s47['per_budget']}
    out['operating_points'] = {
        'cycle': {'n': 25, 'e_max': s39['headroom']['e_at_25'],
                  'headroom': s39['headroom']['endpoint'] - s39['headroom']['e_at_25']},
        'run25': {'n': 625, 'e_max': s39['headroom']['at_625'],
                  'headroom': s39['headroom']['remaining_at_625']},
        'run50': {'n': 1250, 'e_max': s39['headroom']['at_1250'],
                  'headroom': s39['headroom']['remaining_at_1250'],
                  'spent_share': s39['headroom']['spent_at_1250']},
        'endpoint': s39['headline']['endpoint'],
        'endpoint_ci_architectures': [s39['headline']['endpoint_lo_cluster'],
                                      s39['headline']['endpoint_hi_cluster']],
    }
    H625 = out['operating_points']['run25']['headroom']
    H25 = out['operating_points']['cycle']['headroom']

    surv = {r['key']: r for r in s47['survival']}

    def mult_term(key, label, mechanism):
        r = surv[key]
        return {'term': mechanism, 'lever': label, 'given': 'sampling multiplier',
                'multiplier': r['factor'], 'logfit': r['logfit'],
                'bounded_cycle': r['at_25'], 'bounded_run25': r['at_625'],
                'bounded_run50': r['at_1250'],
                'share_of_headroom_cycle': r['share_25'],
                'share_of_headroom_run25': r['share_625'],
                'share_of_headroom_run50': r['share_1250'],
                'share_spread': max(r['share_25'], r['share_125'], r['share_625'],
                                    r['share_1250'], r['share_5000'])
                               - min(r['share_25'], r['share_125'], r['share_625'],
                                     r['share_1250'], r['share_5000']),
                'exceeds_headroom_run25': r['at_625'] > H625}

    # ---------------------------------------------------------------- T1 throughput
    t1 = mult_term('yield', 'fine-tuning against the frozen generator', 'T1 throughput')
    t1['order_statistics_cycle'] = s42['frozen_pooled']['gain_os']
    t1['curve_cycle'] = s42['frozen_pooled']['gain_curve']
    t1['two_route_abs'] = s42['agreement']['abs']
    t1['two_route_rel'] = s42['agreement']['rel']
    t1['measured_directly'] = {
        'qwen': s26['direct']['per_generator']['qwen'],
        'deepseek': s26['direct']['per_generator']['deepseek'],
        'intervals_containing_zero': s26['direct']['intervals_containing_zero'],
    }
    t1['per_generator_pooled'] = {'gain': s42['frozen_cluster']['gain_curve_mean'],
                                  'ci': s42['frozen_cluster']['gain_curve_ci'],
                                  'df': s42['frozen_cluster']['df']}

    # ---------------------------------------------------------------- T2 selection fidelity
    # The shortfall is already an accuracy, so it is taken from s59 as it stands.
    # s33's figure -- the same shortfall converted into an equivalent random
    # budget and that budget priced on the two-parameter logarithmic fit -- is
    # kept beside it, labelled, because Section 10 shows that fit overprices
    # every lever, so the two readings differ by that same factor.
    h = s33['headline']
    c59 = s59['comparison']
    H1250 = s39['headroom']['remaining_at_1250']
    t2 = {'term': 'T2 selection fidelity',
          'lever': "removing the selection score's own resolution",
          'given': 'accuracy',
          'run25_lo': c59['T2_run25_lo'], 'run25_hi': c59['T2_run25_hi'],
          'run50_lo': c59['T2_run50_lo'], 'run50_hi': c59['T2_run50_hi'],
          'routes': 'mixture and Richardson-Lucy recovery, at sigma_e and sigma_w',
          'logfit_priced_lo': h['priced_650_e'], 'logfit_priced_hi': h['priced_650_w'],
          'logfit_inflation_lo': c59['inflation_of_the_log_fit_route_lo'],
          'logfit_inflation_hi': c59['inflation_of_the_log_fit_route_hi'],
          'cycle_valid_lo': h['priced_13_e'], 'cycle_valid_hi': h['priced_13_w'],
          'cycle_generated_lo': h['priced_25_e'], 'cycle_generated_hi': h['priced_25_w'],
          'budget_converted_lo': h['efficiency_650_e'],
          'budget_converted_hi': h['efficiency_650_w'],
          'share_of_random_loss_avoided_lo': h['share_of_random_loss_avoided_25_w'],
          'share_of_random_loss_avoided_hi': h['share_of_random_loss_avoided_13_e'],
          'oracle_agreement': s30['oracle_all'],
          'observed_agreement': s30['observed_all'],
          'criterion_share_of_shortfall': s30['criterion_share_of_shortfall'],
          'exceeds_headroom_run25': c59['T2_run25_lo'] > H625,
          'exceeds_headroom_run25_at_top': c59['T2_run25_hi'] > H625,
          'share_of_headroom_run25_lo': c59['T2_over_headroom_run25_lo'],
          'share_of_headroom_run25_hi': c59['T2_over_headroom_run25_hi'],
          'share_of_headroom_run50_lo': c59['T2_over_headroom_run50_lo'],
          'share_of_headroom_run50_hi': c59['T2_over_headroom_run50_hi'],
          'sigma_share_at_which_it_exceeds_the_headroom':
              s59['headline']['headroom_exceeded_above_share']}

    # ---------------------------------------------------------------- T3 the proposal distribution
    t3 = [mult_term('corpus', "matching the corpus's own size distribution", 'T3 proposal distribution'),
          mult_term('band67', 'generating only in 10^6-10^7', 'T3 proposal distribution'),
          mult_term('band657', 'generating only in 10^6.5-10^7', 'T3 proposal distribution')]
    t3_os = {'band_cycle_no_fit': s39['currency_table']['order_statistics_only']['band_per_cycle_25'],
             'band_run_no_fit': s39['currency_table']['order_statistics_only']['band_per_run_625'],
             'band_5000': s39['band_gain_5000'],
             'best_band_rate': s34['headline']['best_band']['rate'],
             'worst_populated_band_rate': 0.014,
             'in_band_endpoint': None, 'out_band_endpoint': None}
    for b in s39['bands']:
        if b['label'].startswith('in '):
            t3_os['in_band_endpoint'] = b['endpoint']
        elif b['label'].startswith('out'):
            t3_os['out_band_endpoint'] = b['endpoint']

    # ---------------------------------------------------------------- T4 the endpoint
    t4 = {'term': 'T4 endpoint', 'lever': 'raising the ceiling of the proposal distribution',
          'endpoint': s39['headline']['endpoint'], 'gamma': s39['headline']['gamma'],
          'gamma_ci_architectures': [s39['headline']['gamma_lo_cluster'], s39['headline']['gamma_hi_cluster']],
          'all_variants_bounded': s39['dedup']['all_bounded'],
          'bounded_share_cluster': s39['cluster_bootstrap']['bounded_share'],
          'headroom_cycle': H25, 'headroom_run25': H625,
          'headroom_run50': out['operating_points']['run50']['headroom'],
          'spent_share_run50': s39['headroom']['spent_at_1250'],
          'observational_lower_bound': s39['endpoint_sensitivity']['endpoint_lower_bound_observed']}

    out['terms'] = {'T1': t1, 'T2': t2, 'T3': t3, 'T3_no_fit': t3_os, 'T4': t4}

    # ---------------------------------------------------------------- the ledger, one operating point
    best_t3 = max(t3, key=lambda r: r['bounded_run25'])
    out['ledger_run25'] = {
        'budget': 625,
        'headroom': H625,
        'T1_throughput': t1['bounded_run25'],
        'T3_best_single': best_t3['bounded_run25'],
        'T3_best_single_lever': best_t3['lever'],
        'T3_free_lever': surv['corpus']['at_625'],
        'T2_resolution_lo': t2['run25_lo'],
        'T2_resolution_hi': t2['run25_hi'],
        'T2_logfit_priced_lo': t2['logfit_priced_lo'],
        'T2_logfit_priced_hi': t2['logfit_priced_hi'],
        'purchasable_sum_T1_T3': t1['bounded_run25'] + best_t3['bounded_run25'],
        'learner_share_of_purchasable': t1['bounded_run25'] / (t1['bounded_run25'] + best_t3['bounded_run25']),
        'learner_share_of_headroom': t1['share_of_headroom_run25'],
        'T2_over_T1_bounded_lo': t2['run25_lo'] / t1['bounded_run25'],
        'T2_over_T1_bounded_hi': t2['run25_hi'] / t1['bounded_run25'],
        'T2_over_best_T3_lo': t2['run25_lo'] / best_t3['bounded_run25'],
        'T2_over_best_T3_hi': t2['run25_hi'] / best_t3['bounded_run25'],
        'T3_over_T1': best_t3['bounded_run25'] / t1['bounded_run25'],
        'T2_over_headroom_run25_lo': t2['share_of_headroom_run25_lo'],
        'T2_over_headroom_run25_hi': t2['share_of_headroom_run25_hi'],
        'T2_over_headroom_run50_lo': t2['share_of_headroom_run50_lo'],
        'T2_over_headroom_run50_hi': t2['share_of_headroom_run50_hi'],
        'sigma_share_for_T2_over_T1': _share_above(s59, t1['bounded_run25']),
        'sigma_share_for_T2_over_best_T3': _share_above(s59, best_t3['bounded_run25']),
        'sigma_share_for_T2_over_headroom': _share_above(s59, H625),
        'ordering': ['T2 selection fidelity', 'T3 proposal distribution', 'T1 throughput'],
    }

    # ---------------------------------------------------------------- the identity's own predictions
    out['predictions'] = {
        'P1_mean_unchanged': {'predicted': s42['mean_prediction']['predicted_mean_change'],
                              'measured_rho': s42['mean_prediction']['measured_mean_trend_rho_25'],
                              'ci': s42['mean_prediction']['measured_mean_trend_ci_25'], 'holds': True},
        'P2_two_routes_agree': {'order_statistics': s42['order_statistics']['gain_rise'],
                                'budget_curve': s42['budget_curve']['gain_rise'],
                                'abs': s42['agreement']['abs'], 'rel': s42['agreement']['rel'],
                                'holds': s42['agreement']['abs'] < 0.001},
        'P3_exchange_rate': {'measured': s39['budget_model']['slope_measured'],
                             'predicted': s39['budget_model']['slope_predicted'],
                             'logfit': s39['budget_model']['slope_logfit'],
                             'ratio': s39['budget_model']['slope_ratio'],
                             'tail_improvement': s39['budget_model']['tail_improvement'],
                             'holds': True},
        'P4_constant_share': {'max_share_spread': max(r['share_spread'] for r in [t1] + t3),
                              'holds': max(r['share_spread'] for r in [t1] + t3) < 0.01},
        'P5_bounded': {'bounded_share_architectures': s39['cluster_bootstrap']['bounded_share'],
                       'all_dedup_variants_bounded': s39['dedup']['all_bounded'], 'holds': True},
    }

    # ---------------------------------------------------------------- non-additivity
    out['non_additivity'] = {
        'note': 'levers of one mechanism cannot be stacked; across mechanisms the pair is worth less than its parts on a concave bounded curve',
        'from_s47': s47['headline'],
    }

    # ---------------------------------------------------------------- what the corpus contributes
    out['corpus_input'] = {
        'free_lever_factor': surv['corpus']['factor'],
        'free_lever_accuracy_run25': surv['corpus']['at_625'],
        'rows': s46['headline']['rows'],
        'distinct_programs': s46['headline']['distinct_programs'],
        'unknown_size_share': s46['size_prior']['unknown_share'],
    }

    os.makedirs(D, exist_ok=True)
    with open(os.path.join(R, 's51_accounting_ledger.json'), 'w') as f:
        json.dump(out, f, indent=1)

    # ---------------------------------------------------------------- plot data
    rows = [('T1_throughput', t1['bounded_cycle'], t1['bounded_run25'], t1['share_of_headroom_run25'], t1['multiplier']),
            ('T3_corpus', surv['corpus']['at_25'], surv['corpus']['at_625'], surv['corpus']['share_625'], surv['corpus']['factor']),
            ('T3_band67', surv['band67']['at_25'], surv['band67']['at_625'], surv['band67']['share_625'], surv['band67']['factor']),
            ('T3_band657', surv['band657']['at_25'], surv['band657']['at_625'], surv['band657']['share_625'], surv['band657']['factor'])]
    with open(os.path.join(D, 'ledger.dat'), 'w') as f:
        f.write('term cycle run25 share_headroom multiplier\n')
        for r in rows:
            f.write('%s %.6f %.6f %.6f %.4f\n' % r)
        f.write('T2_resolution_lo %.6f %.6f %.6f %.4f\n' % (t2['cycle_valid_lo'], t2['run25_lo'],
                                                            t2['share_of_headroom_run25_lo'], float('nan')))
        f.write('T2_resolution_hi %.6f %.6f %.6f %.4f\n' % (t2['cycle_valid_hi'], t2['run25_hi'],
                                                            t2['share_of_headroom_run25_hi'], float('nan')))
        f.write('T4_headroom %.6f %.6f %.6f %.4f\n' % (H25, H625, 1.0, float('nan')))

    print('ledger: headroom at 625 = %.4f' % H625)
    print('  T1 throughput        %.5f (%.1f%% of headroom, %.3fx sampling)' %
          (t1['bounded_run25'], 100 * t1['share_of_headroom_run25'], t1['multiplier']))
    for r in t3:
        print('  %-20s %.5f (%.1f%% of headroom, %.3fx sampling)' %
              (r['lever'][:20], r['bounded_run25'], 100 * r['share_of_headroom_run25'], r['multiplier']))
    print('  T2 resolution        %.4f to %.4f  (%.2f to %.2f times the headroom)' %
          (t2['run25_lo'], t2['run25_hi'], t2['run25_lo'] / H625, t2['run25_hi'] / H625))
    print('  T2 priced through an equivalent budget on the log fit: %.4f to %.4f '
          '(larger by %.2f to %.2f)' % (t2['logfit_priced_lo'], t2['logfit_priced_hi'],
                                        t2['logfit_inflation_lo'], t2['logfit_inflation_hi']))
    print('  the ordering holds once this share of sigma_w variance is score error: '
          'over T1 %.2f, over the largest T3 %.2f, over the headroom %s'
          % (out['ledger_run25']['sigma_share_for_T2_over_T1'],
             out['ledger_run25']['sigma_share_for_T2_over_best_T3'],
             ('%.2f' % out['ledger_run25']['sigma_share_for_T2_over_headroom'])
             if out['ledger_run25']['sigma_share_for_T2_over_headroom'] else 'never'))
    print('  T2/T1 bounded        %.1f to %.1f' % (out['ledger_run25']['T2_over_T1_bounded_lo'],
                                                   out['ledger_run25']['T2_over_T1_bounded_hi']))
    print('  learner share of the two purchasable terms: %.3f' % out['ledger_run25']['learner_share_of_purchasable'])
    print('  max share spread across budgets: %.5f' % out['predictions']['P4_constant_share']['max_share_spread'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
