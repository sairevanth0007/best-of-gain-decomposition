#!/usr/bin/env python3
"""Every claim the front matter makes, with the report that carries it.

The front matter -- the title, the structured abstract and the contribution
list of Section 1 -- is the part of the article a reader is certain to read,
and the only part that states numbers from all four rows of the ledger at
once.  It is therefore held to the same standard as the analysis sections:
each of its quantitative claims is registered here against the report it comes
from, so the verifier checks the front matter the way it checks Section 11, and
a number cannot drift in the abstract while staying correct in the section that
establishes it.

Each entry records where the claim is written -- `abstract` for the structured
abstract, `contributions` for the contribution list and the novelty table that
follow it -- so that s56 can check the text of main.tex against this register
in both directions: no number in the abstract that is unregistered here, and no
claim registered as the abstract's that the abstract does not in fact make.

Derives nothing new from the raw data.  Every value is read from the reports of
s1, s2, s4, s17, s22, s30, s36, s38, s39, s40, s42, s45, s47, s49, s51, s52,
s53, s54, s62, s70 and s75, and attached to the sentence that states it, with the form in
which the article writes it recorded next to the full-precision value, so that
the rounding is auditable too.

The five novelty statements are registered the same way: each carries the
factor by which it changes the picture against the alternative a reader would
otherwise use, read from s54, so the front matter, Table 2 and Section 15.1
cannot state different factors for the same novelty.

The title states no superlative.  It asserts two things -- that a reported
best-of gain decomposes into exactly four terms, because the reported outcome
is an order statistic; and that the framework which prices those four terms is
supplied, instruments and worked ledger included -- and each is registered as a
count rather than as an ordering.  The question the title asks, where the gains
come from, is answered by the ledger and not by the title.  The ordering of the
terms is therefore a result, stated in the abstract's Conclusions and in
Section 15.1, so it is registered separately: the three priced terms are placed
on one axis at each operating point and the rank of each is read off, on the
same bases the ledger of Section 11 uses, including the one basis at a cycle's
budget on which the resolution sits just below the tightest size band.  T3 carries alternative levers rather than a sum, so the
term's worth is its best single lever and the corpus-match lever, which is
smaller than the learner, is recorded as a sub-entry of T3 and not as a term.

Writes analysis/results/s55_abstract_claims.json, data/abstract.dat and
data/title.dat.
"""
import json, os

N_INSTRUMENTS = 28          # the standalone instruments of Section 12
N_ROWS = 4                  # rows of the identity, all four filled in here
RUN_EVALUATIONS = 1250      # candidates a 50-cycle run evaluates, 25 per cycle

TITLE_TEXT = ("Where Do Best-of Gains in Self-Training Come From? "
              "A Four-Term Accounting Framework")


def run(R='analysis/results', D='data'):
    L = lambda n: json.load(open(os.path.join(R, n)))

    s1, s2, s4 = L('s1_heldout_trajectory.json'), L('s2_stopping_rule.json'), L('s4_failure_modes.json')
    s17, s22 = L('s17_size_score.json'), L('s22_single_run_risk.json')
    s30, s36, s38 = L('s30_proxy_error_budget.json'), L('s36_turn_validation.json'), L('s38_curve_swing.json')
    s39, s40 = L('s39_sampling_ceiling.json'), L('s40_stop_operating.json')
    s45, s47 = L('s45_conformal_stop.json'), L('s47_allocation.json')
    s49, s51 = L('s49_interval_calibration.json'), L('s51_accounting_ledger.json')
    s52, s53, s54 = L('s52_identifiability.json'), L('s53_replication_units.json'), L('s54_novelty_ledger.json')
    s62, s63 = L('s62_pool_richness.json'), L('s63_effective_budget.json')
    s69, s70 = L('s69_second_pool.json'), L('s70_shortfall_calibration.json')
    s71 = L('s71_ledger_robustness.json')
    s73, s75 = L('s73_key_resolution.json'), L('s75_endpoint_freebound.json')
    s76, s77 = L('s76_proxy_ceiling.json'), L('s77_null_loop.json')
    s78, s80 = L('s78_turn_precision.json'), L('s80_practice_cost.json')

    H = s54['headline']
    led = s51['ledger_run25']
    ar = s52['at_risk']
    axes = {a['axis']: a['n'] for a in s53['ladder']}
    band = next(b for b in s30['bands'] if b['lo'] == 0.0 and b['hi'] == 0.01)
    # the wider of the two size bands, the row beside T3_best_single in the
    # ledger, selected by its lever rather than by its value
    t3_wider = next(t['bounded_run25'] for t in s51['terms']['T3']
                    if t['lever'] == 'generating only in 10^6-10^7')
    saved = [v['candidates_saved'] for v in s2.values()]
    share_saved_lo = min(saved) / RUN_EVALUATIONS
    share_saved_hi = max(saved) / RUN_EVALUATIONS
    exchange_err = abs(H['exchange_rate_ratio'] - 1.0)

    # ------------------------------------------------------------------ the register
    # One entry per quantitative claim of the front matter, in the order the
    # article makes them.  `written` is the form the article uses, `value` the
    # full-precision quantity the report carries, `where` the part of the front
    # matter that states it, `source` the script that establishes it.
    def c(cid, section, where, claim, value, written, unit, source, value_hi=None):
        e = {'id': cid, 'section': section, 'where': where, 'claim': claim,
             'value': value, 'written': written, 'unit': unit, 'source': source}
        if value_hi is not None:
            e['value_hi'] = value_hi
        return e

    claims = [
        # --- Objectives: the identity, the instruments and the conditions
        c('A1', 'objectives', 'abstract', 'an order statistic has exactly four inputs',
          N_ROWS, '4', 'terms of the identity', 's51'),
        c('A2', 'objectives', 'abstract', 'five observability conditions, all met here',
          s52['summary']['n_conditions'], '5', 'conditions', 's52'),
        c('A3', 'objectives', 'abstract', 'rows a setting that misses the binding condition still returns',
          ar['rows_measurable_without'], '3', 'rows still measurable', 's52'),
        c('A4', 'objectives', 'abstract', 'instruments that read nothing but logs such a loop already keeps',
          N_INSTRUMENTS, '28', 'standalone instruments', 'sec:instruments'),
        c('A5', 'objectives', 'contributions',
          'a budget model closer to the measured curve than the logarithmic fit',
          H['tail_improvement'], '16x', 'times closer beyond 150 candidates', 's39'),
        c('A6', 'objectives', 'contributions',
          'the bounded curve deflates every price against the logarithmic fit',
          H['deflation_mean'], '3.8x', 'mean factor over the four levers', 's47/s54'),
        c('A7', 'objectives', 'contributions',
          'the row a testbed that cannot measure its own criterion loses',
          ar['share_of_headroom_lo'], '0.6x', 'times the whole headroom', 's52'),
        # --- Methods: the design
        c('A8', 'methods', 'abstract', 'code generators', axes['generator families'], '3',
          '7B code generators', 's53'),
        c('A9', 'methods', 'abstract', 'seeding arms', axes['seeding arms'], '2', 'arms', 's53'),
        c('A10', 'methods', 'abstract', 'runs at the 25-cycle horizon',
          axes['runs at 25 cycles'], '12', 'runs', 's53'),
        c('A11', 'methods', 'abstract', 'runs extended to 50 cycles',
          axes['runs extended to 50 cycles'], '6', 'runs', 's53'),
        c('A12', 'methods', 'abstract', 'candidates scored', axes['candidates scored'], '2,418',
          'candidates', 's39/s53'),
        c('A13', 'methods', 'abstract', 'candidates trained in full', s30['n_models'], '19',
          'models', 's30'),
        c('A14', 'methods', 'abstract', 'stated tests, none of them estimated over tasks',
          s53['not_a_unit']['n_tests_with_task_unit'], '0', 'tests taking the task as the unit',
          's53'),
        # --- Results: the predictions
        c('A15', 'results', 'abstract', 'all five predictions hold',
          H['predictions_hold'], '5', 'predictions that hold', 's54'),
        c('A16', 'results', 'abstract', 'two routes to the throughput term agree',
          H['two_route_abs'], '0.0002', 'accuracy', 's42'),
        c('A17', 'results', 'abstract', 'the pool predicts the exchange rate to within',
          exchange_err, '11%', 'share of the measured rate', 's39'),
        # --- Results: the ledger
        c('A18', 'results', 'abstract', 'candidates of a 25-cycle run', led['budget'], '625',
          'candidates', 's51'),
        c('A19', 'results', 'abstract', 'headroom at that operating point', led['headroom'],
          '0.0281', 'best one-epoch accuracy', 's51'),
        c('A20', 'results', 'abstract', "the pool's fitted upper endpoint", H['endpoint'],
          '0.7233', 'best one-epoch accuracy', 's39'),
        c('A21', 'results', 'abstract', 'the fine-tuning', led['T1_throughput'], '+0.0031',
          'best one-epoch accuracy at 625 candidates', 's51'),
        c('A22', 'results', 'abstract', "the fine-tuning's share of the headroom",
          led['learner_share_of_headroom'], '11.2%', 'share', 's51'),
        c('A23', 'results', 'abstract', "the generator's inherited size prior, free lever",
          led['T3_free_lever'], '+0.0013', 'best one-epoch accuracy at 625 candidates', 's51'),
        c('A24', 'results', 'abstract', "the generator's inherited size prior, tightest band",
          led['T3_best_single'], '+0.0082', 'best one-epoch accuracy at 625 candidates', 's51'),
        c('A25', 'results', 'abstract', "the one-epoch score's own resolution",
          led['T2_resolution_lo'], '+0.0167 to +0.0320', 'best one-epoch accuracy over a run',
          's59/s51', value_hi=led['T2_resolution_hi']),
        # The abstract states the wider size band beside the tightest one, the
        # bias-corrected span of the resolution, and both nonparametric readings
        # of the headroom; each is registered against the report that establishes
        # it, as every other quantity of the front matter is.
        c('A78', 'results', 'abstract', "the generator's inherited size prior, wider band",
          t3_wider, '+0.0060', 'best one-epoch accuracy at 625 candidates', 's51'),
        c('A79', 'results', 'abstract',
          "the resolution with each route corrected by its measured bias",
          s70['headline']['T2_corrected_lo'], '+0.0089 to +0.0404',
          'best one-epoch accuracy over a run', 's70',
          value_hi=s70['headline']['T2_corrected_hi']),
        c('A80', 'results', 'abstract', 'the headroom the counted ceiling leaves',
          s62['headline']['headroom_to_reachable_at_run25'], '+0.0143',
          'best one-epoch accuracy at 625 candidates', 's62'),
        c('A81', 'results', 'abstract',
          'the headroom the distribution-free anchor leaves',
          s75['ledger']['run25'], '+0.0157',
          'best one-epoch accuracy at 625 candidates', 's75'),
        c('A26', 'results', 'abstract', 'the resolution against the fine-tuning',
          led['T2_over_T1_bounded_lo'], '5 to 10x', 'times the fine-tuning', 's51',
          value_hi=led['T2_over_T1_bounded_hi']),
        c('A27', 'results', 'abstract', 'the resolution against the whole headroom',
          ar['share_of_headroom_lo'], '0.6 to 1.1x', 'times the headroom', 's52',
          value_hi=ar['share_of_headroom_hi']),
        # --- Results: validity, not quality
        c('A28', 'results', 'abstract', 'trainable share of generated answers, frozen control',
          s4['pooled']['valid']['fz'], '34.7%', 'share', 's4'),
        c('A29', 'results', 'abstract', 'trainable share of generated answers, fine-tuned',
          s4['pooled']['valid']['ft'], '52.2%', 'share', 's4'),
        c('A30', 'results', 'abstract', 'pooled per-candidate accuracy trend',
          H['mean_trend'], '-0.138', 'rank correlation with the cycle index', 's6/s51'),
        # --- Results: the score
        c('A31', 'results', 'abstract', 'the score difference below which agreement is chance',
          band['hi'], '0.01', 'one-epoch score', 's30'),
        c('A32', 'results', 'abstract', 'full training agrees with the score below d = 0.01',
          band['observed'], '51.1%', 'share of ordered pairs', 's30'),
        c('A33', 'results', 'abstract', 'the whole range the loop selects over',
          s38['selected_span'], '0.0606', 'one-epoch score', 's38'),
        c('A34', 'results', 'abstract', 'what the score mostly reads is architecture size',
          s17['generated']['rho'], '+0.484', 'rank correlation over 2,418 candidates', 's17'),
        # --- Results: the clock and the rule
        c('A35', 'results', 'abstract', 'earliest held-out minimum', H['turn_lo'], '18', 'cycle',
          's1'),
        c('A36', 'results', 'abstract', 'latest held-out minimum', H['turn_hi'], '35', 'cycle',
          's1'),
        c('A37', 'results', 'abstract', 'runs that turn, across two pipelines', H['turn_runs'],
          '12', 'runs', 's36'),
        c('A38', 'results', 'abstract', 'sign test over the runs that turn', H['turn_sign_p'],
          '4.9e-4', 'p', 's36'),
        c('A39', 'results', 'abstract',
          'the leave-one-run-out threshold locates the minimum within',
          s40['headline']['loro_max_offset'], '2', 'cycles late', 's40'),
        c('A40', 'results', 'abstract', 'best accuracy forgone by the rule', H['forgone'],
          '0.0055', 'best one-epoch accuracy', 's2'),
        c('A41', 'results', 'abstract',
          'distribution-free risk of stopping a further run early',
          H['risk_bound'], '1/7', 'probability', 's45'),
        c('A42', 'results', 'contributions', 'the ratio of the two losses at every minimum',
          H['hp_lo'], '1.82 to 2.06', 'held-out over training loss', 's1/s40',
          value_hi=H['hp_hi']),
        c('A43', 'results', 'contributions', 'evaluation budget returned by the rule',
          share_saved_lo, '30 to 64%', "share of a run's evaluations", 's2',
          value_hi=share_saved_hi),
        # --- Results: the measurement turned on itself
        c('A44', 'results', 'contributions', 'leave-one-run-out folds', H['folds'], '108',
          'folds', 's49'),
        c('A45', 'results', 'contributions', 'folds the prediction interval covers',
          H['pi_covered'], '102', 'folds', 's49'),
        c('A46', 'results', 'contributions',
          'folds the confidence interval for the mean covers',
          H['ci_covered'], '53', 'folds', 's49'),
        c('A47', 'results', 'contributions',
          'one run with a free choice of metric reports an improvement',
          H['single_run_rate'], '39%', 'share of single-run horizons', 's22'),
        # --- Conclusions
        c('A48', 'conclusions', 'contributions',
          'share of the total already spent by a 50-cycle run',
          H['spent_share_run50'], 'two thirds', 'share', 's39'),
        c('A49', 'conclusions', 'contributions',
          "the size band against the fine-tuning at a run's budget",
          H['T3_over_T1'], '2.6 times', 'times the fine-tuning', 's51'),
        c('A50', 'conclusions', 'contributions',
          'worth lost by the strongest pair of levers against its parts',
          H['pair_loss'], '8%', 'share', 's47'),
        # --- Results: the total counted rather than extrapolated
        c('A52', 'results', 'abstract',
          'distinct architectures the generator reaches',
          s62['richness']['chao1'], '1314', 'architectures', 's62'),
        c('A53', 'results', 'abstract', 'distinct architectures already drawn',
          s62['pool']['distinct'], '575', 'parameter counts', 's62'),
        c('A54', 'results', 'abstract',
          'the best the generator can ever report, counted over its reachable set',
          s62['headline']['reachable_ceiling_generous'], '0.7095',
          'best one-epoch accuracy', 's62'),
        c('A55', 'results', 'abstract',
          'what sampling has left to collect at a 25-cycle run',
          s62['headline']['headroom_to_reachable_at_run25'], '+0.0124',
          'best one-epoch accuracy', 's62'),
        c('A56', 'results', 'abstract',
          'the fitted endpoint against the counted ceiling',
          s62['headline']['tighter_by'], '2.1', 'times the counted headroom', 's62'),
        c('A57', 'results', 'abstract',
          'splits in which a held-out architecture passes the fitted endpoint',
          s62['endpoint_out_of_sample']['rate'], '42.5%', 'share of half-splits', 's62'),
        c('A58', 'results', 'abstract',
          'distinct architectures a 25-cycle run reaches',
          s63['headline']['effective'], '251', 'architectures', 's63'),
        c('A59', 'results', 'abstract', 'what the repeats alone are worth',
          s63['headline']['dedup_gain'], '+0.0093',
          'best one-epoch accuracy at 625 candidates', 's63'),
        c('A60', 'conclusions', 'abstract',
          "the score's resolution against everything sampling can still yield",
          s62['headline']['resolution_over_counted_headroom_lo'], '1.3 to 2.6x',
          'times the counted headroom', 's62/s51',
          value_hi=s62['headline']['resolution_over_counted_headroom_hi']),
        c('A51', 'conclusions', 'contributions',
          "a deeper score never pays at a cycle's budget",
          1.0 if s51['non_additivity']['from_s47']['per_cycle_never_pays'] else 0.0, 'true',
          'indicator', 's47'),
        # --- Results: the same counting on the second pool
        c('A61', 'results', 'abstract',
          "share of the corpus pool's 200 largest scores resting on distinct keys",
          s69['headline']['cor_tail_distinct_share'], '75%', 'share of the tail', 's69'),
        c('A62', 'results', 'abstract',
          "share of the generated pool's 200 largest scores resting on distinct keys",
          s69['headline']['gen_tail_distinct_share'], '39%', 'share of the tail', 's69'),
        c('A63', 'results', 'abstract',
          'the two routes to the total on the second pool',
          s69['headline']['cor_gap'], '+0.0029',
          'best one-epoch accuracy', 's69'),
        c('A64', 'results', 'abstract',
          'the two routes to the total on the generated pool',
          s69['headline']['gen_gap'], '+0.0120',
          'best one-epoch accuracy', 's69'),
        c('A65', 'results', 'abstract',
          'how much less the repeats inside a budget are worth on the second pool',
          s69['headline']['dedup_factor'], '17', 'times less', 's69'),
        c('A66', 'results', 'contributions',
          'corpus models in the second pool',
          s69['pools']['corpus']['n'], '3,630', 'models', 's69'),
        # --- Conclusions: the ledger under its instruments' own errors
        c('A67', 'conclusions', 'abstract',
          'draws in which the learner is the smallest row',
          s71['headline']['learner_is_smallest'], '98.7%', 'share of draws', 's71'),
        c('A68', 'conclusions', 'abstract',
          "draws in which the score's resolution is the largest row",
          s71['headline']['resolution_is_largest'], '94.9%', 'share of draws', 's71'),
        # --- the three readings the ledger's own rows rest on, each checked
        c('A69', 'results', 'abstract',
          'splits in which a held-out architecture passes the fitted endpoint',
          s62['endpoint_out_of_sample']['rate'], '42.5%', 'share of splits', 's62'),
        c('A70', 'results', 'abstract',
          'the agreement any score of this error scale could reach inside the '
          'band the loop selects in',
          s76['headline']['ceiling_top_decile'], '58.8%',
          'share of ordered pairs', 's76'),
        c('A71', 'results', 'abstract',
          'the agreement full training and the one-epoch score reach inside one funnel',
          s76['headline']['observed_within_funnel'], '54.1%',
          'share of ordered pairs', 's76'),
        c('A72', 'results', 'abstract',
          'the standard error with which each run\'s turn is located',
          s78['spread']['within_run_se_mean'], '0.32', 'cycles', 's78'),
        c('A73', 'results', 'abstract',
          'schedule statistics of the six runs inside the memoryless null band',
          s77['headline']['schedule_inside'], '12', 'of 12 statistics', 's77'),
        c('A74', 'conclusions', 'abstract',
          'common readings priced against the reading the data support',
          s80['headline']['practices'], '6', 'readings', 's80'),
        c('A75', 'conclusions', 'abstract',
          'readings of the six that are wrong by more than a hundredfold',
          sum(1 for r in s80['rows']
              if r['factor'] != float('inf') and r['factor'] > 100), '2',
          'readings', 's80'),
        c('A76', 'results', 'contributions',
          'the de-duplication row under the two readings of the repeat key',
          s73['headline']['bracket_ratio'], '120x', 'factor between them', 's73'),
        c('A77', 'results', 'contributions',
          'the probability that a further architecture passes the observed maximum',
          s75['free_bound']['generated']['exceedance_per_architecture'],
          '0.17%', 'probability', 's75'),
    ]

    # ------------------------------------------------------------------ the title
    # The title asks a question and names a framework.  It asserts two counts
    # and no ordering.
    title = {
        'text': TITLE_TEXT,
        'claims': [
            {'id': 'T-a', 'claim': 'a reported best-of gain decomposes into exactly four terms, '
                                   'because the reported outcome is an order statistic '
                                   '("Four-Term")',
             'rests_on': 'the identity of Section 3 and its five predictions, all of which hold',
             'value': N_ROWS, 'source': 's51/s54'},
            {'id': 'T-b', 'claim': 'the framework that prices those four terms is supplied: the '
                                   'instruments that estimate each term from logs, and one '
                                   'ledger filled in completely ("Accounting Framework")',
             'rests_on': 'the standalone instruments of Section 12, each reading logs alone, and '
                         'all four rows priced at one operating point in Section 11, which the '
                         'five conditions of Table 1 are what make possible',
             'value': N_INSTRUMENTS, 'source': 'sec:instruments, s51/s52'},
        ],
        'asserts_an_ordering': False,
        'reading': 'the title asks where the gains come from and states two counts -- four terms '
                   'and twenty-eight instruments behind one completed ledger -- and no '
                   'superlative; the answer to the question, the ordering of the terms, is a '
                   "result and is registered under `ordering', which the abstract's Conclusions "
                   'and Section 15.1 state',
    }

    # ------------------------------------------------------------------ the ordering
    # A result, not a title claim: the three priced terms on one axis at each
    # operating point, on the bases the ledger of Section 11 uses.  T2 is quoted
    # over a run at both run budgets, as the ledger does, and at a cycle's budget
    # on both bases the score can be priced on -- per candidate generated, which
    # is the basis the T3 sampling multipliers are expressed in, and per valid
    # candidate, on which it sits just below the tightest band.
    t1t, t2t, t3t = s51['terms']['T1'], s51['terms']['T2'], s51['terms']['T3']

    def ordering(t1_v, t3_levers, t2_lo, t2_hi, headroom, basis):
        t3_best = max(t3_levers.values())
        t3_lever = max(t3_levers, key=t3_levers.get)
        ranked = sorted([('T1 throughput', t1_v), ('T3 proposal', t3_best),
                         ('T2 resolution', t2_lo)], key=lambda e: e[1])
        return {'basis': basis, 'T1': t1_v, 'T3_best': t3_best, 'T3_best_lever': t3_lever,
                'T3_levers': t3_levers, 'T2_lo': t2_lo, 'T2_hi': t2_hi, 'headroom': headroom,
                'ordering_smallest_first': [n for n, _ in ranked],
                'learner_is_smallest': t1_v < t3_best and t1_v < t2_lo,
                'resolution_is_largest': t2_lo > t3_best and t2_lo > t1_v,
                'resolution_exceeds_headroom': t2_lo > headroom}

    lev = lambda key: {e['lever']: e[key] for e in t3t}
    op = s51['operating_points']
    points = {
        'cycle_generated': ordering(t1t['bounded_cycle'], lev('bounded_cycle'),
                                    t2t['cycle_generated_lo'], t2t['cycle_generated_hi'],
                                    op['cycle']['headroom'], 'per candidate generated'),
        'cycle_valid': ordering(t1t['bounded_cycle'], lev('bounded_cycle'),
                                t2t['cycle_valid_lo'], t2t['cycle_valid_hi'],
                                op['cycle']['headroom'], 'per valid candidate'),
        'run25': ordering(t1t['bounded_run25'], lev('bounded_run25'),
                          t2t['run25_lo'], t2t['run25_hi'],
                          op['run25']['headroom'], 'at a 25-cycle run, as the ledger quotes it'),
        'run50': ordering(t1t['bounded_run50'], lev('bounded_run50'),
                          t2t['run50_lo'], t2t['run50_hi'],
                          op['run50']['headroom'], 'at a 50-cycle run'),
    }
    headline_points = ('run25', 'run50', 'cycle_generated')
    order_block = {
        'stated_in': ["the abstract's Conclusions", 'Section 15.1 (N4)',
                      'Section 11 (the ledger)'],
        'terms_priced': 3,
        'operating_points': points,
        'learner_smallest_everywhere': all(points[k]['learner_is_smallest'] for k in points),
        'resolution_largest_at': [k for k in points if points[k]['resolution_is_largest']],
        'resolution_not_largest_at': [k for k in points if not points[k]['resolution_is_largest']],
        'resolution_largest_at_headline_points':
            all(points[k]['resolution_is_largest'] for k in headline_points),
        'resolution_exceeds_headroom_at_run_budgets':
            points['run25']['resolution_exceeds_headroom']
            and points['run50']['resolution_exceeds_headroom'],
        'ordering_run25': points['run25']['ordering_smallest_first'],
        'share_spread': s51['predictions']['P4_constant_share']['max_share_spread'],
        'budget_lo': 25, 'budget_hi': 5000,
        'reading': 'the ordering holds at both run budgets and at a cycle\'s budget priced per '
                   'candidate generated; on the per-valid-candidate basis at a cycle\'s budget '
                   'the resolution sits just below the tightest size band, which is why the '
                   "ledger's headline operating point is a run and not a cycle",
    }

    # ------------------------------------------------------------------ the five novelty sentences
    novelties = [{'id': n['id'], 'sentence': n['what_is_added'], 'replaces': n['what_was_available'],
                  'factor': n['factor'], 'factor_label': n['factor_label']}
                 for n in s54['novelties']]

    in_abstract = [e for e in claims if e['where'] == 'abstract']
    out = {
        'title_claims': title,
        'ordering': order_block,
        'claims': claims,
        'novelty_statements': novelties,
        'summary': {
            'n_title_claims': len(title['claims']),
            'n_claims': len(claims),
            'n_in_abstract': len(in_abstract),
            'n_in_contributions': len(claims) - len(in_abstract),
            'n_with_range': sum(1 for e in claims if 'value_hi' in e),
            'by_section': {s: sum(1 for e in claims if e['section'] == s)
                           for s in ('objectives', 'methods', 'results', 'conclusions')},
            'sources': sorted({e['source'] for e in claims}),
            'reading': 'the front matter states no quantity that is not established by a report '
                       'of this analysis, and none of its roundings moves a value outside the '
                       "verifier's tolerance for that quantity",
        },
        # three flat blocks, so the verifier reads the front matter the way it
        # reads a section
        'title': {
            'terms': N_ROWS,
            'instruments': N_INSTRUMENTS,
            'rows_filled': N_ROWS,
            'asserts_an_ordering': 0,
        },
        'order': {
            'terms_priced': order_block['terms_priced'],
            'learner_smallest_everywhere': 1 if order_block['learner_smallest_everywhere'] else 0,
            'resolution_largest_at_headline_points':
                1 if order_block['resolution_largest_at_headline_points'] else 0,
            'resolution_exceeds_headroom_at_run_budgets':
                1 if order_block['resolution_exceeds_headroom_at_run_budgets'] else 0,
            'n_points_resolution_largest': len(order_block['resolution_largest_at']),
            'T1_run25': points['run25']['T1'],
            'T3_best_run25': points['run25']['T3_best'],
            'T2_lo_run25': points['run25']['T2_lo'],
            'T2_hi_run25': points['run25']['T2_hi'],
            'headroom_run25': points['run25']['headroom'],
            'T1_cycle': points['cycle_generated']['T1'],
            'T3_best_cycle': points['cycle_generated']['T3_best'],
            'T2_lo_cycle_generated': points['cycle_generated']['T2_lo'],
            'T2_hi_cycle_valid': points['cycle_valid']['T2_hi'],
            'share_spread': order_block['share_spread'],
        },
        'front_matter': {
            'terms': N_ROWS,
            'predictions': len(s54['predictions']),
            'predictions_hold': H['predictions_hold'],
            'tail_improvement': H['tail_improvement'],
            'deflation_mean': H['deflation_mean'],
            'at_risk_share': ar['share_of_headroom_lo'],
            'at_risk_share_hi': ar['share_of_headroom_hi'],
            'conditions': s52['summary']['n_conditions'],
            'rows_without_i2': ar['rows_measurable_without'],
            'instruments': N_INSTRUMENTS,
            'generators': axes['generator families'],
            'arms': axes['seeding arms'],
            'runs25': axes['runs at 25 cycles'],
            'runs50': axes['runs extended to 50 cycles'],
            'candidates': axes['candidates scored'],
            'full_trainings': s30['n_models'],
            'tests_with_task_unit': s53['not_a_unit']['n_tests_with_task_unit'],
            'two_route_abs': H['two_route_abs'],
            'exchange_rate_error': exchange_err,
            'budget': led['budget'],
            'headroom': led['headroom'],
            'endpoint': H['endpoint'],
            'T1': led['T1_throughput'],
            'learner_share_of_headroom': led['learner_share_of_headroom'],
            'T3_free': led['T3_free_lever'],
            'T3_best': led['T3_best_single'],
            'T2_lo': led['T2_resolution_lo'],
            'T2_hi': led['T2_resolution_hi'],
            'T2_over_T1_lo': led['T2_over_T1_bounded_lo'],
            'T2_over_T1_hi': led['T2_over_T1_bounded_hi'],
            'valid_fz': s4['pooled']['valid']['fz'],
            'valid_ft': s4['pooled']['valid']['ft'],
            'mean_trend': H['mean_trend'],
            'tie_band_hi': band['hi'],
            'tie_band_agreement': band['observed'],
            'selected_span': s38['selected_span'],
            'size_rho': s17['generated']['rho'],
            'turn_lo': H['turn_lo'],
            'turn_hi': H['turn_hi'],
            'turn_runs': H['turn_runs'],
            'turn_sign_p': H['turn_sign_p'],
            'hp_lo': H['hp_lo'],
            'hp_hi': H['hp_hi'],
            'loro_offset_max': s40['headline']['loro_max_offset'],
            'forgone': H['forgone'],
            'share_saved_lo': share_saved_lo,
            'share_saved_hi': share_saved_hi,
            'risk_bound': H['risk_bound'],
            'folds': H['folds'],
            'pi_covered': H['pi_covered'],
            'ci_covered': H['ci_covered'],
            'single_run_rate': H['single_run_rate'],
            'spent_share_run50': H['spent_share_run50'],
            'T3_over_T1': H['T3_over_T1'],
            'pair_loss': H['pair_loss'],
            'deeper_score_never_pays_per_cycle':
                s51['non_additivity']['from_s47']['per_cycle_never_pays'],
        },
    }
    # kept under its former name as well, so a reader of an earlier report's
    # key names finds the same block
    out['abstract'] = out['front_matter']

    with open(os.path.join(R, 's55_abstract_claims.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(D, 'title.dat'), 'w') as fh:
        fh.write('point basis T1 T3_best T2_lo T2_hi headroom smallest_first '
                 'learner_smallest resolution_largest\n')
        for name, e in points.items():
            fh.write('%s "%s" %.6f %.6f %.6f %.6f %.6f "%s" %d %d\n'
                     % (name, e['basis'], e['T1'], e['T3_best'], e['T2_lo'], e['T2_hi'],
                        e['headroom'], ' < '.join(e['ordering_smallest_first']),
                        int(e['learner_is_smallest']), int(e['resolution_is_largest'])))

    with open(os.path.join(D, 'abstract.dat'), 'w') as fh:
        fh.write('id section where value value_hi written source claim\n')
        for e in claims:
            fh.write('%s %s %s %.6g %s "%s" %s "%s"\n'
                     % (e['id'], e['section'], e['where'], e['value'],
                        ('%.6g' % e['value_hi']) if 'value_hi' in e else 'NA',
                        e['written'], e['source'], e['claim']))

    bys = out['summary']['by_section']
    print('s55 the front matter as a register of claims, each against its report')
    print('  title: two counts and no ordering -- %d terms, %d instruments behind %d rows '
          'filled in' % (N_ROWS, N_INSTRUMENTS, N_ROWS))
    print('  ordering (a result, not a title claim): the learner is the smallest of the %d priced '
          'terms at %s; the resolution is the largest at %s and not at %s'
          % (order_block['terms_priced'],
             'every operating point' if order_block['learner_smallest_everywhere'] else 'some',
             ', '.join(order_block['resolution_largest_at']) or 'none',
             ', '.join(order_block['resolution_not_largest_at']) or 'none'))
    print('  %d claims: %d in the objectives, %d in the methods, %d in the results, %d in the '
          'conclusions; %d written in the abstract and %d in the contribution list; %d state a '
          'range'
          % (len(claims), bys['objectives'], bys['methods'], bys['results'], bys['conclusions'],
             out['summary']['n_in_abstract'], out['summary']['n_in_contributions'],
             out['summary']['n_with_range']))
    print('  drawn from %d reports: %s' % (len(out['summary']['sources']),
                                           ', '.join(out['summary']['sources'])))
    for nv in novelties:
        print('    %s %6.2f x %s' % (nv['id'], nv['factor'], nv['factor_label'][:62]))
    print('  the four rows at %d candidates: learner %+.4f (%.1f%% of a headroom of %.4f), free '
          'corpus lever %+.4f, tightest band %+.4f, score resolution %+.4f to %+.4f'
          % (led['budget'], led['T1_throughput'], 100 * led['learner_share_of_headroom'],
             led['headroom'], led['T3_free_lever'], led['T3_best_single'],
             led['T2_resolution_lo'], led['T2_resolution_hi']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
