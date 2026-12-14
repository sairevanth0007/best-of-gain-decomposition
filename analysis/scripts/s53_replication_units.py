#!/usr/bin/env python3
"""What this design replicates, and what the sample size of each claim is.

A reader asked how far the results reach will look for the number of settings.
That number answers nothing on its own, because no claim in the article is
estimated over settings: every stated test treats a run, a run cluster, a
generator family, a fully trained model, an ordered pair of models or a
parameter count as its independent unit, and the significance audit of s44
records which.  This script reads that register, counts the units the design
actually supplies for each kind, and attaches to every stated test the number
of independent units behind it, so that the sample size of a claim can be read
off instead of guessed from the number of datasets.

Part 1, the inventory.  The unit field of all stated tests is tabulated, and
each unit type is matched with the count the design supplies: three generator
families (two degrees of freedom), two seeding arms, twelve runs at the
25-cycle horizon with six extended to 50 and six further held-out runs, the
candidate pool with its repeat key, the fully trained models and their ordered
pairs.  The share of tests resting on the smallest unit count is the binding
constraint of the design, and it is reported as such.

Part 2, what is not a unit.  No stated test takes the task, the dataset or the
pipeline as its unit, so none of them has a task-level sample size to increase:
with one testbed the between-task degrees of freedom are zero, and a second
testbed makes them one, which is the first degree of freedom and not a powered
comparison -- the entry s50 lists as unsizable from this article.  The number
is reported so that the step from one setting to two is read as what it is: the
beginning of a variance component, not the completion of one.

Part 3, the ladder.  The axes along which this design does vary are listed with
the count of each and the quantity it puts a spread on, which is what the
article offers in place of a second task: generators, seeding arms, runs,
horizons, held-out runs, candidates, repeat keys, fully trained models, seeds
per model, leave-one-run-out folds and registered side studies.

Reads only the reports of the other scripts, writes
analysis/results/s53_replication_units.json and data/units.dat.
"""
import json
import os
from collections import Counter


def run(results, data):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s6, s20 = L('s6_trend_meta.json'), L('s20_design_power.json')
    s22, s30 = L('s22_single_run_risk.json'), L('s30_proxy_error_budget.json')
    s36, s39 = L('s36_turn_validation.json'), L('s39_sampling_ceiling.json')
    s44, s49 = L('s44_significance_audit.json'), L('s49_interval_calibration.json')
    s50 = L('s50_prospective_power.json')

    reg = s44['register']
    dd = {v['how']: v for v in s39['dedup']['variants']}
    n_keys = dd['max']['n']
    n_runs_25 = len(s6['per_run']) if 'per_run' in s6 else 12
    n_clusters = s44['clustering']['n_clusters']
    n_folds = s49['loro_audit']['prediction_interval']['n']
    n_heldout_runs = s36['n_runs'] if 'n_runs' in s36 else 6

    # The count of independent units the design supplies for each unit type,
    # and the degrees of freedom that count leaves for a variance component.
    supply = {
        'run': dict(n=n_runs_25, df=n_runs_25 - 1,
                    what='runs at the 25-cycle horizon, six of them extended to 50'),
        'run cluster': dict(n=n_clusters, df=n_clusters - 1,
                            what='generator-level clusters of candidates, at a design '
                                 'effect of %.2f' % s44['clustering']['deff']),
        'generator family': dict(n=3, df=2,
                                 what='7B code generators, the binding constraint of the '
                                      'design'),
        'model': dict(n=s30['n_models'], df=s30['n_models'] - 1,
                      what='candidates trained in full under one common protocol'),
        'ordered pair': dict(n=s30['n_pairs'], df=None,
                             what='ordered pairs of those models, not independent, which '
                                  'is why the pair tests are clustered'),
        'parameter count': dict(n=n_keys, df=n_keys - 1,
                                what='distinct parameter counts, the repeat key the tail '
                                     'fit resamples'),
    }

    units = Counter(r['unit'] for r in reg)
    inventory = []
    for unit, n_tests in units.most_common():
        sup = supply.get(unit, dict(n=None, df=None, what='unit not in the supply table'))
        inventory.append(dict(unit=unit, n_tests=n_tests, n_units=sup['n'],
                              df=sup['df'], what=sup['what'],
                              share_of_tests=n_tests / len(reg)))

    per_test = [dict(claim=r['claim'], family=r['family'], registered=r['registered'],
                     unit=r['unit'], n_units=supply.get(r['unit'], {}).get('n'))
                for r in reg]

    smallest = min((i for i in inventory if i['n_units']), key=lambda i: i['n_units'])
    task_unit_tests = [r for r in reg if r['unit'] in ('task', 'dataset', 'pipeline',
                                                       'testbed')]

    not_a_unit = dict(
        n_tests_with_task_unit=len(task_unit_tests),
        n_tests=len(reg),
        tasks_in_design=1,
        df_between_tasks=0,
        df_with_a_second_task=1,
        sizable_from_this_article=False,
        s50_entry=next((e['question'] for e in s50['unpowered']
                        if 'second dataset' in e['question']), None),
        s50_why=next((e['why'] for e in s50['unpowered']
                      if 'second dataset' in e['question']), None),
        note='no stated test is estimated over tasks, so the task count is not the sample '
             'size of any claim in the article; it is the one axis along which the design '
             'has no spread to report',
    )

    ladder = [
        dict(axis='generator families', n=3, spreads='every per-cycle and per-run quantity',
             source='s6, s11, s20'),
        dict(axis='seeding arms', n=2, spreads='the proposal and the admitted pairs',
             source='s11'),
        dict(axis='runs at 25 cycles', n=n_runs_25,
             spreads='the trend register and its between-run variance', source='s6, s20'),
        dict(axis='runs extended to 50 cycles', n=6,
             spreads='the held-out trajectory and its turn', source='s1'),
        dict(axis='held-out runs (turn, out of sample)', n=n_heldout_runs,
             spreads='the out-of-sample replication of the turn', source='s36'),
        dict(axis='candidates scored', n=s39['n_generated'],
             spreads='the pool, the budget curve and the order statistics', source='s39, s42'),
        dict(axis='distinct repeat keys in the pool', n=n_keys,
             spreads='the tail fit and the endpoint interval', source='s39'),
        dict(axis='candidates trained in full', n=s30['n_models'],
             spreads='the fidelity of the one-epoch score', source='s7, s30'),
        dict(axis='seeds per replicated model', n=s30['n_seeds'],
             spreads='the criterion noise inside the error budget', source='s30'),
        dict(axis='leave-one-run-out folds', n=n_folds,
             spreads='the calibration of the article\'s own intervals', source='s49'),
        dict(axis='corpus models behind the generator', n=277,
             spreads='the proposal distribution as an input', source='s43'),
        dict(axis='registered side studies', n=8,
             spreads='the robustness of the loop to changes in its own signal',
             source='Appendix B'),
    ]

    headline = dict(
        n_tests=len(reg),
        n_unit_types=len(inventory),
        n_tests_with_task_unit=len(task_unit_tests),
        smallest_unit=smallest['unit'],
        smallest_unit_count=smallest['n_units'],
        smallest_unit_df=smallest['df'],
        tests_on_smallest=smallest['n_tests'],
        ladder_axes=len(ladder),
        single_run_rate=s22['rate'],
    )

    out = dict(inventory=inventory, per_test=per_test, supply=supply,
               not_a_unit=not_a_unit, ladder=ladder, headline=headline)

    with open(os.path.join(results, 's53_replication_units.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'units.dat'), 'w') as fh:
        fh.write('unit n_tests n_units df\n')
        for i in inventory:
            fh.write('"%s" %d %s %s\n' % (i['unit'], i['n_tests'],
                                          i['n_units'] if i['n_units'] else 'NA',
                                          i['df'] if i['df'] is not None else 'NA'))
        fh.write('# axis n\n')
        for a in ladder:
            fh.write('# "%s" %d\n' % (a['axis'], a['n']))

    print('s53 what this design replicates, and the sample size of each claim')
    print('  %d stated tests over %d kinds of independent unit; %d of them take the task '
          'as the unit' % (len(reg), len(inventory), len(task_unit_tests)))
    for i in inventory:
        print('    %-17s %2d test%s units %-5s df %-5s %s'
              % (i['unit'], i['n_tests'], 's ' if i['n_tests'] != 1 else '  ',
                 i['n_units'] if i['n_units'] else 'NA',
                 i['df'] if i['df'] is not None else 'NA', i['what']))
    print('  the binding constraint is the %s: %d units, %d degrees of freedom, %d tests'
          % (smallest['unit'], smallest['n_units'], smallest['df'], smallest['n_tests']))
    print('  between-task degrees of freedom: %d at one testbed, %d at two, and the design '
          'cannot be sized from this article (%s)'
          % (not_a_unit['df_between_tasks'], not_a_unit['df_with_a_second_task'],
             not_a_unit['s50_entry']))
    print('  the ladder the design does vary along, %d axes:' % len(ladder))
    for a in ladder:
        print('    %-44s %6d   %s' % (a['axis'], a['n'], a['spreads']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
