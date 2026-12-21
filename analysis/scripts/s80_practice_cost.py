#!/usr/bin/env python3
"""Six things commonly done to a self-training loop, and what each costs here.

The article's instruments are useful only against the practice they replace, and
that comparison is scattered over the sections that establish each one.  This
script collects it: six readings a paper of this kind routinely takes, each
beside the reading the data support and the factor between them, assembled from
the reports rather than restated.  Nothing here is new; what is new is that each
cost is a measured number on one pool rather than a methodological preference.

The six are the ones the shipped data can price.  Reporting a single run and
comparing it against a confidence interval for the mean rather than a prediction
interval for one further run (s41, s49).  Pricing a sampling budget on a
two-parameter logarithmic fit rather than on the order statistic of the pool
(s26, s51, s75).  Validating a cheap score on the candidates the score itself
shortlisted (s76).  Counting a repeat key as a replicate key (s73).  Reading the
score's error scale off the spread within a repeat key (s74).  And fitting a
tail to obtain a ceiling, where the fit can be asked to predict a held-out half
and a distribution-free bound cannot fail at all (s62, s75).

Reads the reports of s26, s39, s41, s49, s51, s62, s73, s74, s75 and s76.
Writes analysis/results/s80_practice_cost.json and data/practice.dat.  Standard
library only.

Used in Sections S3 and S12.1 of the supplement; Table S34.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def L(results, name):
    path = os.path.join(results, name)
    return json.load(open(path)) if os.path.exists(path) else None


def run(results='analysis/results', data='data'):
    s41 = L(results, 's41_run_prediction.json')
    s49 = L(results, 's49_interval_calibration.json')
    s51 = L(results, 's51_accounting_ledger.json')
    s62 = L(results, 's62_pool_richness.json')
    s73 = L(results, 's73_key_resolution.json')
    s74 = L(results, 's74_protocol_noise.json')
    s75 = L(results, 's75_endpoint_freebound.json')
    s76 = L(results, 's76_proxy_ceiling.json')

    rows = []

    if s49:
        aud = s49['loro_audit']
        pi = aud['prediction_interval']['empirical']
        ci = aud['confidence_interval']['empirical']
        if pi is not None and ci is not None:
            rows.append(dict(
                id='P1', practice='comparing one further run against a confidence '
                                  'interval for the mean',
                instead='a prediction interval for one further run',
                practice_value=ci, supported_value=pi, unit='out-of-sample coverage',
                nominal=0.95, factor=pi / ci,
                note='108 leave-one-run-out folds; the nominal level of both is 0.95'))

    if s51 and s75:
        t2lo, t2hi = s51['terms']['T2']['run25_lo'], s51['terms']['T2']['run25_hi']
        rows.append(dict(
            id='P2', practice='pricing a sampling budget on a two-parameter '
                              'logarithmic fit',
            instead='pricing it on the order statistic of the pool',
            practice_value=s51['terms']['T2']['logfit_priced_lo'],
            supported_value=t2lo, unit='accuracy, the resolution row at a 25-cycle run',
            factor=s51['terms']['T2']['logfit_inflation_lo'],
            note='the same fit over-predicts the pool\'s own expected best by %+.4f at 625 '
                 'candidates on the generated pool and %+.4f on the corpus pool'
                 % (s75['model_class']['generated']['at_run25']['error'],
                    s75['model_class']['corpus']['at_run25']['error'])))

    if s76:
        h = s76['headline']
        rows.append(dict(
            id='P3', practice='validating a cheap score on the candidates it '
                              'shortlisted',
            instead='validating it on a sample spanning more than its own error scale',
            practice_value=h['validation_reliability'],
            supported_value=[s['reliability'] for s in s76['restriction']['sets']
                             if s['name'] == 'the whole generated pool'][0],
            unit='reliability of the score over the validation set',
            factor=float('inf'),
            note='the set used spans %.2f of the score\'s own error scale, and the '
                 'measured within-funnel agreement of %.4f is %.1f%% of the %.4f any '
                 'score of that error scale could reach in that band'
                 % (h['validation_sd_over_sigma'], h['observed_within_funnel'],
                    100 * h['within_funnel_over_top_decile_ceiling'],
                    h['ceiling_top_decile'])))

    if s73 and 'headline' in s73:
        h = s73['headline']
        rows.append(dict(
            id='P4', practice='counting a repeat key as a replicate key',
            instead='counting the replicates the log can be shown to hold',
            practice_value=h['key_reading'], supported_value=h['literal_reading'],
            unit='accuracy, the de-duplication row at a 25-cycle run',
            factor=h['bracket_ratio'],
            note='of the key\'s repeats %.1f%% are literal replicates, and in the one pool '
                 'whose architectures are observable no pair sharing a parameter count is '
                 'the same architecture'
                 % (100 * h['share_of_key_repeats_that_are_replicates'])))

    if s74:
        h = s74['headline']
        rows.append(dict(
            id='P5', practice='reading a score\'s error scale off the spread within '
                              'a repeat key',
            instead='reading it against the criterion the score stands in for',
            practice_value=h['generated_sigma_w'],
            supported_value=s74['sigma_e'], unit='error scale of the one-epoch score',
            factor=h['generated_sigma_w'] / s74['sigma_e'],
            note='the two pools agree on the within-key scale to a factor of %.2f, so the '
                 'free reading transfers; what it contains besides the score\'s error is a '
                 'within-key merit spread of %.4f' % (h['pooled_ratio'], h['tau_generated'])))

    if s62 and s75:
        rows.append(dict(
            id='P6', practice='fitting a tail to obtain the pool\'s ceiling',
            instead='the distribution-free bound the pool\'s own architectures supply',
            practice_value=s62['endpoint_out_of_sample']['rate'],
            supported_value=s75['free_bound']['generated']['exceedance_per_architecture'],
            unit='probability that a further architecture passes the stated ceiling',
            factor=(s62['endpoint_out_of_sample']['rate']
                    / s75['free_bound']['generated']['exceedance_per_architecture']),
            note='the fitted endpoint is passed by a held-out half\'s best candidate in '
                 '%.1f%% of splits, where the distribution-free bound is the out-of-sample '
                 'statement itself' % (100 * s62['endpoint_out_of_sample']['rate'])))

    out = dict(rows=rows, n=len(rows),
               headline=dict(practices=len(rows),
                             ids=[r['id'] for r in rows],
                             largest_factor=max((r['factor'] for r in rows
                                                 if r['factor'] != float('inf')),
                                                default=float('nan'))))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's80_practice_cost.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    with open(os.path.join(data, 'practice.dat'), 'w') as fh:
        fh.write('id practice_value supported_value factor\n')
        for r in rows:
            fh.write('%s %.6f %.6f %s\n'
                     % (r['id'], r['practice_value'], r['supported_value'],
                        'inf' if r['factor'] == float('inf') else '%.4f' % r['factor']))

    print('s80 six common readings, and what each costs on this pool')
    for r in rows:
        print('  %s %s' % (r['id'], r['practice']))
        print('      instead: %s' % r['instead'])
        print('      %s: %.4f against %.4f%s'
              % (r['unit'], r['practice_value'], r['supported_value'],
                 '' if r['factor'] == float('inf') else ' (factor %.2f)' % r['factor']))
        print('      %s' % r['note'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
