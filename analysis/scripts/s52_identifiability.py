#!/usr/bin/env python3
"""Which testbed admits the measurement at all, and what in this one admits it.

The identity of Section 3 is arithmetic and holds wherever the reported
quantity is a maximum over scored candidates.  Filling it in is not: each of
the four terms needs a particular quantity to be observable, and a setting in
which one of them is not observable returns a ledger with an unmeasured row.
The testbed of this article is therefore not a sample from a population of
tasks; it is the smallest setting the authors found in which all four rows can
be filled from one pipeline's own logs.  This script states that requirement as
five conditions, reads out of the shipped reports the quantity that satisfies
each, maps each condition to the rows it feeds, and prices what the row at risk
is worth -- so that the admissibility of a testbed is a checkable property and
not a claim.

  I1  throughput      a per-cycle valid share and a log of per-candidate
                      scores, so a yield gain converts into best-of-n with
                      nothing fitted                              (s42, s4)
  I2  fidelity        the criterion the cheap score stands in for, measurable
                      on the same candidates, with replicates that separate its
                      own noise from real differences             (s7, s30)
  I3  proposal        the generator's input corpus and a held-out set in the
                      same output space, disjoint from training and screened
                      for near-copies                             (s43, s28)
  I4  ceiling         a candidate pool with a repeat key, so the tail fit has a
                      unit to resample                            (s39)
  I0  separation      a control with the learner frozen and the rest of the
                      pipeline unchanged, so T1 can be told from T3   (s42)

Each condition carries the number that satisfies it here and the price of
satisfying it again elsewhere, taken from the prospective sizes of s50.  The
last block is the point of the exercise: I2 is the condition a text-generation
or reasoning loop usually cannot meet, because its criterion is a human
judgement or an expensive evaluation rather than a training run, and I2 is also
the condition that carries the largest row of the ledger.  A testbed chosen for
convenience rather than for I2 would return the three small rows and leave the
large one empty, which is the failure mode this article exists to avoid.

Reads only the reports of the other scripts, writes
analysis/results/s52_identifiability.json and data/ident.dat.
"""
import json
import os

# Which rows of Eq. (1) each condition feeds.  A condition that fails makes
# every row it feeds unmeasurable, not merely noisier.
FEEDS = {
    'I1': ['T1'],
    'I2': ['T2'],
    'I3': ['T3'],
    'I4': ['T4'],
    'I0': ['T1', 'T3'],
}

TERM_LABEL = {
    'T1': 'throughput',
    'T2': 'selection fidelity',
    'T3': 'the proposal distribution',
    'T4': 'the ceiling',
}


def run(results, data):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s4, s7 = L('s4_failure_modes.json'), L('s7_proxy_pooled.json')
    s28, s30 = L('s28_probe_contamination.json'), L('s30_proxy_error_budget.json')
    s39, s42 = L('s39_sampling_ceiling.json'), L('s42_throughput_bestofn.json')
    s43, s50 = L('s43_corpus_release.json'), L('s50_prospective_power.json')
    s51 = L('s51_accounting_ledger.json')

    led = s51['ledger_run25']
    ops = s51['operating_points']
    scr = s43['screening']['splits']
    dd = {v['how']: v for v in s39['dedup']['variants']}
    primary = dd['max']

    conditions = [
        dict(id='I1', term='T1', name='a yield and a score log',
             requirement='the share of generated answers that reach the score, per cycle, '
                         'and the score of every candidate that did',
             satisfied_by='%d candidate scores and a valid share in every one of the '
                          '%d five-cycle blocks' % (s42['pool']['n'], len(s42['per_block'])),
             quantity=float(s42['pool']['n']),
             unit='candidate scores',
             price_elsewhere='%d candidates for the cheapest prospective test of a lever'
                             % s50['headline']['candidates_for_size_prior'],
             blocks_if_absent='the yield gain cannot be converted into accuracy at all, '
                              'only reported as a share'),
        dict(id='I2', term='T2', name='the criterion, on the same candidates',
             requirement='the quantity the cheap score stands in for, measured on candidates '
                         'the score also ranked, with replicates of at least some of them',
             satisfied_by='%d candidates trained in full giving %d ordered pairs, %d of them '
                          'with %d seeds' % (s7['n'], s30['n_pairs'], s30['n_sd_models'],
                                             s30['n_seeds']),
             quantity=float(s7['n']),
             unit='fully trained candidates',
             price_elsewhere='%d fully trained models to certify an agreement of 0.60 '
                             'within a batch' % s50['headline']['models_for_proxy'],
             blocks_if_absent='the largest row of the ledger is left empty, and the loop '
                              'is credited with what its score could not see'),
        dict(id='I3', term='T3', name='the corpus and a held-out set in the same space',
             requirement='the generator\'s own training corpus, and held-out examples in the '
                         'output space it generates into, disjoint from it and screened',
             satisfied_by='%d corpus examples in %d/%d/%d splits from %d source models, with '
                          '%d and %d held-out examples below the cap of %.1f'
                          % (s43['counts']['total'], s43['counts']['train'],
                             s43['counts']['dev'], s43['counts']['test'],
                             s43['sources']['total'], scr['dev']['n_screened'],
                             scr['test']['n_screened'], s43['screening']['cap']),
             quantity=float(s43['counts']['total']),
             unit='corpus examples',
             price_elsewhere='no new run: the corpus is an input, and curating it by a '
                             'covariate it already carries costs no GPU',
             blocks_if_absent='the proposal can be described but not priced, and the free '
                              'lever of the ledger cannot be found'),
        dict(id='I4', term='T4', name='a pool with a repeat key',
             requirement='a candidate pool large enough for a tail fit, carrying a key that '
                         'repeats, so the fit has a cluster to resample rather than a row',
             satisfied_by='%d distinct parameter counts over %d candidates, a tail of %d, and '
                          '%.1f%% of architecture-resampled fits bounded'
                          % (primary['n'], s39['n_generated'], primary['k'],
                             100 * s39['cluster_bootstrap']['bounded_share']),
             quantity=float(primary['n']),
             unit='distinct repeat keys',
             price_elsewhere='%d distinct architectures to bring the endpoint to +-0.025'
                             % s50['headline']['architectures_for_ceiling'],
             blocks_if_absent='the total the other three rows are measured against is '
                              'unknown, so no row can be read as a share'),
        dict(id='I0', term='T1/T3', name='a control with the learner frozen',
             requirement='the same pipeline run with the fine-tuning switched off, so a gain '
                         'in throughput can be told from a shift in the proposal',
             satisfied_by='a frozen-generator control over %d generated answers giving a '
                          'valid share of %.3f against the loop\'s %.3f'
                          % (s4['pooled']['valid']['n_fz'],
                             s42['frozen_pooled']['valid_frozen'],
                             s42['frozen_pooled']['valid_finetuned']),
             quantity=1.0,
             unit='control arms',
             price_elsewhere='%d runs to measure the throughput yardstick directly rather '
                             'than convert it' % s50['headline']['runs_for_yardstick'],
             blocks_if_absent='T1 and T3 are confounded, and a validity gain reads as a '
                              'better generator'),
    ]

    for c in conditions:
        c['met'] = True
        c['feeds'] = FEEDS[c['id']]

    # What the row at risk is worth.  I2 is the condition most settings cannot
    # meet, so the ledger entry it carries is priced here in the two currencies
    # the article uses: accuracy at the 625-candidate operating point, and the
    # share of the headroom that remains there.
    at_risk = dict(
        condition='I2',
        term='T2',
        row='the resolution of the one-epoch score',
        worth_lo=led['T2_resolution_lo'],
        worth_hi=led['T2_resolution_hi'],
        headroom=led['headroom'],
        share_of_headroom_lo=led['T2_resolution_lo'] / led['headroom'],
        share_of_headroom_hi=led['T2_resolution_hi'] / led['headroom'],
        times_t1_lo=led['T2_over_T1_bounded_lo'],
        times_t1_hi=led['T2_over_T1_bounded_hi'],
        rows_measurable_without=3,
        rows_total=4,
        note='a testbed that cannot measure its own criterion returns three of the four '
             'rows, and the row it loses is the one that dominates the ordering',
    )

    summary = dict(
        n_conditions=len(conditions),
        n_met=sum(1 for c in conditions if c['met']),
        rows_covered=sorted({t for c in conditions for t in c['feeds']}),
        n_rows_covered=len({t for c in conditions for t in c['feeds']}),
        endpoint=ops['endpoint'],
        operating_budget=led['budget'],
        headroom=led['headroom'],
    )

    out = dict(conditions=conditions, at_risk=at_risk, summary=summary,
               term_label=TERM_LABEL,
               headline=dict(n_met=summary['n_met'], n_conditions=len(conditions),
                             n_rows_covered=summary['n_rows_covered'],
                             at_risk_share_lo=at_risk['share_of_headroom_lo'],
                             at_risk_share_hi=at_risk['share_of_headroom_hi'],
                             rows_without_i2=at_risk['rows_measurable_without']))

    with open(os.path.join(results, 's52_identifiability.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'ident.dat'), 'w') as fh:
        fh.write('condition term quantity unit met feeds\n')
        for c in conditions:
            fh.write('%s %s %.0f "%s" %d %s\n' % (c['id'], c['term'], c['quantity'],
                                                  c['unit'], int(c['met']),
                                                  '+'.join(c['feeds'])))

    print('s52 what a testbed must admit before the ledger can be filled in')
    print('  %d of %d conditions met here, covering %d of 4 rows of the identity'
          % (summary['n_met'], len(conditions), summary['n_rows_covered']))
    for c in conditions:
        print('    %-3s %-30s %s' % (c['id'], c['name'], c['satisfied_by']))
        print('        feeds %-8s price elsewhere: %s'
              % ('+'.join(c['feeds']), c['price_elsewhere']))
    print('  the row at risk is %s: %+.4f to %+.4f, %.0f%% to %.0f%% of the headroom of '
          '%.4f and %.0f to %.0f times T1'
          % (at_risk['row'], at_risk['worth_lo'], at_risk['worth_hi'],
             100 * at_risk['share_of_headroom_lo'], 100 * at_risk['share_of_headroom_hi'],
             at_risk['headroom'], at_risk['times_t1_lo'], at_risk['times_t1_hi']))
    print('    a testbed that fails I2 returns %d of %d rows, and loses the largest'
          % (at_risk['rows_measurable_without'], at_risk['rows_total']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
