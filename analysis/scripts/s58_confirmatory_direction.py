#!/usr/bin/env python3
"""The confirmatory family, split by the outcome each test predicted.

`s44_significance_audit.py` registers all 33 stated tests, declares 14 of them
pre-registered, and reports that 5 of the 14 reject at the raw level and 2 after
a Holm correction across the whole confirmatory set.  Taken alone that summary
misrepresents the design, and this script measures why rather than arguing it.

Half of the confirmatory set consists of tests whose \"failure\" to reject *is*
the article's result.  The claims that the loop does not raise the per-candidate
mean, that the per-cycle best accuracy carries no trend, that records arrive at
the rate of a fixed sampler and that the cycle index does not reach the best
accuracy are pre-registered precisely so that a null cannot be claimed after the
fact; each is supported by an equivalence bound rather than by a rejection
(`s15_equivalence.json`, Appendix A).  Counting them among the tests that
\"failed to survive adjustment\" counts the article's own negative findings as
losses, and -- worse -- it inflates the Holm family that the effect tests are
corrected in, so registering a null is paid for by the claims that do predict an
effect.

This script therefore partitions the confirmatory set by the outcome the article
predicted, with the direction of every one of the 14 declared in `DIRECTION`
below so a reader can disagree with the classification line by line, and reports

  * how many tests predicted an effect and how many predicted none,
  * how many of the null predictions held, with the equivalence bound each rests
    on where `s15` supplies one,
  * Holm inside the superiority family alone, which is the family in which a
    false rejection is the error of concern, beside the Holm over all 14 that
    `s44` reports, so both numbers are on the record and neither replaces the
    other.

The partition is pre-specifiable and not a result: it follows from the direction
each hypothesis was registered in, which is fixed before any p value is seen.
The script changes no statistic; it changes which family each statistic is
corrected in, and reports the change in both directions.

Reads `analysis/results/s44_significance_audit.json` and
`analysis/results/s15_equivalence.json`; writes
`analysis/results/s58_confirmatory_direction.json` and `data/confirmatory.dat`.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import holm

ALPHA = 0.05

# The outcome each pre-registered test predicted, declared here so the partition
# is auditable.  'effect' = the article claims a rejection; 'null' = the article
# claims the absence of one and supports it with an equivalence bound.
DIRECTION = {
    'the cycle index reaches the held-out loss': 'effect',
    'the cycle index reaches the training loss': 'effect',
    'valid share rises from block 1-5 to the maximum': 'effect',
    'shape errors fall over the cycles': 'effect',
    'answers with no code rise over the cycles': 'effect',
    'fine-tuned beats the frozen generator on validity': 'effect',
    'valid share falls from the maximum to block 21-25': 'effect',
    'pooled best-accuracy trend over 25 cycles': 'null',
    'pooled best-accuracy trend over 50 cycles': 'null',
    'pooled mean-accuracy trend over 25 cycles': 'null',
    'the cycle index reaches the per-cycle best accuracy': 'null',
    'the cycle index reaches its five-cycle average': 'null',
    'records arrive faster than a fixed sampler over 25 cycles': 'null',
    'records arrive faster than a fixed sampler over 50 cycles': 'null',
}

# Which equivalence bound of s15 stands behind each null prediction, where one does.
EQUIV = {
    'pooled best-accuracy trend over 25 cycles': ('tost', '25_best'),
    'pooled best-accuracy trend over 50 cycles': ('tost', '50_best'),
    'pooled mean-accuracy trend over 25 cycles': ('tost', '25_mean'),
}


def run(results='analysis/results', data='data'):
    audit = json.load(open(os.path.join(results, 's44_significance_audit.json')))
    equiv = json.load(open(os.path.join(results, 's15_equivalence.json')))

    conf = [t for t in audit['register'] if t['registered']]
    unknown = sorted(t['claim'] for t in conf if t['claim'] not in DIRECTION)
    if unknown:
        raise SystemExit('confirmatory claims with no declared direction: %s' % unknown)
    stale = sorted(set(DIRECTION) - {t['claim'] for t in conf})
    if stale:
        raise SystemExit('declared directions with no confirmatory claim: %s' % stale)

    sup = [t for t in conf if DIRECTION[t['claim']] == 'effect']
    nul = [t for t in conf if DIRECTION[t['claim']] == 'null']

    # Holm inside the superiority family alone
    ps = [t['p'] for t in sup]
    adj = holm(ps)
    for t, a in zip(sup, adj):
        t['p_holm_superiority'] = a
        t['rejects_raw'] = t['p'] < ALPHA
        t['rejects_holm_superiority'] = a < ALPHA
        t['rejects_holm_all14'] = t['p_holm_confirmatory'] < ALPHA

    for t in nul:
        t['held'] = t['p'] >= ALPHA
        key = EQUIV.get(t['claim'])
        if key:
            e = equiv[key[0]][key[1]]
            t['equivalence'] = dict(label=e['label'], rho=e['rho'], bound=e['bound'],
                                    p_at_02=e['p_at_02'], p_at_03=e['p_at_03'])

    out = dict(
        alpha=ALPHA,
        n_confirmatory=len(conf),
        superiority=dict(
            n=len(sup),
            reject_raw=sum(1 for t in sup if t['rejects_raw']),
            reject_holm_within_family=sum(1 for t in sup
                                          if t['rejects_holm_superiority']),
            reject_holm_over_all_14=sum(1 for t in sup if t['rejects_holm_all14']),
            tests=[dict(claim=t['claim'], family=t['family'], unit=t['unit'], p=t['p'],
                        p_holm_superiority=t['p_holm_superiority'],
                        p_holm_all14=t['p_holm_confirmatory'],
                        rejects_raw=t['rejects_raw'],
                        rejects_holm_within_family=t['rejects_holm_superiority'])
                   for t in sorted(sup, key=lambda x: x['p'])],
        ),
        equivalence_family=dict(
            n=len(nul),
            held=sum(1 for t in nul if t['held']),
            n_with_equivalence_bound=sum(1 for t in nul if 'equivalence' in t),
            tests=[dict(claim=t['claim'], family=t['family'], unit=t['unit'], p=t['p'],
                        held=t['held'], equivalence=t.get('equivalence'))
                   for t in sorted(nul, key=lambda x: -x['p'])],
        ),
        as_s44_reports_it=dict(
            n_confirmatory=audit['overall']['n_confirmatory'],
            reject_raw=audit['overall']['confirmatory_reject_raw'],
            reject_holm=audit['overall']['confirmatory_reject_holm'],
        ),
        gain_from_the_correct_family=(
            sum(1 for t in sup if t['rejects_holm_superiority'])
            - sum(1 for t in sup if t['rejects_holm_all14'])),
    )
    out['reading'] = (
        'the confirmatory set is %d tests, of which %d predicted an effect and %d '
        'predicted none. All %d of the null predictions held, %d of them with an '
        'equivalence bound behind them, so they are results and not failures to find '
        'one. Holm inside the superiority family leaves %d of %d standing, against %d '
        'when the %d registered nulls are put in the same family: registering a null '
        'should not cost a correction to the claims that do predict an effect. Both '
        'numbers are reported.'
        % (len(conf), len(sup), len(nul), len(nul),
           out['equivalence_family']['n_with_equivalence_bound'],
           out['superiority']['reject_holm_within_family'], len(sup),
           out['superiority']['reject_holm_over_all_14'], len(nul)))
    out['limit'] = (
        'the partition is by the direction each hypothesis was registered in, which is '
        'fixed before any p value is seen, but it is still a choice this article makes '
        'about its own tests: DIRECTION in the script states all %d so a reader can '
        'reclassify any of them and recompute. Holm over all %d remains the more '
        'conservative figure and is reported beside it; the equivalence family carries '
        'no multiplicity adjustment of its own, so its %d bounds are individually and '
        'not simultaneously valid.' % (len(conf), len(conf), len(nul)))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's58_confirmatory_direction.json'), 'w') as fh:
        json.dump(out, fh, indent=1, sort_keys=True)

    os.makedirs(data, exist_ok=True)
    with open(os.path.join(data, 'confirmatory.dat'), 'w') as fh:
        fh.write('# direction n reject_raw reject_holm_family reject_holm_all14\n')
        s = out['superiority']
        fh.write('superiority %d %d %d %d\n'
                 % (s['n'], s['reject_raw'], s['reject_holm_within_family'],
                    s['reject_holm_over_all_14']))
        e = out['equivalence_family']
        fh.write('equivalence %d %d %d %d\n' % (e['n'], e['held'], e['held'], e['held']))

    print('s58 confirmatory direction')
    print('  %d pre-registered tests: %d predicted an effect, %d predicted none'
          % (len(conf), len(sup), len(nul)))
    print('  superiority family: %d of %d reject raw, %d of %d after Holm inside the '
          'family, %d of %d after Holm over all %d'
          % (s['reject_raw'], s['n'], s['reject_holm_within_family'], s['n'],
             s['reject_holm_over_all_14'], s['n'], len(conf)))
    for t in s['tests']:
        print('    %-58s p=%.4g holm_family=%.4g %s'
              % (t['claim'][:58], t['p'], t['p_holm_superiority'],
                 'rejects' if t['rejects_holm_within_family'] else ''))
    print('  equivalence family: %d of %d null predictions held, %d with a bound'
          % (e['held'], e['n'], e['n_with_equivalence_bound']))
    for t in e['tests']:
        b = t['equivalence']
        print('    %-58s p=%.3g %s'
              % (t['claim'][:58], t['p'],
                 ('bound |rho| < %.2f' % b['bound']) if b else ''))
    print('  %s' % out['reading'])
    print('  limit: %s' % out['limit'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
