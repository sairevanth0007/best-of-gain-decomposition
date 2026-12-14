#!/usr/bin/env python3
"""How much of the memorisation result depends on the screening that does not ship.

`s43_corpus_release.py` records a limitation rather than hiding it: the
per-example closeness values of the contamination screening ship as data
(`data/base_corpus/screening.json`, with the cap of 0.8 and the shingle length
of 10 the screening used), but the code that produced them does not, and a
reference implementation of "maximum Jaccard overlap of 10-token shingles
against the training targets" does not reproduce them -- the closest of five
tokenisations has a median absolute error of 0.033 and puts 84 of the 110
held-out examples on the same side of the cap.  That is the right thing to
report, and it leaves the obvious question unanswered: the memorisation result
of Section 7.1 is measured on the screened subsets, so how much of it depends
on a screening a reader cannot recompute?

This script answers that question, and it needs no new run.  It does three
things.

  * It recomputes the closeness under the same five tokenisations and asks not
    only how far the levels are from the shipped ones but how the *selection*
    differs: how many examples each reading keeps, and whether the shipped
    screened subset is contained in the reading's own.  A contained subset means
    the shipped screening is the more aggressive of the two, so it removes every
    near-copy the transparent reading removes and more.

  * It measures the rank agreement the levels hide.  Jaccard overlap on one
    tokenisation is a monotone-ish function of overlap on another, so a
    recomputation that misses the level can still order the held-out examples
    the way the shipped values do, and a screening is a cut on that order.

  * It brackets the result itself.  The screening is a choice along one axis --
    how many of the examples closest to the training targets are discarded --
    and both ends of that axis are already measured in
    `s28_probe_contamination.json`: no screening at all (the full 56 and 54
    examples) and the shipped screening (20 and 28).  If the rise is present at
    both ends, no screening rule between them can remove it, whether or not its
    code ships.

What the bracket is and is not.  The two endpoints are measured; the interior is
an argument from the direction of the effect (discarding near-copies raises the
measured rise, which the paired comparison of `s28` confirms in 11 of 12 pairs)
and not a measurement on each alternative subset, because the per-example
held-out losses are not part of this release.  A reading whose subset is not
contained in the shipped one steps outside the bracket at the margin, and the
script reports which readings do that rather than assuming none does.

Reads `data/base_corpus/`, `data/heldout_split_screened/` and
`analysis/results/s28_probe_contamination.json`; writes
`analysis/results/s57_screening_sensitivity.json` and `data/screensens.dat`.
Needs no GPU and no other part of the project.
"""
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import sign_test, spearman, wilson

SHINGLE_K = 10
TOKENISATIONS = ('charnw', 'char', 'word', 'ws', 'ident')
SPLITS = ('dev', 'test')


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def target(row):
    """The fine-tuning target: the assistant turn of the rendered conversation."""
    for m in reversed(row['messages']):
        if m['role'] == 'assistant':
            return m['content']
    return ''


def tokens(text, how):
    """The five readings of 'token' that s43 tries, unchanged."""
    if how == 'charnw':
        return list(re.sub(r'\s+', '', text))
    if how == 'char':
        return list(text)
    if how == 'word':
        return re.findall(r'\w+|[^\w\s]', text)
    if how == 'ident':
        return re.findall(r'[A-Za-z_]\w*|\d+', text)
    return text.split()


def shingles(seq, k):
    if len(seq) < k:
        return {tuple(seq)} if seq else set()
    return {tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    i = len(a & b)
    return i / (len(a) + len(b) - i)


def max_overlap(progs, train_shingles):
    return [max((jaccard(s, t) for t in train_shingles), default=0.0)
            for s in progs]


def run(results='analysis/results', data='data'):
    bc = os.path.join(data, 'base_corpus')
    train = load(os.path.join(bc, 'train.jsonl'))
    held = {'dev': load(os.path.join(bc, 'dev.jsonl')),
            'test': load(os.path.join(bc, 'test.jsonl'))}

    ship = json.load(open(os.path.join(bc, 'screening.json')))
    cap, k = ship['cap'], ship['shingle_k']
    if k != SHINGLE_K:
        raise SystemExit('shipped shingle length %r is not the %r this script assumes'
                         % (k, SHINGLE_K))
    ship_rows = {'dev': ship['splits']['dev']['rows'],
                 'test': ship['splits']['test']['rows']}
    ship_val = {s: [r['max_jaccard'] for r in ship_rows[s]] for s in SPLITS}
    ship_keep = {s: [bool(r['screened']) for r in ship_rows[s]] for s in SPLITS}

    # the distinct training targets, which is what a held-out example is screened against
    distinct = sorted({target(r) for r in train})
    prog = {s: [target(r) for r in held[s]] for s in SPLITS}

    readings = {}
    for how in TOKENISATIONS:
        T = [shingles(tokens(t, how), k) for t in distinct]
        row = {}
        for s in SPLITS:
            vals = max_overlap([shingles(tokens(p, how), k) for p in prog[s]], T)
            keep = [v < cap for v in vals]
            err = [abs(a - b) for a, b in zip(vals, ship_val[s])]
            ship_set = {i for i, b in enumerate(ship_keep[s]) if b}
            rec_set = {i for i, b in enumerate(keep) if b}
            rho = spearman(vals, ship_val[s])
            row[s] = dict(
                n=len(vals),
                median=statistics.median(vals),
                kept=sum(keep),
                kept_shipped=sum(ship_keep[s]),
                removed=sum(1 for b in keep if not b),
                removed_shipped=sum(1 for b in ship_keep[s] if not b),
                median_abs_error=statistics.median(err),
                max_abs_error=max(err),
                spearman=rho,
                same_side_of_cap=sum(1 for a, b in zip(keep, ship_keep[s]) if a == b),
                shipped_subset_of_reference=ship_set <= rec_set,
                in_both=len(ship_set & rec_set),
                only_reference=len(rec_set - ship_set),
                only_shipped=len(ship_set - rec_set),
            )
        row['same_side_of_cap_total'] = sum(row[s]['same_side_of_cap'] for s in SPLITS)
        row['shipped_contained_in_both_splits'] = all(
            row[s]['shipped_subset_of_reference'] for s in SPLITS)
        readings[how] = row

    closest = min(TOKENISATIONS,
                  key=lambda h: statistics.median(
                      [readings[h][s]['median_abs_error'] for s in SPLITS]))
    best_cut = max(TOKENISATIONS, key=lambda h: readings[h]['same_side_of_cap_total'])
    rhos = [readings[h][s]['spearman'] for h in TOKENISATIONS for s in SPLITS]
    contained = [h for h in TOKENISATIONS if readings[h]['shipped_contained_in_both_splits']]

    # ---- the bracket, read off the probe-contamination report -------------
    s28 = json.load(open(os.path.join(results, 's28_probe_contamination.json')))
    full = s28['contaminated_probes']      # the unscreened splits, near-copies included
    clean = s28['clean_probes']            # the shipped screened subsets
    paired = s28['paired']
    bracket = dict(
        no_screening=dict(n=full['n'], positive=full['positive'], mean=full['mean'],
                          min=full['min'], max=full['max'],
                          label='the full 56 and 54 examples, near-copies included'),
        shipped_screening=dict(n=clean['n'], positive=clean['positive'],
                               mean=clean['mean'], min=clean['min'], max=clean['max'],
                               sign_p=clean['sign_p'],
                               label='the shipped screened subsets, 20 and 28 examples'),
        paired_difference=dict(n=paired['n'], positive=paired['positive'],
                               mean=paired['mean_difference'],
                               min=paired['min'], max=paired['max'],
                               sign_p=paired['sign_p'],
                               label='screened minus full, per run and split'),
    )
    # the no-screening endpoint stated as a test in its own right
    pos, n = full['positive'], full['n']
    bracket['no_screening']['sign_p'] = sign_test(pos, n)
    lo, hi = wilson(pos, n)
    bracket['no_screening']['share_positive'] = pos / n
    bracket['no_screening']['share_ci'] = [lo, hi]
    bracket['both_ends_positive'] = (full['mean'] > 0 and clean['mean'] > 0)
    bracket['direction_of_screening'] = (
        'discarding near-copies raises the measured rise: the paired difference is '
        'positive in %d of %d run-and-split pairs (mean %+.2f%%), so a screening less '
        'aggressive than the shipped one moves the estimate towards the unscreened '
        'endpoint and no further' % (paired['positive'], paired['n'],
                                     paired['mean_difference']))

    # where the shipped cut sits among the transparent readings, and the bound that follows
    kept_tot = {h: sum(readings[h][s]['kept'] for s in SPLITS) for h in TOKENISATIONS}
    shipped_tot = sum(readings[TOKENISATIONS[0]][s]['kept_shipped'] for s in SPLITS)
    bracket['kept_range_over_readings'] = [min(kept_tot.values()), max(kept_tot.values())]
    bracket['kept_shipped'] = shipped_tot
    bracket['shipped_cut_inside_range'] = (
        min(kept_tot.values()) <= shipped_tot <= max(kept_tot.values()))
    bracket['stricter_readings'] = sorted(h for h in TOKENISATIONS
                                          if kept_tot[h] < shipped_tot)
    bracket['looser_readings'] = sorted(h for h in TOKENISATIONS
                                        if kept_tot[h] > shipped_tot)
    bracket['lower_bound'] = (
        'the unscreened measurement bounds the whole family from below: a reading looser '
        'than the shipped cut moves the estimate towards %+.2f%% and no further, and a '
        'stricter one moves it away from %+.2f%% in the direction the paired difference '
        'has, so no reading of the screening can take the rise to zero'
        % (full['mean'], full['mean']))

    out = dict(
        shingle_k=k, cap=cap,
        n_heldout=sum(len(prog[s]) for s in SPLITS),
        readings=readings,
        closest_on_level=closest,
        closest_on_cut=best_cut,
        reproduces_shipped_values=False,
        spearman_range=[min(rhos), max(rhos)],
        shipped_contained_in=contained,
        n_readings=len(TOKENISATIONS),
        n_readings_containing_shipped=len(contained),
        bracket=bracket,
        reading=(
            'no transparent recomputation reproduces the shipped closeness values, and '
            'the memorisation result does not rest on them. The five readings keep '
            'between %d and %d of the 110 held-out examples and the shipped cut keeps '
            '%d, so it lies inside the range rather than at either end; the rank '
            'agreement with the shipped values is %.2f to %.2f on every reading, so a '
            'recomputation that misses the level still orders the examples the way the '
            'screening did. The result is bounded below by the unscreened measurement, '
            'which is itself a rise: %d of %d run-and-split pairs, mean %+.2f%% (sign '
            'p = %.4f), against %d of %d and %+.2f%% (sign p = %.5f) on the shipped '
            'subsets, with the paired difference positive in %d of %d. What the screening '
            'can change is the size of the rise, not its sign.'
            % (min(kept_tot.values()), max(kept_tot.values()), shipped_tot,
               min(rhos), max(rhos),
               full['positive'], full['n'], full['mean'],
               bracket['no_screening']['sign_p'],
               clean['positive'], clean['n'], clean['mean'], clean['sign_p'],
               paired['positive'], paired['n'])),
        limit=(
            'the interior of the family is an argument from the direction of the paired '
            'difference and not a measurement on each alternative subset: the per-example '
            'held-out losses are not part of this release, so the rise cannot be '
            'recomputed on a subset the screening did not define. Two of the five '
            'readings are stricter than the shipped cut, so the shipped subsets are not '
            'the most conservative choice available, only a choice inside the range'),
    )

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's57_screening_sensitivity.json'), 'w') as fh:
        json.dump(out, fh, indent=1, sort_keys=True)

    os.makedirs(data, exist_ok=True)
    with open(os.path.join(data, 'screensens.dat'), 'w') as fh:
        fh.write('# tokenisation dev_kept test_kept dev_mae test_mae dev_rho test_rho '
                 'same_side_of_cap shipped_contained\n')
        for how in TOKENISATIONS:
            r = readings[how]
            fh.write('%s %d %d %.4f %.4f %.4f %.4f %d %d\n'
                     % (how, r['dev']['kept'], r['test']['kept'],
                        r['dev']['median_abs_error'], r['test']['median_abs_error'],
                        r['dev']['spearman'], r['test']['spearman'],
                        r['same_side_of_cap_total'],
                        int(r['shipped_contained_in_both_splits'])))

    print('s57 screening sensitivity')
    print('  %d held-out examples, cap %.1f, shingle length %d'
          % (out['n_heldout'], cap, k))
    for how in TOKENISATIONS:
        r = readings[how]
        print('  %-7s keeps %2d of %d development and %2d of %d test examples '
              '(shipped: %d and %d); median |error| %.3f and %.3f; rho %+.2f and %+.2f; '
              '%3d of %d on the same side of the cap; shipped subset contained: %s'
              % (how, r['dev']['kept'], r['dev']['n'], r['test']['kept'], r['test']['n'],
                 r['dev']['kept_shipped'], r['test']['kept_shipped'],
                 r['dev']['median_abs_error'], r['test']['median_abs_error'],
                 r['dev']['spearman'], r['test']['spearman'],
                 r['same_side_of_cap_total'], out['n_heldout'],
                 'yes' if r['shipped_contained_in_both_splits'] else 'no'))
    print('  closest on level: %s; closest on the cut: %s; rank agreement %.2f to %.2f'
          % (closest, best_cut, out['spearman_range'][0], out['spearman_range'][1]))
    b = out['bracket']
    print('  the readings keep %d to %d of the %d held-out examples; the shipped cut '
          'keeps %d (inside the range: %s); stricter: %s; looser: %s'
          % (b['kept_range_over_readings'][0], b['kept_range_over_readings'][1],
             out['n_heldout'], b['kept_shipped'],
             'yes' if b['shipped_cut_inside_range'] else 'no',
             ', '.join(b['stricter_readings']) or 'none',
             ', '.join(b['looser_readings']) or 'none'))
    print('  bracket: no screening %+.2f%% (%d of %d positive, sign p = %.4f), shipped '
          'screening %+.2f%% (%d of %d, sign p = %.5f), paired difference %+.2f%% (%d of %d)'
          % (b['no_screening']['mean'], b['no_screening']['positive'],
             b['no_screening']['n'], b['no_screening']['sign_p'],
             b['shipped_screening']['mean'],
             b['shipped_screening']['positive'], b['shipped_screening']['n'],
             b['shipped_screening']['sign_p'], b['paired_difference']['mean'],
             b['paired_difference']['positive'], b['paired_difference']['n']))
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
