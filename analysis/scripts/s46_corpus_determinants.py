#!/usr/bin/env python3
"""What the shipped corpus determines: effective size, redundancy on one fixed
metric, and the size prior traced back to the data the generator was fitted on.

The base corpus ships with the article (Section 3, s43) because every claim
about what the generator was fitted to rests on it.  s43 verifies it as an
artefact -- the split sizes, the disjointness, the checksums, the screening as
shipped data.  This script asks what it *determines*, which is a different
question and the one the measurements of Sections 6 and 7 keep running into.

Three things.

1. Effective size.  The trainer received 444 training rows, but each of the 222
   source models behind the training split contributes one `full` and one
   `infill` example with the same target program, so the rows carry 222
   distinct programs.  The script re-derives that from the shipped files and
   then asks how distinct those 222 are from each other, on one tokenisation
   stated in the open and applied identically everywhere.

2. Redundancy on a matched metric.  s43 records that the shipped closeness
   values cannot be re-derived: a reference recomputation over five
   tokenisations does not reproduce them.  That leaves one question open which
   the corpus can answer without them -- how redundant the corpus is with
   itself, against how redundant the held-out splits are with it, measured the
   same way.  Running the same five tokenisations on both sides makes the two
   comparable even though neither reproduces the shipped values.  On all five,
   the held-out examples are no more redundant with the training split than the
   distinct training programs are with each other, and the within-training
   maximum exceeds the cross-split maximum every time.  Two consequences
   follow and both are stated: the screened subsets of Section 6.4 are
   conservative under every metric tried, so the memorisation rise measured on
   them is if anything understated; and the redundancy is a property of a
   corpus curated out of a genetic-algorithm population, not of how the splits
   were cut.

3. The size prior, traced to the corpus.  Section 7.5 prices the generator's
   size prior at +0.0234 to +0.0335 and calls it an association, because the
   generator chose those sizes.  The corpus now ships, so the prior has a
   measurable antecedent: the parameter estimate of every training target.
   Reweighting the per-band hit rates of Section 7.5 by the corpus's own size
   distribution -- not by a band chosen after seeing the hits -- gives what the
   generator would reach if it merely wrote candidates the size of the data it
   was fitted on.  That is the one restriction in this article that needs no
   new generator, no prompt change and no decoding constraint, only a corpus
   curated by a number the corpus already carries, and 40.1% of the training
   rows do not carry it.

Reads data/base_corpus/{train,dev,test}.jsonl and screening.json,
data/sizebudget.dat, data/params_onepoch.dat (all shipped with the article) and
the reports of s8, s26, s39 and s43.  Writes
analysis/results/s46_corpus_determinants.json and data/corpuseff.dat.

Used in Section 3.1 (sec:corpuseff), Section 6.4, Section 7.5, Section 7.8,
the reporting checklist and the threats section.
"""
import json, math, os, re, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson

TOKENISATIONS = [('word', 10), ('ident', 10), ('ident', 20), ('char', 40), ('line', 3)]
CAPS = [0.5, 0.7, 0.8, 0.9]
OPERATING_N = 625          # the operating point Section 7.6 prices on


def _tokens(text, how):
    if how == 'word':
        return text.split()
    if how == 'ident':
        return re.findall(r'[A-Za-z_][A-Za-z_0-9]*|\d+|[^\sA-Za-z_0-9]', text)
    if how == 'char':
        return list(re.sub(r'\s+', '', text))
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _shingles(text, how, k):
    t = _tokens(text, how)
    return set(tuple(t[i:i + k]) for i in range(max(1, len(t) - k + 1)))


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    i = len(a & b)
    return i / (len(a) + len(b) - i)


def _readdat(path):
    with open(path) as fh:
        hdr = fh.readline().split()
        return hdr, [ln.split() for ln in fh
                     if ln.strip() and not ln.startswith('#')]


def _emax_atoms(xs, n):
    """E[max of n iid draws] for the empirical distribution of sorted atoms."""
    N = len(xs)
    return sum(xs[k] * (((k + 1) / N) ** n - (k / N) ** n) for k in range(N))


def _band(p):
    return math.floor(math.log10(p) * 2) / 2.0 if p and p > 0 else None


def run(results, data):
    base = os.path.join(data, 'base_corpus')
    load = lambda n: [json.loads(ln) for ln in open(os.path.join(base, n))]
    tr, dv, te = load('train.jsonl'), load('dev.jsonl'), load('test.jsonl')
    target = lambda r: r['messages'][-1]['content']
    s8 = json.load(open(os.path.join(results, 's8_corpus_dilution.json')))
    s26 = json.load(open(os.path.join(results, 's26_budget_currency.json')))
    s39 = json.load(open(os.path.join(results, 's39_sampling_ceiling.json')))
    s43 = json.load(open(os.path.join(results, 's43_corpus_release.json')))
    slope = s26['fit']['b']

    # ---- 1. effective size ------------------------------------------------
    counts = {}
    for r in tr:
        counts[target(r)] = counts.get(target(r), 0) + 1
    distinct = sorted(counts)
    types = {}
    for r in tr:
        types[r['meta'].get('type')] = types.get(r['meta'].get('type'), 0) + 1
    effective = dict(
        rows=len(tr), distinct_programs=len(distinct),
        presentations_per_program=sorted(set(counts.values())),
        rows_per_distinct=len(tr) / len(distinct),
        example_types=types,
        sources=s43['sources']['train'],
        families={k: sum(1 for r in tr if r['meta'].get('family') == k)
                  for k in sorted({r['meta'].get('family') for r in tr})})
    fam = effective['families']
    tot = sum(fam.values())
    ent = -sum((v / tot) * math.log(v / tot) for v in fam.values() if v)
    effective['family_entropy_nats'] = ent
    effective['effective_families'] = math.exp(ent)
    effective['largest_family_share'] = max(fam.values()) / tot

    # the dilution of Section 6.6 in distinct programs rather than rows
    per_run = []
    for name, d in s8['dilution'].items():
        f = len(tr) / len(distinct)
        per_run.append(dict(run=name, ratio_rows=d['ratio'],
                            ratio_programs=d['ratio'] / f,
                            base_presentations=d['base_presentations'],
                            base_programs=d['base_presentations'] / f,
                            own_presentations=d['own_presentations']))
    dilution = dict(
        per_run=per_run,
        mean_ratio_rows=statistics.mean(r['ratio_rows'] for r in per_run),
        mean_ratio_programs=statistics.mean(r['ratio_programs'] for r in per_run),
        factor=len(tr) / len(distinct),
        caveat='the factor applies to the base side, which the shipped corpus '
               'resolves into distinct programs; whether the generated side '
               'carries the same duplication the shipped data cannot say, and '
               'if it does the ratio is unchanged and only both counts halve')

    # ---- 2. redundancy on a matched metric --------------------------------
    red = []
    for how, k in TOKENISATIONS:
        U = [_shingles(t, how, k) for t in distinct]
        within = []
        for i in range(len(U)):
            within.append(max(_jaccard(U[i], U[j])
                              for j in range(len(U)) if j != i))
        row = dict(tokenisation=how, shingle=k,
                   within_median=statistics.median(within),
                   within_max=max(within),
                   within_at_cap={('%.1f' % c): sum(1 for b in within if b >= c)
                                  for c in CAPS},
                   n_distinct=len(U))
        for nm, rows in (('dev', dv), ('test', te)):
            cross = [max(_jaccard(_shingles(target(r), how, k), u) for u in U)
                     for r in rows]
            row[nm] = dict(n=len(cross), median=statistics.median(cross),
                           max=max(cross),
                           at_cap={('%.1f' % c): sum(1 for b in cross if b >= c)
                                   for c in CAPS},
                           above_shipped_cap=sum(1 for b in cross if b >= 0.8),
                           shipped_near_copy=s43['screening']['splits'][nm]['n_near_copy'])
        row['cross_minus_within_median'] = row['dev']['median'] - row['within_median']
        row['within_max_exceeds_cross'] = (row['within_max'] >
                                           max(row['dev']['max'], row['test']['max']))
        red.append(row)
    redundancy = dict(
        rows=red,
        metrics=len(red),
        metrics_with_within_max_higher=sum(1 for r in red if r['within_max_exceeds_cross']),
        max_cross_minus_within=max(abs(r['cross_minus_within_median']) for r in red),
        dev_above_cap_range=[min(r['dev']['above_shipped_cap'] for r in red),
                             max(r['dev']['above_shipped_cap'] for r in red)],
        test_above_cap_range=[min(r['test']['above_shipped_cap'] for r in red),
                              max(r['test']['above_shipped_cap'] for r in red)],
        shipped_dev=s43['screening']['splits']['dev']['n_near_copy'],
        shipped_test=s43['screening']['splits']['test']['n_near_copy'],
        reading='the cap of 0.8 selects more near-copies than any tokenisation '
                'tried here finds, so the screened subsets are conservative '
                'under every one of them, and the memorisation rise measured '
                'on them is if anything understated')

    # ---- 3. the size prior, traced to the corpus --------------------------
    pe = [r['meta'].get('param_estimate') for r in tr]
    unknown = sum(1 for p in pe if not p or p <= 0)
    cb = {}
    for p in pe:
        b = _band(p)
        if b is not None:
            cb[b] = cb.get(b, 0) + 1
    known = sum(cb.values())
    hdr, rows = _readdat(os.path.join(data, 'sizebudget.dat'))
    gen = {}
    for r in rows:
        gen[float(r[hdr.index('band')])] = dict(
            share=float(r[hdr.index('share')]), rate=float(r[hdr.index('rate')]),
            n=int(r[hdr.index('n')]))
    shared = sorted(b for b in cb if b in gen)
    gmass = sum(gen[b]['share'] for b in shared)
    cmass = float(known)
    bands = []
    for b in shared:
        bands.append(dict(band=b, corpus_n=cb[b], corpus_share=cb[b] / cmass,
                          gen_share=gen[b]['share'] / gmass, rate=gen[b]['rate'],
                          gen_n=gen[b]['n'],
                          shift=gen[b]['share'] / gmass - cb[b] / cmass))
    rate_gen = sum(x['gen_share'] * x['rate'] for x in bands)
    rate_cor = sum(x['corpus_share'] * x['rate'] for x in bands)
    factor = rate_cor / rate_gen if rate_gen else float('nan')
    xs = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        h2 = fh.readline().split()
        ia, isrc = h2.index('accuracy'), h2.index('source')
        for ln in fh:
            f = ln.split()
            if f[isrc] == 'generated':
                xs.append(float(f[ia]))
    xs.sort()
    e_base = _emax_atoms(xs, OPERATING_N)
    e_lever = _emax_atoms(xs, int(round(OPERATING_N * factor)))
    sweep = []
    for n in (25, 125, 625, 1250, 5000):
        a = _emax_atoms(xs, n)
        b = _emax_atoms(xs, int(round(n * factor)))
        sweep.append(dict(n=n, e_max=a, e_max_lever=b, gain=b - a))
    moved = sorted(bands, key=lambda x: x['shift'])
    prior = dict(
        n_rows=len(tr), unknown_size=unknown, unknown_share=unknown / len(tr),
        known=known, bands=bands,
        hit_quantile=s39 and 0.95,
        rate_generated=rate_gen, rate_corpus_matched=rate_cor,
        factor=factor,
        worth_logfit=slope * math.log(factor),
        worth_bounded=e_lever - e_base,
        worth_bounded_curve=sweep,
        worth_bounded_25=sweep[0]['gain'],
        operating_n=OPERATING_N,
        e_max_at_operating=e_base,
        band_into=moved[-1]['band'], band_into_shift=moved[-1]['shift'],
        band_into_rate=moved[-1]['rate'],
        band_out_of=moved[0]['band'], band_out_of_shift=moved[0]['shift'],
        band_out_of_rate=moved[0]['rate'],
        yardstick=s39['currency']['rows'][0]['gain'] if s39['currency']['rows'] else 0.0116,
        caveat='the per-band rates are quantiles of the same pool, so they are '
               'in-sample, and where the shift between the corpus and the '
               'output arises -- pretraining, prompt or fine-tuning -- the '
               'shipped data cannot say')

    out = dict(effective_size=effective, dilution=dilution,
               redundancy=redundancy, size_prior=prior,
               headline=dict(
                   rows=len(tr), distinct_programs=len(distinct),
                   effective_families=effective['effective_families'],
                   largest_family_share=effective['largest_family_share'],
                   mean_ratio_rows=dilution['mean_ratio_rows'],
                   mean_ratio_programs=dilution['mean_ratio_programs'],
                   metrics=len(red),
                   metrics_with_within_max_higher=redundancy['metrics_with_within_max_higher'],
                   dev_above_cap_max=redundancy['dev_above_cap_range'][1],
                   shipped_dev=redundancy['shipped_dev'],
                   unknown_share=prior['unknown_share'],
                   corpus_factor=factor,
                   corpus_worth_logfit=prior['worth_logfit'],
                   corpus_worth_bounded=prior['worth_bounded'],
                   corpus_worth_bounded_25=prior['worth_bounded_25']))

    with open(os.path.join(results, 's46_corpus_determinants.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'corpuseff.dat'), 'w') as fh:
        fh.write('band corpus_share gen_share rate shift corpus_n gen_n\n')
        for x in bands:
            fh.write('%.1f %.5f %.5f %.5f %+.5f %d %d\n' % (
                x['band'], x['corpus_share'], x['gen_share'], x['rate'],
                x['shift'], x['corpus_n'], x['gen_n']))
        fh.write('# tokenisation shingle within_median dev_median test_median '
                 'within_max dev_above_cap test_above_cap\n')
        for r in red:
            fh.write('# %s %d %.4f %.4f %.4f %.4f %d %d\n' % (
                r['tokenisation'], r['shingle'], r['within_median'],
                r['dev']['median'], r['test']['median'], r['within_max'],
                r['dev']['above_shipped_cap'], r['test']['above_shipped_cap']))

    print('s46 what the shipped corpus determines')
    print('  effective size: %d training rows carry %d distinct target programs '
          '(%d source models, one full and one infill example each)'
          % (len(tr), len(distinct), effective['sources']))
    print('    one family holds %.1f%% of them, so the corpus is %.2f families '
          'wide by entropy' % (100 * effective['largest_family_share'],
                               effective['effective_families']))
    print('    the dilution of Section 6.6 is %.1f:1 in rows and %.1f:1 in distinct '
          'programs' % (dilution['mean_ratio_rows'], dilution['mean_ratio_programs']))
    print('  redundancy, same metric on both sides, over %d tokenisations:' % len(red))
    for r in red:
        print('    %-5s k=%-2d within-train median %.3f max %.3f | dev %.3f | test %.3f | '
              'above the shipped cap: %d of %d dev, %d of %d test'
              % (r['tokenisation'], r['shingle'], r['within_median'], r['within_max'],
                 r['dev']['median'], r['test']['median'],
                 r['dev']['above_shipped_cap'], r['dev']['n'],
                 r['test']['above_shipped_cap'], r['test']['n']))
    print('    the within-training maximum exceeds the cross-split maximum on %d of %d, '
          'and the two medians never differ by more than %.3f'
          % (redundancy['metrics_with_within_max_higher'], len(red),
             redundancy['max_cross_minus_within']))
    print('    the shipped screening calls %d of %d development and %d of %d test examples '
          'near-copies; these metrics find %d to %d and %d to %d'
          % (redundancy['shipped_dev'], len(dv), redundancy['shipped_test'], len(te),
             redundancy['dev_above_cap_range'][0], redundancy['dev_above_cap_range'][1],
             redundancy['test_above_cap_range'][0], redundancy['test_above_cap_range'][1]))
    print('  the size prior against the corpus it was fitted on:')
    print('    %d of %d training rows (%.1f%%) carry no parameter estimate'
          % (unknown, len(tr), 100 * prior['unknown_share']))
    print('    the generator moves %+.1f points of its output into 10^%.1f, where %.1f%% of '
          'candidates reach the top of the pool, and %+.1f points out of 10^%.1f, where '
          '%.1f%% do' % (100 * moved[-1]['shift'], moved[-1]['band'],
                         100 * moved[-1]['rate'], 100 * moved[0]['shift'],
                         moved[0]['band'], 100 * moved[0]['rate']))
    print('    writing candidates the size of its own corpus raises the hit rate from %.2f%% '
          'to %.2f%%, a %.3f-fold sampling budget worth %+.4f on the logarithmic fit and '
          '%+.4f on the bounded curve at %d candidates'
          % (100 * rate_gen, 100 * rate_cor, factor, prior['worth_logfit'],
             prior['worth_bounded'], OPERATING_N))
    print('    on the bounded curve the lever is a small-budget one, like the band of '
          'Section 7.6: %s'
          % ', '.join('%+.4f at %d' % (r['gain'], r['n']) for r in sweep))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
