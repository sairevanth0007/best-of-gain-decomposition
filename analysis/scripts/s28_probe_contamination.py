#!/usr/bin/env python3
"""What the overlap between the probe and the training corpus does to the
measured memorisation.

The central positive finding of the article is that the held-out loss turns
upwards while the training loss keeps falling.  Table 5 reports it on four
probe sets: the full development split, the full test split and the subsets of
each whose examples share less than 80% of their 10-token shingles with any
training target.  36 of the 56 development and 26 of the 54 test examples are
near-copies of a training target by that measure, and the one run in which the
full development split shows no rise -- DeepSeek vanilla, -4.7% -- is carried by
exactly those near-copies.

This script turns that observation into a quantity.  For each of the 24
(probe set, run) pairs it recomputes the change from cycle 25 to cycle 50, and
then pairs each full split with its own decontaminated subset in the same run,
so that the comparison holds the run, the split and the two cycles fixed and
varies only whether near-copies are kept.  The paired difference is the amount
by which a contaminated probe understates the memorisation; the sign test over
the 12 pairs is exact.

Because the near-copy subsets are smaller (20 and 28 examples), their values
are noisier, which widens the paired differences in both directions and does
not favour either; the direction, not the size, is what the sign test uses.

Reads only data/h_phaseb.dat (shipped with the article).  Writes
analysis/results/s28_probe_contamination.json and data/probecontam.dat.

Used in Section 6.3 (sec:htraj), its table, the reporting checklist and the
threats section.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import sign_test, holm

PROBES = {
    'V2': dict(label='development, all 56', split='development',
               n_examples=56, near_copies=36, clean=False, pair='V2j'),
    'V4': dict(label='test, all 54', split='test',
               n_examples=54, near_copies=26, clean=False, pair='V4b'),
    'V2j': dict(label='development, Jaccard < 0.8 (20)', split='development',
                n_examples=20, near_copies=0, clean=True, pair=None),
    'V4b': dict(label='test, Jaccard < 0.8 (28)', split='test',
                n_examples=28, near_copies=0, clean=True, pair=None),
}
RUNS = [(g, a) for g in ('qwen', 'deepseek', 'mistral') for a in ('vanilla', 'llmatic')]


def _mean(v):
    return sum(v) / len(v)


def run(results, data):
    P = {}
    with open(os.path.join(data, 'h_phaseb.dat')) as fh:
        fh.readline()
        for ln in fh:
            v, g, a, c, x = ln.split()
            P.setdefault((v, g, a), {})[int(c)] = float(x)

    rises = {}
    per_probe = {}
    for pv, meta in PROBES.items():
        vals = []
        for g, a in RUNS:
            d = P[(pv, g, a)]
            r = 100 * (d[50] / d[25] - 1)
            rises[(pv, g, a)] = r
            vals.append(r)
        per_probe[pv] = dict(
            label=meta['label'], n_examples=meta['n_examples'],
            near_copies=meta['near_copies'],
            near_copy_share=meta['near_copies'] / meta['n_examples'],
            clean=meta['clean'], n_runs=len(vals), mean=_mean(vals),
            min=min(vals), max=max(vals),
            positive=sum(1 for x in vals if x > 0),
            sign_p=sign_test(sum(1 for x in vals if x > 0), len(vals)),
            per_run={'%s %s' % (g, a): rises[(pv, g, a)] for g, a in RUNS})

    allr = [rises[(pv, g, a)] for pv in PROBES for g, a in RUNS]
    clean = [rises[(pv, g, a)] for pv in PROBES if PROBES[pv]['clean'] for g, a in RUNS]
    contaminated = [rises[(pv, g, a)] for pv in PROBES if not PROBES[pv]['clean'] for g, a in RUNS]

    pairs = []
    for pv, meta in PROBES.items():
        if not meta['pair']:
            continue
        for g, a in RUNS:
            full = rises[(pv, g, a)]
            cl = rises[(meta['pair'], g, a)]
            pairs.append(dict(run='%s %s' % (g, a), split=meta['split'],
                              full=full, decontaminated=cl, difference=cl - full))
    diffs = [p['difference'] for p in pairs]
    npos = sum(1 for d in diffs if d > 0)

    # The four per-probe sign tests are one family of six runs each, so the
    # smallest p any of them can return is 2/2^6 = 0.031 and three of them
    # return exactly that.  Holm over the family is what those four tests
    # support together.  The pooled counts below (24 probe-by-run values, or 12
    # for the clean probes) treat four measurements of the same six runs as
    # independent, which they are not: the run-level tests average over the
    # probes inside each run first, so the independent unit is the run.  The
    # pooled figures are kept as descriptions of the direction, not as tests.
    probe_keys = list(PROBES.keys())
    praw = [per_probe[k]['sign_p'] for k in probe_keys]
    padj = holm(praw)
    for k, a in zip(probe_keys, padj):
        per_probe[k]['sign_p_holm'] = a
    probe_family = dict(size=len(probe_keys), probes=probe_keys, p_raw=praw,
                        p_holm=padj,
                        n_reject_raw=sum(1 for x in praw if x < 0.05),
                        n_reject_holm=sum(1 for x in padj if x < 0.05),
                        smallest_attainable=sign_test(len(RUNS), len(RUNS)))

    def _run_level(keys):
        v = []
        for g, a in RUNS:
            xs = [rises[(pv, g, a)] for pv in keys]
            v.append(_mean(xs))
        pos = sum(1 for x in v if x > 0)
        return dict(n=len(v), positive=pos, mean=_mean(v), min=min(v),
                    max=max(v), sign_p=sign_test(pos, len(v)), per_run=v)
    run_level = dict(
        all_probes=_run_level(probe_keys),
        clean_probes=_run_level([k for k in probe_keys if PROBES[k]['clean']]))
    rl_pairs = []
    for g, a in RUNS:
        ds = [p['difference'] for p in pairs if p['run'] == '%s %s' % (g, a)]
        rl_pairs.append(_mean(ds))
    pos = sum(1 for x in rl_pairs if x > 0)
    run_level['paired'] = dict(n=len(rl_pairs), positive=pos,
                               mean_difference=_mean(rl_pairs),
                               min=min(rl_pairs), max=max(rl_pairs),
                               sign_p=sign_test(pos, len(rl_pairs)),
                               per_run=rl_pairs)

    out = dict(per_probe=per_probe, probe_family=probe_family,
               run_level=run_level,
               all_pairs=dict(n=len(allr), positive=sum(1 for x in allr if x > 0),
                              mean=_mean(allr), sign_p=sign_test(sum(1 for x in allr if x > 0), len(allr))),
               clean_probes=dict(n=len(clean), positive=sum(1 for x in clean if x > 0),
                                 mean=_mean(clean), min=min(clean), max=max(clean),
                                 sign_p=sign_test(sum(1 for x in clean if x > 0), len(clean))),
               contaminated_probes=dict(n=len(contaminated),
                                        positive=sum(1 for x in contaminated if x > 0),
                                        mean=_mean(contaminated), min=min(contaminated),
                                        max=max(contaminated)),
               paired=dict(n=len(diffs), positive=npos, mean_difference=_mean(diffs),
                           min=min(diffs), max=max(diffs),
                           sign_p=sign_test(npos, len(diffs)), pairs=pairs),
               gap_clean_minus_contaminated=_mean(clean) - _mean(contaminated))

    with open(os.path.join(results, 's28_probe_contamination.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'probecontam.dat'), 'w') as fh:
        fh.write('probe near_copy_share mean_rise min_rise max_rise positive n\n')
        for pv in ('V2', 'V4', 'V2j', 'V4b'):
            v = per_probe[pv]
            fh.write('%s %.4f %.4f %.4f %.4f %d %d\n' % (
                pv, v['near_copy_share'], v['mean'], v['min'], v['max'],
                v['positive'], v['n_runs']))

    print('s28 what probe contamination does to the measured memorisation')
    print('  probe set                        examples  near-copies  mean rise 25->50   range          positive')
    for pv in ('V2', 'V4', 'V2j', 'V4b'):
        v = per_probe[pv]
        print('  %-32s %4d      %4d (%2.0f%%)   %+7.2f%%        %+6.2f to %+6.2f   %d/%d (p=%.4f)'
              % (v['label'], v['n_examples'], v['near_copies'], 100 * v['near_copy_share'],
                 v['mean'], v['min'], v['max'], v['positive'], v['n_runs'], v['sign_p']))
    pf = out['probe_family']
    print('  the four probe tests are one family of %d runs each, so the '
          'smallest p any of them can return is %.4f; Holm over the family: %s'
          % (len(RUNS), pf['smallest_attainable'],
             ', '.join('%s %.4f' % (k, a)
                       for k, a in zip(pf['probes'], pf['p_holm']))))
    print('    %d of 4 reject raw, %d of 4 after Holm'
          % (pf['n_reject_raw'], pf['n_reject_holm']))
    rl = out['run_level']
    print('  the independent unit is the run, so the rise is also averaged over '
          'the probes inside each run and tested over the %d runs:'
          % rl['all_probes']['n'])
    for key, lbl in (('all_probes', 'all four probes'),
                     ('clean_probes', 'the two contamination-free probes')):
        v = rl[key]
        print('    %-34s mean %+.2f%%, positive in %d of %d (sign test p = %.4f)'
              % (lbl, v['mean'], v['positive'], v['n'], v['sign_p']))
    a = out['all_pairs']
    print('  pooled over all %d probe-run values the rise is positive in %d '
          '(p = %.2e, which counts four measurements of six runs as '
          'twenty-four; reported as a description of the direction, not as a '
          'test), mean %+.2f%%'
          % (a['n'], a['positive'], a['sign_p'], a['mean']))
    c = out['clean_probes']
    print('  pooled over the %d contamination-free values: positive %d/%d '
          '(p = %.2e, same caveat), mean %+.2f%%, smallest %+.2f%%'
          % (c['n'], c['positive'], c['n'], c['sign_p'], c['mean'], c['min']))
    pr = out['paired']
    print('  paired, same run and split, near-copies removed:')
    for p in pr['pairs']:
        print('    %-18s %-12s %+7.2f%% -> %+7.2f%%   %+6.2f'
              % (p['run'], p['split'], p['full'], p['decontaminated'], p['difference']))
    print('  mean understatement by a contaminated probe %+.2f points, in %d of %d pairs '
          '(sign test p = %.4f)' % (pr['mean_difference'], pr['positive'], pr['n'], pr['sign_p']))
    rp = rl['paired']
    print('    averaged within run first, so the %d pairs become %d runs: '
          'mean %+.2f points, positive in %d of %d (sign test p = %.4f)'
          % (pr['n'], rp['n'], rp['mean_difference'], rp['positive'], rp['n'],
             rp['sign_p']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
