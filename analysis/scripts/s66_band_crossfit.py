#!/usr/bin/env python3
"""The size band's worth, measured out of sample.

Section~\\ref{sec:sizebudget} prices the generator's size prior by counting how
often a candidate of a given parameter count reaches the top 5 per cent of the
pool.  Section~\\ref{sec:threats} records the defect of that measurement in one
line: the threshold is a quantile of the same pool the rates are counted in, so
the rates are in-sample, and an in-sample rate is optimistic by an amount the
article does not measure.  Nothing but cross-fitting is needed to measure it,
and cross-fitting needs no new candidate.

The pool is split by architecture rather than by candidate, because the repeat
key is what the pool's dependence runs along: every candidate of a parameter
count goes to the same side.  The top-5-per-cent threshold is then taken on one
side only and the hit rates --- inside the band and over the pool --- are counted
on the other, so the quantile and the rates never see the same candidate.  The
multiplier the article quotes is the ratio of the two, and the distribution of
that ratio over many splits is its out-of-sample sampling distribution.

Three readings come out of it.  The median out-of-sample multiplier is the
honest value of the lever.  Its difference from the in-sample multiplier is the
optimism the article's line concedes without quantifying.  And the share of
splits in which the multiplier exceeds one is the out-of-sample form of the
claim that the band is a lever at all, which the in-sample rate cannot make.

The same split is applied at four choices of the hit threshold, because the
article reports its band value over four thresholds and an in-sample optimism
that grows with the threshold would be a different finding from one that does
not.

Reads data/params_onepoch.dat and, where it is present, the report of s34.
Writes analysis/results/s66_band_crossfit.json and data/bandcf.dat.  Standard
library only.

Used in Sections 9 and 14 of the article; Sections S3, S10.1 and S14 of the
supplement; Figure S30.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson                                 # noqa: E402

SEED = 20261207
SPLITS = 1200
MIN_BAND = 20                 # held-out band candidates needed for a usable split
BANDS = [('1e6-1e7', 6.0, 7.0), ('1e6.5-1e7', 6.5, 7.0),
         ('1e6-1e6.5', 6.0, 6.5), ('1e5.5-1e6', 5.5, 6.0)]
QUANTILES = [0.90, 0.95, 0.98, 0.99]


def read_pool(data):
    gen = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_p, i_a) and f[i_s] == 'generated':
                gen.append((int(float(f[i_p])), float(f[i_a])))
    return gen


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float('nan')
    i = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[i]


def pct(v, q):
    s = sorted(v)
    if not s:
        return float('nan')
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def run(results='analysis/results', data='data'):
    rng = random.Random(SEED)
    gen = read_pool(data)
    by = {}
    for p, a in gen:
        by.setdefault(p, []).append(a)
    keys = sorted(by)
    logs = {p: math.log10(p) for p in keys}

    out = dict(seed=SEED, splits=SPLITS, n=len(gen), n_keys=len(keys), bands=[])
    for q in QUANTILES:
        all_sorted = sorted(a for _, a in gen)
        thr_in = quantile(all_sorted, q)
        base_in = sum(1 for _, a in gen if a >= thr_in) / len(gen)
        for name, lo, hi in BANDS:
            band_keys = [p for p in keys if lo <= logs[p] < hi]
            in_sel = [a for p in band_keys for a in by[p]]
            in_rate = (sum(1 for a in in_sel if a >= thr_in) / len(in_sel)) if in_sel else float('nan')
            in_mult = in_rate / base_in if base_in > 0 else float('nan')

            ratios, above_one, usable = [], 0, 0
            for _ in range(SPLITS):
                sh = keys[:]
                rng.shuffle(sh)
                train = set(sh[:len(sh) // 2])
                tr = [a for p in train for a in by[p]]
                te_keys = [p for p in keys if p not in train]
                te = [a for p in te_keys for a in by[p]]
                band_te = [a for p in te_keys if lo <= logs[p] < hi for a in by[p]]
                if len(band_te) < MIN_BAND or not tr or not te:
                    continue
                thr = quantile(sorted(tr), q)
                base = sum(1 for a in te if a >= thr) / len(te)
                if base <= 0:
                    continue
                r = (sum(1 for a in band_te if a >= thr) / len(band_te)) / base
                usable += 1
                ratios.append(r)
                if r > 1.0:
                    above_one += 1
            lo_w, hi_w = wilson(above_one, usable) if usable else (float('nan'),) * 2
            med = pct(ratios, 0.5) if ratios else float('nan')
            out['bands'].append(dict(
                band=name, lo=lo, hi=hi, quantile=q,
                n_band=len(in_sel), n_band_keys=len(band_keys),
                in_sample_multiplier=in_mult, in_sample_rate=in_rate,
                in_sample_base=base_in,
                out_of_sample_median=med,
                out_of_sample_lo=pct(ratios, 0.025) if ratios else float('nan'),
                out_of_sample_hi=pct(ratios, 0.975) if ratios else float('nan'),
                optimism=in_mult - med if med == med else float('nan'),
                optimism_share=(in_mult - med) / in_mult if (med == med and in_mult) else float('nan'),
                share_above_one=above_one / usable if usable else float('nan'),
                share_above_one_lo=lo_w, share_above_one_hi=hi_w,
                splits_usable=usable))

    s34 = None
    p34 = os.path.join(results, 's34_size_budget.json')
    if os.path.exists(p34):
        with open(p34) as fh:
            s34 = json.load(fh)

    head = [r for r in out['bands'] if r['quantile'] == 0.95
            and r['band'] in ('1e6-1e7', '1e6.5-1e7')]
    out['headline'] = dict(
        rows=head,
        optimism_max=max(r['optimism_share'] for r in head),
        all_exceed_one_in_most_splits=bool(all(r['share_above_one'] >= 0.95 for r in head)),
        all_intervals_exclude_one=bool(all(r['out_of_sample_lo'] > 1.0 for r in head)))
    if s34 is not None:
        out['s34_reference'] = {k: s34[k] for k in list(s34)[:0]} or dict(
            note='s34 report present; its in-sample factors are reproduced in this '
                 'report under in_sample_multiplier')

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's66_band_crossfit.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'bandcf.dat'), 'w') as fh:
        fh.write('band quantile n_band in_sample oos_median oos_lo oos_hi optimism_share '
                 'share_above_one\n')
        for r in out['bands']:
            fh.write('%s %.2f %d %.4f %.4f %.4f %.4f %.4f %.4f\n'
                     % (r['band'], r['quantile'], r['n_band'], r['in_sample_multiplier'],
                        r['out_of_sample_median'], r['out_of_sample_lo'],
                        r['out_of_sample_hi'], r['optimism_share'], r['share_above_one']))

    print('s66 the size band, priced out of sample (%d architecture half-splits)' % SPLITS)
    for q in QUANTILES:
        print('  hit threshold at the %.0fth percentile of the training half:' % (100 * q))
        for r in out['bands']:
            if r['quantile'] != q:
                continue
            print('    %-10s n = %4d (%3d counts): in sample %.3f-fold, out of sample '
                  '%.3f [%.3f, %.3f]; optimism %.3f (%.1f%%); above one in %.3f of splits'
                  % (r['band'], r['n_band'], r['n_band_keys'], r['in_sample_multiplier'],
                     r['out_of_sample_median'], r['out_of_sample_lo'],
                     r['out_of_sample_hi'], r['optimism'], 100 * r['optimism_share'],
                     r['share_above_one']))
    h = out['headline']
    print('  the two bands the ledger quotes lose at most %.1f%% of their in-sample worth, '
          'and their out-of-sample intervals %s exclude one'
          % (100 * h['optimism_max'], 'all' if h['all_intervals_exclude_one'] else 'do not all'))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
