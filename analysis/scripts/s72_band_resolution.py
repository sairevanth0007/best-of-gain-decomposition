#!/usr/bin/env python3
"""The band the ledger prices is the band the score resolves worst in.

Section~\\ref{sec:sizebudget} prices the generator's size prior by counting how
often each half-decade of parameter count produces a top-of-pool candidate, and
the ledger carries the best of those bands as its largest proposal lever.
Section~\\ref{sec:identt2} prices the selection score's resolution over the
whole pool, at one error scale.  Both rows are therefore quoted as if the other
were fixed, and Table~\\ref{tab:ledger} says only that the rows may not be
added.  This script asks the sharper question the shipped pool can answer: does
restricting generation to a band change the score's resolution inside it?

It does, and in the direction that costs part of the lever back.  The error
scale readable from the spread of the score within a repeat key rises with
architecture size across the pool, and the band the ledger prices is near its
maximum, so a loop that takes the lever is selecting with a blunter instrument
than the pool-wide figure implies.  Three readings are reported for every band
and for the two bands the ledger prices, each of them model-light:

* the within-key spread of the one-epoch score, which Section~\\ref{sec:recovery}
  establishes is an upper bound on the error scale because candidates of equal
  parameter count are not replicates --- the same upper bound in every band, so
  the comparison between bands is of like with like;
* the share of the band's own candidate pairs the score cannot separate, which
  is the comparison a loop actually makes when it picks a cycle's winner; and
* the score gap two architectures need before such a score orders them correctly
  three times in four, in the form Section~\\ref{sec:errbudget} states it, so
  the band's resolution is quoted in the unit the loop selects in.

Nothing here re-prices $\\Lambda$ at the band's error scale.  The convolved fit
behind $\\Lambda$ stops describing the pool above $\\sigma = 0.0415$
(Section~\\ref{sec:identt2}) and the band's within-key spread is above that,
so plugging it into the shortfall curve would read a number off a model outside
its own identified range.  What the band's quantities support is the
*interaction* --- that the proposal row and the resolution row move together ---
and the size of it in the units above, not a second value of $\\Lambda$.

The practical reading is a caution a reader can apply without this pipeline: a
selection rule that concentrates a generator where its hit rate is highest
should be checked for whether the cheap score is equally sharp there, because a
size, length or complexity band that raises the yield can raise the noise of the
score with it.

Reads data/params_onepoch.dat and, where they are present, the reports of s23
(the within-key spread), s34 (the band multipliers) and s67 (the ordering
scale).  Writes analysis/results/s72_band_resolution.json and
data/bandres.dat.  Standard library only.

Used in Section 9.2 (sec:sizebudget), Section 11.2 (sec:allocation),
Table "bandres" and Figure "fig_bandres".
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf, norm_ppf, spearman              # noqa: E402

SEED = 20261216
BOOT = 1500
# the half-decades of parameter count the article bands the pool into
HALF_DECADES = [(4.5, 5.0), (5.0, 5.5), (5.5, 6.0), (6.0, 6.5), (6.5, 7.0),
                (7.0, 7.5)]
# the two unions the ledger prices, and the generator's own modal band
UNIONS = [((6.0, 7.0), 'the ledger\'s 1e6-1e7'),
          ((6.5, 7.0), 'the ledger\'s 1e6.5-1e7'),
          ((5.5, 6.0), 'the generator\'s modal band')]
MIN_KEYS = 12            # keys with a repeat needed before a band is reported
TARGETS = [0.75, 0.90]
TOP_SHARE = 0.10         # the slice a cycle's winner is chosen from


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


def within_key_spread(rows):
    """One-way random-effects decomposition on the repeat key.

    Returns the within-key SD, the between-key SD, the ICC and the bookkeeping
    the estimate rests on.  This is the estimator of s23, applied to a subset.
    """
    by = {}
    for p, a in rows:
        by.setdefault(p, []).append(a)
    groups = [v for v in by.values() if len(v) >= 2]
    n_rep = sum(len(v) for v in groups)
    G = len(groups)
    if G < 2 or n_rep - G < 2:
        return None
    grand = sum(sum(v) for v in groups) / n_rep
    ssw = sum((x - sum(v) / len(v)) ** 2 for v in groups for x in v)
    ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in groups)
    msw = ssw / (n_rep - G)
    msb = ssb / (G - 1)
    n0 = (n_rep - sum(len(v) ** 2 for v in groups) / n_rep) / (G - 1)
    vb = max((msb - msw) / n0, 0.0)
    sw, sb = math.sqrt(msw), math.sqrt(vb)
    tot = math.sqrt(msw + vb)
    return dict(keys_repeated=G, rows_in_repeated=n_rep, n0=n0,
                sigma_within=sw, sigma_between=sb, sigma_total=tot,
                icc=(vb / (vb + msw)) if msw + vb > 0 else float('nan'))


def pair_profile(rows, s):
    """What the score's comparisons look like inside one set of candidates.

    Every unordered pair of candidates of *different* architectures, since a
    pair of candidates of one architecture is a comparison of a merit with
    itself.  The gap distribution and, under the ordering model of
    Section~\\ref{sec:errbudget}, the agreement such a score would reach on the
    band's own pairs.
    """
    gaps = []
    for i in range(len(rows)):
        pi, ai = rows[i]
        for j in range(i + 1, len(rows)):
            pj, aj = rows[j]
            if pi == pj:
                continue
            gaps.append(abs(ai - aj))
    if not gaps:
        return None
    gaps.sort()
    k = len(gaps)
    unsep = sum(1 for g in gaps if g < s) / k
    agree = sum(norm_cdf(g / s) for g in gaps) / k
    return dict(pairs=k, median_gap=gaps[k // 2],
                share_below_scale=unsep, expected_agreement=agree,
                share_below_001=sum(1 for g in gaps if g < 0.01) / k)


def band_rows(gen, lo, hi):
    return [(p, a) for p, a in gen
            if p > 0 and lo <= math.log10(p) < hi]


def boot_ratio(gen, band, boot=BOOT, seed=SEED):
    """An interval for (band scale) / (pool scale), resampling architectures.

    The candidates of one architecture move together, so the resample draws
    keys and keeps every candidate of a drawn key, on both sides of the ratio
    at once, which is what makes the ratio's interval the right one.
    """
    by = {}
    for p, a in gen:
        by.setdefault(p, []).append(a)
    keys = sorted(by)
    in_band = set(p for p, _ in band)
    rng = random.Random(seed)
    out = []
    for _ in range(boot):
        drawn = [keys[rng.randrange(len(keys))] for _ in keys]
        pool_rows, band_sel = [], []
        for idx, kk in enumerate(drawn):
            # a drawn key is a fresh architecture of the same size, so its
            # candidates keep their key only within this resample
            for a in by[kk]:
                pool_rows.append((idx, a))
                if kk in in_band:
                    band_sel.append((idx, a))
        wp = within_key_spread(pool_rows)
        wb = within_key_spread(band_sel)
        if wp and wb and wp['sigma_within'] > 0:
            out.append(wb['sigma_within'] / wp['sigma_within'])
    out.sort()
    if not out:
        return None
    return dict(draws=len(out), lo=out[int(0.025 * len(out))],
                median=out[len(out) // 2],
                hi=out[min(len(out) - 1, int(0.975 * len(out)))],
                share_above_one=sum(1 for v in out if v > 1.0) / len(out))


def run(results='analysis/results', data='data'):
    gen = read_pool(data)
    pool_w = within_key_spread(gen)
    s_pool = pool_w['sigma_within']
    pool_pairs = pair_profile(gen, s_pool)

    # the slice a cycle's winner is actually chosen from
    acc = sorted((a for _, a in gen), reverse=True)
    cut = acc[int(TOP_SHARE * len(acc))]
    top = [(p, a) for p, a in gen if a >= cut]
    top_pairs = pair_profile(top, s_pool)

    # ---- the half-decades ---------------------------------------------------
    rows = []
    for lo, hi in HALF_DECADES:
        rr = band_rows(gen, lo, hi)
        w = within_key_spread(rr)
        if not w or w['keys_repeated'] < MIN_KEYS:
            continue
        pr = pair_profile(rr, w['sigma_within'])
        rows.append(dict(lo=lo, hi=hi, n=len(rr), keys=len(set(p for p, _ in rr)),
                         **{k: v for k, v in w.items()},
                         pairs=pr, ratio_to_pool=w['sigma_within'] / s_pool,
                         gap_for={str(t): norm_ppf(t) * w['sigma_within']
                                  for t in TARGETS}))
    # does the scale rise with size across the half-decades?
    mids = [0.5 * (r['lo'] + r['hi']) for r in rows]
    scales = [r['sigma_within'] for r in rows]
    rho = spearman(mids, scales)

    # ---- the unions the ledger prices --------------------------------------
    unions = []
    for (lo, hi), label in UNIONS:
        rr = band_rows(gen, lo, hi)
        w = within_key_spread(rr)
        if not w:
            continue
        pr = pair_profile(rr, w['sigma_within'])
        unions.append(dict(label=label, lo=lo, hi=hi, n=len(rr),
                           keys=len(set(p for p, _ in rr)),
                           **{k: v for k, v in w.items()},
                           pairs=pr, ratio_to_pool=w['sigma_within'] / s_pool,
                           gap_for={str(t): norm_ppf(t) * w['sigma_within']
                                    for t in TARGETS},
                           gap_inflation={str(t): w['sigma_within'] / s_pool
                                          for t in TARGETS},
                           bootstrap=boot_ratio(gen, rr)))

    # ---- what the article's other reports say, so the rows line up ---------
    prior = {}
    for name, key in (('s23_score_noise.json', 's23'), ('s34_size_budget.json', 's34'),
                      ('s67_ordering_noise.json', 's67')):
        p = os.path.join(results, name)
        if os.path.exists(p):
            with open(p) as fh:
                prior[key] = json.load(fh)
    mult = {}
    if 's34' in prior:
        for cand in ('headline', 'band_gain', 'bands'):
            blk = prior['s34'].get(cand)
            if isinstance(blk, dict):
                for k, v in blk.items():
                    if isinstance(v, (int, float)) and 'factor' in k:
                        mult[k] = v
    ledger_band = next((u for u in unions if u['label'].endswith('1e6.5-1e7')), None)

    out = dict(
        seed=SEED, boot=BOOT, min_keys=MIN_KEYS,
        pool=dict(n=len(gen), **pool_w, pairs=pool_pairs,
                  gap_for={str(t): norm_ppf(t) * s_pool for t in TARGETS},
                  top_slice=dict(share=TOP_SHARE, cut=cut, n=len(top),
                                 pairs=top_pairs)),
        half_decades=rows,
        scale_rises_with_size=dict(rho=rho, n_bands=len(rows),
                                   lowest=min(scales), highest=max(scales),
                                   argmax=0.5 * (rows[scales.index(max(scales))]['lo']
                                                 + rows[scales.index(max(scales))]['hi'])),
        priced_bands=unions,
        s34_multipliers=mult,
        continuity=dict(
            s23_pool_sigma_within=(prior['s23']['components']['generated']['sigma_within']
                                   if 's23' in prior else None),
            s67_ordering_scale=(prior['s67']['headline'].get('sigma_order')
                                if 's67' in prior else None),
            s67_gap_75=(prior['s67']['headline'].get('gap_75') if 's67' in prior else None)),
    )
    if ledger_band:
        out['headline'] = dict(
            pool_scale=s_pool, band_scale=ledger_band['sigma_within'],
            ratio=ledger_band['ratio_to_pool'],
            ratio_lo=ledger_band['bootstrap']['lo'] if ledger_band['bootstrap'] else None,
            ratio_hi=ledger_band['bootstrap']['hi'] if ledger_band['bootstrap'] else None,
            ratio_above_one_share=(ledger_band['bootstrap']['share_above_one']
                                   if ledger_band['bootstrap'] else None),
            gap_75_pool=norm_ppf(0.75) * s_pool,
            gap_75_band=ledger_band['gap_for']['0.75'],
            unseparated_pool=pool_pairs['share_below_scale'],
            unseparated_band=ledger_band['pairs']['share_below_scale'],
            agreement_pool=pool_pairs['expected_agreement'],
            agreement_band=ledger_band['pairs']['expected_agreement'],
            rho_scale_with_size=rho,
            scale_lowest=min(scales), scale_highest=max(scales))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's72_band_resolution.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'bandres.dat'), 'w') as fh:
        fh.write('band n keys sigma_within ratio icc median_gap unseparated '
                 'agreement gap75\n')
        for r in rows:
            fh.write('%.1f-%.1f %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n'
                     % (r['lo'], r['hi'], r['n'], r['keys'], r['sigma_within'],
                        r['ratio_to_pool'], r['icc'], r['pairs']['median_gap'],
                        r['pairs']['share_below_scale'],
                        r['pairs']['expected_agreement'], r['gap_for']['0.75']))
        fh.write('pool %d %d %.4f 1.0000 %.4f %.4f %.4f %.4f %.4f\n'
                 % (len(gen), len(set(p for p, _ in gen)), s_pool, pool_w['icc'],
                    pool_pairs['median_gap'], pool_pairs['share_below_scale'],
                    pool_pairs['expected_agreement'], norm_ppf(0.75) * s_pool))

    print('s72 the resolution of the score inside the band the ledger prices')
    print('  pool: within-key scale %.4f, %.1f%% of cross-architecture pairs below it, '
          'expected ordering agreement %.3f, gap needed for 0.75 agreement %.4f'
          % (s_pool, 100 * pool_pairs['share_below_scale'],
             pool_pairs['expected_agreement'], norm_ppf(0.75) * s_pool))
    print('  the within-key scale over the half-decades (rho with size %+.3f):' % rho)
    for r in rows:
        print('    1e%.1f-1e%.1f  n %4d, %3d keys (%3d repeated): scale %.4f (%.2f of the '
              'pool\'s), unseparated %.1f%%, gap for 0.75 %.4f'
              % (r['lo'], r['hi'], r['n'], r['keys'], r['keys_repeated'],
                 r['sigma_within'], r['ratio_to_pool'],
                 100 * r['pairs']['share_below_scale'], r['gap_for']['0.75']))
    for u in unions:
        b = u['bootstrap']
        print('  %-32s scale %.4f, %.2f of the pool\'s%s; unseparated %.1f%% against the '
              'pool\'s %.1f%%; gap for 0.75 %.4f against %.4f'
              % (u['label'], u['sigma_within'], u['ratio_to_pool'],
                 (' (95%% %.2f to %.2f, above one in %.1f%% of architecture resamples)'
                  % (b['lo'], b['hi'], 100 * b['share_above_one'])) if b else '',
                 100 * u['pairs']['share_below_scale'],
                 100 * pool_pairs['share_below_scale'],
                 u['gap_for']['0.75'], norm_ppf(0.75) * s_pool))
    print('  so the proposal row and the resolution row are not independent: the band '
          'that multiplies the hit rate also blunts the instrument the loop selects with')
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
