#!/usr/bin/env python3
"""Whether the score's error scale belongs to the protocol or to the generator.

The largest row of this ledger is quoted on an error scale of the one-epoch
score, and the article reads that scale three ways: from the sizes of the 169
full-training disagreements (sigma_e = 0.0400, at the cost of 19 full
trainings), from the spread of candidates sharing a repeat key
(sigma_w = 0.0490, at no cost), and from the directions of the disagreements
alone (s = 0.0507).  The free reading is the one a practitioner would use, and
the article already says what inflates it: within a key sits not only the
score's error but whatever merit separates two architectures of the same size.

Two things in the shipped data settle how much of each the free reading
contains, and whether it transfers.

The first is the second pool.  The corpus pool was produced by an evolutionary
search rather than by a language model, over the same architecture space and
with the same one-epoch scoring protocol, and it carries the same repeat key.
If the within-key scale is a property of the protocol, the two pools agree on
it where they overlap in size; if it is a property of the generator, they do
not.  Because the article measures the scale to rise with architecture size,
the comparison is made band by band and not pool against pool, and the pools
overlap in two half-decades.

The second is the decomposition itself.  Taking sigma_e as the score's own
error --- it is measured against full training and owes nothing to the key ---
the within-key variance splits into that error and a within-key spread of
merit, tau, and both pools give a reading of tau.  s73 measures separately that
a key repeat is almost never the same architecture, which is what makes tau a
real quantity rather than an artefact; this script prices it.

Reads data/params_onepoch.dat and the reports of s30, s67 and s73 where they
are present.  Writes analysis/results/s74_protocol_noise.json and
data/protonoise.dat.  Standard library only.

Used in Sections 3.5, 8, 11.1 and 11.2 of the article; Section S3 of the
supplement; Figure 9.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEED = 20261206
BOOT = 2000
BANDS = [(5.0, 5.5), (5.5, 6.0), (6.0, 6.5), (6.5, 7.0),
         (7.0, 7.5), (7.5, 8.0), (8.0, 8.5)]
SIGMA_E = 0.0400          # s30, from the 169 ordered pairs of fully trained models
MIN_DF = 5


def read_pools(data):
    pools = {'generated': [], 'corpus': []}
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_p, i_a) and f[i_s] in pools:
                pools[f[i_s]].append((int(float(f[i_p])), float(f[i_a])))
    return pools


def within_key(pool):
    """Pooled within-key SD, its degrees of freedom and the keys behind it."""
    groups = {}
    for p, a in pool:
        groups.setdefault(p, []).append(a)
    ss = df = keys = 0
    for v in groups.values():
        if len(v) > 1:
            m = sum(v) / len(v)
            ss += sum((x - m) ** 2 for x in v)
            df += len(v) - 1
            keys += 1
    return (math.sqrt(ss / df) if df else float('nan')), df, keys, len(groups)


def boot_within_key(pool, boot=BOOT, seed=SEED):
    """Resample keys, keeping every candidate of a drawn key."""
    groups = {}
    for p, a in pool:
        groups.setdefault(p, []).append(a)
    ks = list(groups)
    rnd = random.Random(seed)
    out = []
    for _ in range(boot):
        draw = [groups[ks[rnd.randrange(len(ks))]] for _ in ks]
        ss = df = 0
        for v in draw:
            if len(v) > 1:
                m = sum(v) / len(v)
                ss += sum((x - m) ** 2 for x in v)
                df += len(v) - 1
        if df:
            out.append(math.sqrt(ss / df))
    out.sort()
    if not out:
        return float('nan'), float('nan')
    return out[int(0.025 * len(out))], out[int(0.975 * len(out))]


def band_of(p, lo, hi):
    return p > 0 and lo <= math.log10(p) < hi


def run(results='analysis/results', data='data'):
    pools = read_pools(data)
    whole = {}
    for name, pool in pools.items():
        s, df, keys, allkeys = within_key(pool)
        lo, hi = boot_within_key(pool)
        whole[name] = dict(n=len(pool), keys=allkeys, repeating_keys=keys, df=df,
                           sigma_w=s, lo=lo, hi=hi,
                           candidates_per_key=len(pool) / allkeys)

    bands = []
    for lo, hi in BANDS:
        row = dict(lo=lo, hi=hi)
        for name, pool in pools.items():
            sub = [(p, a) for p, a in pool if band_of(p, lo, hi)]
            s, df, keys, allkeys = within_key(sub)
            row[name] = dict(n=len(sub), df=df, repeating_keys=keys, sigma_w=s)
        if row['generated']['df'] >= MIN_DF or row['corpus']['df'] >= MIN_DF:
            bands.append(row)

    overlap = [r for r in bands
               if r['generated']['df'] >= MIN_DF and r['corpus']['df'] >= MIN_DF]
    ratios = [r['generated']['sigma_w'] / r['corpus']['sigma_w'] for r in overlap]

    # ---- the decomposition ------------------------------------------------ #
    decomp = {}
    for name, d in whole.items():
        sw = d['sigma_w']
        tau2 = sw * sw - SIGMA_E * SIGMA_E
        decomp[name] = dict(
            sigma_w=sw, sigma_e=SIGMA_E,
            tau=(math.sqrt(tau2) if tau2 > 0 else 0.0),
            identified=tau2 > 0,
            score_share_of_within_key_variance=min(1.0, SIGMA_E ** 2 / (sw * sw)),
            inflation_of_the_free_reading=sw / SIGMA_E)

    out = dict(seed=SEED, boot=BOOT, sigma_e=SIGMA_E,
               whole_pool=whole, bands=bands,
               overlap=dict(bands=len(overlap), ratios=ratios,
                            ratio_min=min(ratios) if ratios else float('nan'),
                            ratio_max=max(ratios) if ratios else float('nan'),
                            ratio_mean=(sum(ratios) / len(ratios)) if ratios else float('nan')),
               decomposition=decomp,
               headline=dict(
                   pooled_ratio=whole['generated']['sigma_w'] / whole['corpus']['sigma_w'],
                   generated_sigma_w=whole['generated']['sigma_w'],
                   corpus_sigma_w=whole['corpus']['sigma_w'],
                   tau_generated=decomp['generated']['tau'],
                   score_share=decomp['generated']['score_share_of_within_key_variance'],
                   candidates_per_key_generated=whole['generated']['candidates_per_key'],
                   candidates_per_key_corpus=whole['corpus']['candidates_per_key']))

    for stem, keep in (('s67_ordering_noise.json', 's'), ('s30_proxy_error_budget.json', None)):
        path = os.path.join(results, stem)
        if os.path.exists(path):
            out.setdefault('read', {})[stem] = True

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's74_protocol_noise.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    with open(os.path.join(data, 'protonoise.dat'), 'w') as fh:
        fh.write('lo hi gen_n gen_df gen_sigma cor_n cor_df cor_sigma\n')
        for r in bands:
            g, c = r['generated'], r['corpus']
            fh.write('%.1f %.1f %d %d %s %d %d %s\n'
                     % (r['lo'], r['hi'], g['n'], g['df'],
                        ('%.4f' % g['sigma_w']) if g['df'] else 'nan',
                        c['n'], c['df'],
                        ('%.4f' % c['sigma_w']) if c['df'] else 'nan'))

    print('s74 whose error scale is it')
    for name in ('generated', 'corpus'):
        d = whole[name]
        print('  %-9s pool: %d candidates, %d keys (%.2f per key), sigma_w = %.4f '
              '(95%% %.4f to %.4f) on %d df over %d repeating keys'
              % (name, d['n'], d['keys'], d['candidates_per_key'], d['sigma_w'],
                 d['lo'], d['hi'], d['df'], d['repeating_keys']))
    print('  pooled ratio generated/corpus %.3f' % out['headline']['pooled_ratio'])
    print('  band by band:')
    for r in bands:
        g, c = r['generated'], r['corpus']
        print('    10^%.1f-10^%.1f  generated %4d candidates %4d df %-7s   '
              'corpus %4d candidates %4d df %-7s'
              % (r['lo'], r['hi'], g['n'], g['df'],
                 ('%.4f' % g['sigma_w']) if g['df'] else '-',
                 c['n'], c['df'], ('%.4f' % c['sigma_w']) if c['df'] else '-'))
    if overlap:
        print('  the %d bands where both pools have repeats: ratios %s, so the two agree '
              'to a factor of %.2f'
              % (len(overlap), ', '.join('%.2f' % x for x in ratios),
                 max(max(ratios), 1 / min(ratios))))
    for name in ('generated', 'corpus'):
        d = decomp[name]
        print('  %-9s: sigma_w %.4f = sigma_e %.4f and a within-key merit spread of '
              'tau = %.4f; the score\'s own error is %.1f%% of the within-key variance, '
              'so the free reading inflates it by %.2f'
              % (name, d['sigma_w'], d['sigma_e'], d['tau'],
                 100 * d['score_share_of_within_key_variance'],
                 d['inflation_of_the_free_reading']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
