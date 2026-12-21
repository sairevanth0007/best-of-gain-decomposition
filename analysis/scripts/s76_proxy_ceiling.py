#!/usr/bin/env python3
"""What agreement a cheap score can reach, and why a shortlist cannot measure it.

Section~\\ref{sec:proxy} reports that full training agrees with the one-epoch
score in 63.9% of 169 ordered pairs, 54.1% of the pairs inside one funnel and
51.1% of the pairs separated by less than 0.01, and reads those numbers as the
score's resolution.  A reader is entitled to the other half of that reading:
how much agreement was available.  A score that is merit plus an independent
error of scale sigma orders a pair separated by a merit gap d correctly with
probability Phi(d / (sigma sqrt 2)), so integrating over the pool's own
distribution of gaps gives the agreement the best score of that error scale can
reach --- a ceiling that depends on the pool and on sigma and on nothing else.
It is computed here over the whole pool and inside the bands the loop actually
selects in.

The second half of the script turns the same algebra on the validation itself.
A proxy validated against full training on m models can only be validated if
the models disagree in the proxy by more than the proxy's own error: the
reliability of the proxy over a validation set is 1 - sigma^2 / Var, and a
negative reliability means the set's whole spread is inside the noise.  That is
measurable here, because the article's validation set is 19 models the loop's
own score shortlisted.  The design rule that follows --- how wide a validation
set has to be before an agreement figure means anything --- is the reusable part,
and it is a different constraint from the one s37 prices, which is how many
models are needed rather than how far apart they must lie.

Reads data/params_onepoch.dat, data/proxy_pooled.dat, data/params_full.dat and
the reports of s30, s31, s67 and s74 where they are present.  Writes
analysis/results/s76_proxy_ceiling.json, data/proxyceil.dat and
data/restrict.dat.  Standard library only.

Used in Sections 3.5 and 8 of the article; Sections S3 and S9.1 of the
supplement; Figure S37.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEED = 20261206
PAIR_DRAWS = 400000
SIGMAS = [0.0, 0.0100, 0.0200, 0.0283, 0.0400, 0.0490, 0.0507, 0.0600, 0.0800]
SIGMA_E = 0.0400
TARGETS = (0.70, 0.75, 0.80, 0.90, 0.95)
RELIABILITIES = (0.0, 0.25, 0.5, 0.8, 0.9)
TOP_SHARES = (1.0, 0.50, 0.10, 0.02)
OBSERVED = dict(all_pairs=0.6390532544378699, within_funnel=0.5405405405405406,
                below_001=0.5111111111111111)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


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


def read_table(path):
    with open(path) as fh:
        head = fh.readline().split()
        rows = []
        for line in fh:
            f = line.split()
            if len(f) == len(head):
                rows.append(dict(zip(head, f)))
    return rows


def mean(v):
    return sum(v) / len(v)


def variance(v):
    m = mean(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def gaps_of(merit, draws, seed):
    rnd = random.Random(seed)
    n = len(merit)
    out = []
    for _ in range(draws):
        i, j = rnd.randrange(n), rnd.randrange(n)
        if i != j:
            out.append(abs(merit[i] - merit[j]))
    return out


def agreement(gaps, sigma):
    if sigma <= 0:
        return 1.0
    s = sigma * math.sqrt(2.0)
    return sum(norm_cdf(d / s) for d in gaps) / len(gaps)


def sigma_for(gaps, target):
    lo, hi = 1e-6, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if agreement(gaps, mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run(results='analysis/results', data='data'):
    gen = read_pool(data)
    groups = {}
    for p, a in gen:
        groups.setdefault(p, []).append(a)
    merit = sorted(mean(v) for v in groups.values())          # the key means as merit
    keybest = sorted(max(v) for v in groups.values())

    bands = []
    for share in TOP_SHARES:
        cut = keybest[int(len(keybest) * (1 - share))] if share < 1.0 else -1.0
        sub = [m for m in merit if m >= cut]
        if len(sub) < 3:
            continue
        g = gaps_of(sub, PAIR_DRAWS if share == 1.0 else 200000, SEED + int(100 * share))
        row = dict(share=share, keys=len(sub), cut=cut,
                   mean_gap=mean(g), median_gap=sorted(g)[len(g) // 2],
                   ceiling=[dict(sigma=s, agreement=agreement(g, s)) for s in SIGMAS])
        bands.append((row, g))

    whole_gaps = bands[0][1]
    whole = bands[0][0]
    needed = [dict(target=t, sigma=sigma_for(whole_gaps, t)) for t in TARGETS]

    ceil_e = agreement(whole_gaps, SIGMA_E)
    attained = {k: v / ceil_e for k, v in OBSERVED.items()}
    top_dec = [r for r, _ in bands if r['share'] == 0.10]
    top_two = [r for r, _ in bands if r['share'] == 0.02]
    ceil_dec = ([c['agreement'] for c in top_dec[0]['ceiling'] if abs(c['sigma'] - SIGMA_E) < 1e-9][0]
                if top_dec else float('nan'))
    ceil_two = ([c['agreement'] for c in top_two[0]['ceiling'] if abs(c['sigma'] - SIGMA_E) < 1e-9][0]
                if top_two else float('nan'))

    # ---- the range restriction of the article's own validation set -------- #
    pp = read_table(os.path.join(data, 'proxy_pooled.dat'))
    px = [float(r['proxy']) for r in pp]
    var_px = variance(px)
    full = read_table(os.path.join(data, 'params_full.dat'))
    sd_seed = math.sqrt(mean([float(r['final_sd']) ** 2 for r in full]))
    rel = 1.0 - SIGMA_E ** 2 / var_px
    design = [dict(reliability=r, sd_needed=SIGMA_E / math.sqrt(1 - r),
                   times_the_set_used=(SIGMA_E / math.sqrt(1 - r)) / math.sqrt(var_px))
              for r in RELIABILITIES]
    pool_sd = math.sqrt(variance([a for _, a in gen]))
    sets = [dict(name='the 19 fully trained models', sd=math.sqrt(var_px),
                 reliability=1 - SIGMA_E ** 2 / var_px),
            dict(name='the whole generated pool', sd=pool_sd,
                 reliability=1 - SIGMA_E ** 2 / pool_sd ** 2)]
    for share in (0.10, 0.02):
        sub = merit[int(len(merit) * (1 - share)):]
        sd = math.sqrt(variance(sub))
        sets.append(dict(name='the top %.0f%% of architecture means' % (100 * share),
                         sd=sd, reliability=1 - SIGMA_E ** 2 / sd ** 2, keys=len(sub)))

    out = dict(seed=SEED, pair_draws=PAIR_DRAWS, sigma_e=SIGMA_E,
               merit=dict(keys=len(merit), sd=math.sqrt(variance(merit)),
                          mean_gap=whole['mean_gap'], median_gap=whole['median_gap']),
               ceilings=[r for r, _ in bands],
               sigma_needed=needed,
               observed=OBSERVED, share_of_attainable=attained,
               restriction=dict(
                   validation_sd=math.sqrt(var_px), validation_n=len(px),
                   seed_sd_of_the_criterion=sd_seed,
                   reliability=rel, identified=rel > 0,
                   design=design, sets=sets),
               headline=dict(
                   ceiling_whole_pool=ceil_e,
                   ceiling_top_decile=ceil_dec,
                   ceiling_top_two_percent=ceil_two,
                   observed_all_pairs=OBSERVED['all_pairs'],
                   observed_within_funnel=OBSERVED['within_funnel'],
                   share_of_attainable_all_pairs=attained['all_pairs'],
                   within_funnel_over_top_decile_ceiling=(
                       OBSERVED['within_funnel'] / ceil_dec if ceil_dec == ceil_dec else float('nan')),
                   validation_reliability=rel,
                   validation_sd_over_sigma=math.sqrt(var_px) / SIGMA_E))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's76_proxy_ceiling.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    with open(os.path.join(data, 'proxyceil.dat'), 'w') as fh:
        fh.write('sigma ' + ' '.join('top%g' % (100 * r['share']) for r, _ in bands) + '\n')
        for i, s in enumerate(SIGMAS):
            fh.write('%.4f ' % s + ' '.join('%.4f' % r['ceiling'][i]['agreement']
                                            for r, _ in bands) + '\n')
    with open(os.path.join(data, 'restrict.dat'), 'w') as fh:
        fh.write('set sd reliability\n')
        for s in sets:
            fh.write('%s %.4f %.4f\n' % (s['name'].replace(' ', '_'), s['sd'], s['reliability']))

    print('s76 the agreement a cheap score can reach, and what a shortlist can measure')
    print('  %d architecture keys, merit SD %.4f, mean gap between two of them %.4f'
          % (len(merit), out['merit']['sd'], whole['mean_gap']))
    print('  the ceiling, by the band the pairs are drawn from:')
    hdr = '    %-9s' % 'sigma' + ''.join('%12s' % ('top %g%%' % (100 * r['share']))
                                         for r, _ in bands)
    print(hdr)
    for i, s in enumerate(SIGMAS):
        print('    %-9.4f' % s + ''.join('%12.4f' % r['ceiling'][i]['agreement'] for r, _ in bands))
    print('  at sigma_e = %.4f the whole pool allows %.4f and the top decile %.4f; measured, '
          'full training agrees in %.4f of all pairs (%.1f%% of the attainable) and %.4f inside '
          'one funnel (%.1f%% of the top decile\'s ceiling)'
          % (SIGMA_E, ceil_e, ceil_dec, OBSERVED['all_pairs'], 100 * attained['all_pairs'],
             OBSERVED['within_funnel'], 100 * out['headline']['within_funnel_over_top_decile_ceiling']))
    print('  what a score needs in order to reach a given agreement over the whole pool:')
    for r in needed:
        print('    %.0f%% agreement needs sigma <= %.4f' % (100 * r['target'], r['sigma']))
    print('  the article\'s own validation set: %d models spanning SD %.4f of one-epoch score, '
          'against the score\'s own error scale %.4f, so its reliability is %+.3f'
          % (len(px), math.sqrt(var_px), SIGMA_E, rel))
    print('    (the criterion itself is measured to %.4f over three seeds, so the criterion is '
          'not what limits this)' % sd_seed)
    for s in sets:
        print('    %-40s SD %.4f -> reliability %+.3f' % (s['name'], s['sd'], s['reliability']))
    print('  a validation set has to span:')
    for r in design:
        print('    reliability %.2f needs SD >= %.4f, %.1f times the set used here'
              % (r['reliability'], r['sd_needed'], r['times_the_set_used']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
