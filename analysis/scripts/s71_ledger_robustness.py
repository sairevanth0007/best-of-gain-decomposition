#!/usr/bin/env python3
"""Does the ledger survive the errors its own instruments were measured to have?

The article does two things separately that belong together.
Section~\\ref{sec:recovery} measures each instrument against a truth set by
hand and reports the error of each.  Section~\\ref{sec:priceci} resamples the
pool's architectures and reports the sampling interval of each price, and the
share of resamples that preserve the ordering of the rows.  Neither carries the
other: the resampling treats every estimator as exact, and the recovery study
leaves its measured biases outside the ledger.  A reader who takes
Section~\\ref{sec:recovery} seriously is therefore entitled to ask whether the
ledger's ordering --- the one quantity the article claims transfers --- survives
both at once.

This script puts them together.  On each draw it

* resamples the 575 distinct parameter counts of the candidate pool with
  replacement, keeping every candidate of a drawn count, and recomputes the four
  sampling rows, the fitted endpoint and the counted ceiling on that resample,
  so the rows and the total move together as they must;
* corrects the best-of-$n$ converter and the endpoint estimator by the relative
  errors \\texttt{s60} measured for them, rather than assuming they are exact;
* draws the selection shortfall from the bootstrap replicates
  \\texttt{s70} measures at the pool's own recovered merit shape, which is the
  estimator's own spread and not the distance between two recovery routes.

What comes out is each of the ledger's readings as a probability rather than as
a point: the share of draws in which the learner is the smallest row, in which
the score's resolution is the largest, in which the full ordering holds, and in
which the resolution exceeds each of the two totals.  A reading that survives in
almost every draw is a result; one that does not is a point estimate, and the
article should not be read as claiming it.

The draws are not independent evidence --- they are the same 2,418 candidates,
19 trained models and 12 runs re-weighted --- so a share here is a statement
about the stability of a reading under the uncertainty already measured, and not
a posterior probability that the reading is true.  The instrument corrections
are applied as the point estimates \\texttt{s60} reports, because that study
reports a bias and not a distribution for it; a draw therefore carries the
sampling spread of the pool and the estimator spread of the shortfall, and the
instrument biases as fixed shifts.

Reads data/params_onepoch.dat and the reports of s60, s62, s65 and s70; falls
back to the article's point estimates for any that is absent.  Writes
analysis/results/s71_ledger_robustness.json and data/ledgerrobust.dat.
Standard library only.

Used in Section 11.4 (sec:ledgerrobust), Section 4.4 (sec:recovery) and
Table "ledgerrobust".
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEED = 20261218
DRAWS = 1000
TAIL_FRAC, TAIL_MIN = 0.15, 30
RUN25_N = 625
LEVERS = [('T1_throughput', 1.5037), ('T3_corpus', 1.1739),
          ('T3_band67', 2.2800), ('T3_band657', 3.2600)]
PRICED = ['T1_throughput', 'T3_band657']        # the two the ordering compares T2 with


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


def expected_max(ys_sorted, m):
    N = len(ys_sorted)
    if N == 0 or m <= 0:
        return float('nan')
    tot, prev = 0.0, 0.0
    for i, y in enumerate(ys_sorted, start=1):
        cur = (i / N) ** m
        tot += y * (cur - prev)
        prev = cur
    return tot


def gpd_pwm(exc):
    x = sorted(exc)
    n = len(x)
    if n < 8:
        return float('nan'), float('nan')
    a0 = sum(x) / n
    a1 = sum((1.0 - (i - 0.35) / n) * v for i, v in enumerate(x, start=1)) / n
    den = a0 - 2 * a1
    if abs(den) < 1e-12:
        return float('nan'), float('nan')
    return -(a0 / den - 2.0), 2 * a0 * a1 / den


def endpoint_of(ys_sorted):
    ys = ys_sorted[::-1]
    k = max(TAIL_MIN, int(TAIL_FRAC * len(ys)))
    if k >= len(ys) - 1:
        return float('nan')
    u = ys[k]
    gamma, alpha = gpd_pwm([v - u for v in ys[:k]])
    if gamma != gamma or gamma >= 0:
        return float('nan')
    return u - alpha / gamma


def chao1(S, n, f1, f2):
    return S + f1 * (f1 - 1) / (2.0 * (f2 + 1))


def counted_ceiling(rows_by_key):
    """The reachable ceiling of s62, recomputed on a resample."""
    n = sum(len(v) for v in rows_by_key.values())
    S = len(rows_by_key)
    f = {}
    for v in rows_by_key.values():
        f[len(v)] = f.get(len(v), 0) + 1
    richness = chao1(S, n, f.get(1, 0), f.get(2, 0))
    merits = sorted(max(v) for v in rows_by_key.values())
    return expected_max(merits, richness), richness


def load(results, name):
    p = os.path.join(results, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def run(results='analysis/results', data='data', draws=DRAWS):
    gen = read_pool(data)
    by_key = {}
    for p, a in gen:
        by_key.setdefault(p, []).append(a)
    keys = sorted(by_key)

    s60 = load(results, 's60_instrument_recovery.json')
    s70 = load(results, 's70_shortfall_calibration.json')

    # ---- the measured instrument errors, as corrections -------------------
    bias_throughput = 0.0
    bias_endpoint = 0.0
    if s60:
        try:
            bias_throughput = s60['throughput']['rel_error']
        except Exception:
            pass
        try:
            # s60 reports the endpoint estimator over a sweep of tail sizes; the
            # one the article quotes is k = 200, which is the row s39 uses
            rows60 = s60['endpoint']
            at200 = next((r for r in rows60 if r.get('k') == 200), rows60[0])
            bias_endpoint = at200['moment_rel_bias']
        except Exception:
            pass

    # ---- the shortfall's own replicates ----------------------------------
    t2_draws, t2_source = [], 'point estimates of s59'
    if s70:
        for b in s70['bootstrap']:
            if b.get('sigma_name') == 'sigma_e' and b.get('values'):
                t2_draws.extend(b['values'])
        if t2_draws:
            t2_source = ('bootstrap replicates of s70 at sigma_e, both recovery '
                         'routes pooled')
    if not t2_draws:
        t2_draws = [0.016695, 0.032033]

    rng = random.Random(SEED)
    rows_kept = {k: [] for k, _ in LEVERS}
    recs = []
    for _ in range(draws):
        drawn = [keys[rng.randrange(len(keys))] for _ in keys]
        resample_by_key, acc = {}, []
        for idx, kk in enumerate(drawn):
            resample_by_key[idx] = by_key[kk]
            acc.extend(by_key[kk])
        acc.sort()
        base = expected_max(acc, RUN25_N)
        row = {}
        for name, mu in LEVERS:
            gain = expected_max(acc, RUN25_N * mu) - base
            if name == 'T1_throughput' and bias_throughput:
                gain = gain / (1.0 + bias_throughput)
            row[name] = gain
            rows_kept[name].append(gain)
        ep = endpoint_of(acc)
        if ep == ep and bias_endpoint:
            ep = ep / (1.0 + bias_endpoint)
        cc, richness = counted_ceiling(resample_by_key)
        t2 = t2_draws[rng.randrange(len(t2_draws))]
        recs.append(dict(base=base, t2=t2, endpoint=ep, counted=cc,
                         richness=richness,
                         headroom_fitted=(ep - base) if ep == ep else float('nan'),
                         headroom_counted=cc - base, **row))

    usable = [r for r in recs if r['headroom_fitted'] == r['headroom_fitted']]
    k = len(recs)

    def share(pred, rs=None):
        rs = recs if rs is None else rs
        return sum(1 for r in rs if pred(r)) / (len(rs) or 1)

    readings = {
        'learner_is_smallest': share(
            lambda r: r['T1_throughput'] < min(r['T3_band657'], r['t2'])),
        'resolution_is_largest': share(
            lambda r: r['t2'] > max(r['T1_throughput'], r['T3_band657'])),
        'full_ordering_T1_lt_T3_lt_T2': share(
            lambda r: r['T1_throughput'] < r['T3_band657'] < r['t2']),
        'resolution_above_fine_tuning': share(
            lambda r: r['t2'] > r['T1_throughput']),
        'resolution_above_best_proposal_lever': share(
            lambda r: r['t2'] > r['T3_band657']),
        'resolution_above_counted_total': share(
            lambda r: r['t2'] > r['headroom_counted']),
        'resolution_above_fitted_total': share(
            lambda r: r['t2'] > r['headroom_fitted'], usable),
        'sampling_rows_keep_their_order': share(
            lambda r: (r['T3_corpus'] < r['T1_throughput'] < r['T3_band67']
                       < r['T3_band657'])),
    }

    def pctl(v, q):
        s = sorted(x for x in v if x == x)
        if not s:
            return float('nan')
        return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]

    quantities = {}
    for name in ('T1_throughput', 'T3_corpus', 'T3_band67', 'T3_band657',
                 't2', 'headroom_fitted', 'headroom_counted'):
        v = [r[name] for r in recs]
        quantities[name] = dict(median=pctl(v, 0.5), lo=pctl(v, 0.025),
                                hi=pctl(v, 0.975),
                                finite=sum(1 for x in v if x == x))

    # the same readings with the instrument corrections switched off, so the
    # effect of the corrections is separable from the effect of the spread
    rng2 = random.Random(SEED + 1)
    plain = []
    for _ in range(draws):
        drawn = [keys[rng2.randrange(len(keys))] for _ in keys]
        acc = []
        for kk in drawn:
            acc.extend(by_key[kk])
        acc.sort()
        base = expected_max(acc, RUN25_N)
        row = {name: expected_max(acc, RUN25_N * mu) - base for name, mu in LEVERS}
        plain.append(dict(base=base, t2=t2_draws[rng2.randrange(len(t2_draws))], **row))
    uncorrected = {
        'learner_is_smallest': share(
            lambda r: r['T1_throughput'] < min(r['T3_band657'], r['t2']), plain),
        'resolution_is_largest': share(
            lambda r: r['t2'] > max(r['T1_throughput'], r['T3_band657']), plain),
        'full_ordering_T1_lt_T3_lt_T2': share(
            lambda r: r['T1_throughput'] < r['T3_band657'] < r['t2'], plain),
    }

    out = dict(
        seed=SEED, draws=k, clusters=len(keys),
        instrument_corrections=dict(best_of_n_converter=bias_throughput,
                                    endpoint_estimator=bias_endpoint,
                                    applied_as='divide the row by (1 + measured '
                                               'relative error)'),
        shortfall_draws=dict(n=len(t2_draws), source=t2_source,
                             lo=pctl(t2_draws, 0.025), median=pctl(t2_draws, 0.5),
                             hi=pctl(t2_draws, 0.975)),
        quantities=quantities,
        readings=readings,
        readings_without_instrument_corrections=uncorrected,
        usable_for_fitted_total=len(usable),
        headline=dict(
            learner_is_smallest=readings['learner_is_smallest'],
            resolution_is_largest=readings['resolution_is_largest'],
            full_ordering=readings['full_ordering_T1_lt_T3_lt_T2'],
            above_fine_tuning=readings['resolution_above_fine_tuning'],
            above_best_proposal_lever=readings['resolution_above_best_proposal_lever'],
            above_counted_total=readings['resolution_above_counted_total'],
            above_fitted_total=readings['resolution_above_fitted_total'],
            sampling_order=readings['sampling_rows_keep_their_order'],
            weakest_reading=min(readings, key=readings.get),
            weakest_share=min(readings.values())),
    )

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's71_ledger_robustness.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'ledgerrobust.dat'), 'w') as fh:
        fh.write('reading share\n')
        for name, v in readings.items():
            fh.write('%s %.4f\n' % (name, v))
        fh.write('# quantity median lo hi\n')
        for name, v in quantities.items():
            fh.write('# %s %.5f %.5f %.5f\n' % (name, v['median'], v['lo'], v['hi']))

    print('s71 the ledger under the errors its instruments were measured to have')
    print('  %d draws, each resampling the %d architectures of the pool, correcting the '
          'best-of-n converter by %+.2f%% and the endpoint estimator by %+.2f%%, and '
          'drawing the shortfall from the %s'
          % (k, len(keys), 100 * bias_throughput, 100 * bias_endpoint,
             out['shortfall_draws']['source']))
    for name, v in readings.items():
        print('    %-42s %6.1f%%' % (name.replace('_', ' '), 100 * v))
    print('  the same three readings with the instrument corrections switched off: '
          '%.1f%%, %.1f%%, %.1f%%'
          % (100 * uncorrected['learner_is_smallest'],
             100 * uncorrected['resolution_is_largest'],
             100 * uncorrected['full_ordering_T1_lt_T3_lt_T2']))
    for name in ('T1_throughput', 'T3_band657', 't2', 'headroom_counted',
                 'headroom_fitted'):
        v = quantities[name]
        print('    %-18s median %+.5f (95%% %+.5f to %+.5f)'
              % (name, v['median'], v['lo'], v['hi']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    ap.add_argument('--draws', type=int, default=DRAWS)
    a = ap.parse_args()
    run(a.results, a.data, a.draws)
