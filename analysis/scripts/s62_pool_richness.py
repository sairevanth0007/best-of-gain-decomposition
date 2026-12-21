#!/usr/bin/env python3
"""Term 4 by counting architectures rather than by extrapolating a tail.

Section~\\ref{sec:ceiling} locates the ceiling by fitting a generalised Pareto
distribution to the upper tail of the candidate pool.  That route extrapolates:
it reads an endpoint off the shape of the largest scores and therefore asserts
something about accuracies no candidate has reached.  This script takes the
other route open to a pool that carries a repeat key, and it extrapolates
nothing about accuracy at all.

A generator that writes the same architecture twice is sampling from a
distribution over architectures with finite support reachable at a finite
budget, and the frequency spectrum of its repeat key says how much of that
support has been seen.  Three quantities follow from the spectrum alone and need
no model of merit.  The Good--Turing coverage, one minus the share of candidates
that are the only one of their key, is the probability that the next candidate
is an architecture already in the pool.  The bias-corrected Chao1 estimator
bounds the number of distinct architectures the generator reaches from below.
And the accumulation curve extrapolated from the spectrum says how many further
candidates buy how many further architectures.

Those three turn into a ceiling once each architecture is given the merit the
pool already recorded for it: the expected maximum over the whole reachable set.
That number is a ceiling of the same kind as the tail fit's endpoint, but it is
reached by counting rather than by extrapolating, and here it is the lower and
the tighter of the two.  It also answers a question the tail fit cannot: how
many candidates a loop would have to generate to collect the ceiling, which is
the quantity a practitioner deciding whether to keep sampling actually needs.

The script then turns the same split-by-architecture on the tail fit itself.  An
endpoint is a claim that no further architecture scores above it, so it can be
tested the way any out-of-sample claim is tested: fit it on half the
architectures and ask whether the other half's best candidate passes it.  That
test is run over many splits, and the fit is also repeated with the single best
architecture of the pool withheld.  Both are reported whatever they return,
because the point of the exercise is to say which of the two routes to Term 4 a
reader should lean on.

Finally the tail fit is repeated inside four contiguous half-decade size bands,
which asks the question the in-band/out-of-band contrast of
Section~\\ref{sec:ceiling} leaves open in one direction only: whether the
endpoint rises monotonically with architecture size.  The point estimates and
the share of architecture resamples that preserve the ordering are both
reported, since the second is what decides whether the ladder is a result.

Reads data/params_onepoch.dat (shipped with the article) and, where it is
present, the report of s39 for the comparison.  Writes
analysis/results/s62_pool_richness.json, data/richness.dat and
data/endpointoos.dat.  Standard library only.

Used in Sections 4.2 and 10 of the article; Sections S3 and S14 of the
supplement; Figure S31.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson, norm_ppf                       # noqa: E402

SEED = 20261205
BOOT = 1500
SPLITS = 2000
TAIL_FRAC = 0.15             # share of a pool's values taken as its tail
TAIL_MIN = 30                # but never fewer than this many
BANDS = [(5.0, 5.5), (5.5, 6.0), (6.0, 6.5), (6.5, 7.0)]
BUDGETS = [625, 1250, 2418, 4836, 12090, 24180, 120900]
CYCLE_N, RUN25_N, RUN50_N = 25, 625, 1250


# --------------------------------------------------------------------------- #
# the pool                                                                    #
# --------------------------------------------------------------------------- #
def read_pool(data):
    """(generated, corpus) as lists of (parameter count, one-epoch accuracy)."""
    gen, cor = [], []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) <= max(i_s, i_p, i_a):
                continue
            rec = (int(float(f[i_p])), float(f[i_a]))
            (gen if f[i_s] == 'generated' else cor).append(rec)
    return gen, cor


def spectrum(keys):
    """Frequency spectrum: how many keys appear exactly once, twice, ..."""
    cnt = {}
    for k in keys:
        cnt[k] = cnt.get(k, 0) + 1
    f = {}
    for v in cnt.values():
        f[v] = f.get(v, 0) + 1
    return cnt, f


# --------------------------------------------------------------------------- #
# richness                                                                    #
# --------------------------------------------------------------------------- #
def good_turing_coverage(n, f1):
    c = 1.0 - f1 / n
    # Good's own variance for the coverage estimator, to first order
    se = math.sqrt(max(0.0, f1 * (n - f1)) / n ** 3)
    return c, se


def chao1(S, n, f1, f2):
    """Bias-corrected Chao1 with its variance and a log-normal interval.

    Bias-corrected rather than classical because f2 can be small, and the
    classical form divides by it.
    """
    extra = f1 * (f1 - 1) / (2.0 * (f2 + 1))
    est = S + extra
    var = (f1 * (f1 - 1) / (2.0 * (f2 + 1))
           + f1 * (2 * f1 - 1) ** 2 / (4.0 * (f2 + 1) ** 2)
           + f1 ** 2 * f2 * (f1 - 1) ** 2 / (4.0 * (f2 + 1) ** 4))
    if extra > 0 and var > 0:
        t = math.sqrt(math.log1p(var / extra ** 2))
        lo = S + extra / math.exp(1.959963985 * t)
        hi = S + extra * math.exp(1.959963985 * t)
    else:
        lo = hi = est
    return est, math.sqrt(max(var, 0.0)), lo, hi


def ace(cnt, n, f, rare_cut=10):
    """Abundance-based coverage estimator, as a second opinion on Chao1."""
    S_rare = sum(1 for v in cnt.values() if v <= rare_cut)
    S_abund = sum(1 for v in cnt.values() if v > rare_cut)
    n_rare = sum(v for v in cnt.values() if v <= rare_cut)
    f1 = f.get(1, 0)
    if n_rare == 0 or n_rare == f1:
        return float('nan')
    C = 1.0 - f1 / n_rare
    num = sum(i * (i - 1) * f.get(i, 0) for i in range(1, rare_cut + 1))
    g2 = max(0.0, S_rare / C * num / (n_rare * (n_rare - 1)) - 1.0)
    return S_abund + S_rare / C + f1 / C * g2


def rarefaction(cnt, n, S, m):
    """Expected distinct keys in a subsample of m of the n observed candidates.

    Interpolation rather than a model: at m = n it returns S exactly, so the
    curve below the pool's size and the extrapolation above it join without a
    step.  It treats the m as a random subsample of the n, which a run is only
    approximately, since repeats cluster inside a run; clustering can only
    lower the count, so this reading is the conservative one for a lever that
    is paid for by repeats.
    """
    if m >= n:
        return float(S)
    lg = math.lgamma

    def logC(a, b):
        if b < 0 or b > a:
            return float('-inf')
        return lg(a + 1) - lg(b + 1) - lg(a - b + 1)

    den = logC(n, m)
    tot = 0.0
    for x in cnt.values():
        if n - x >= m:
            tot += math.exp(logC(n - x, m) - den)
    return S - tot


def accumulation(n, S, f1, f2, extra_draws):
    """Expected distinct keys after ``extra_draws`` further candidates.

    Shen--Chao--Lin extrapolation: the undiscovered richness is approached at a
    rate set by the singletons, so the curve is determined by the spectrum.
    """
    f0 = f1 * (f1 - 1) / (2.0 * (f2 + 1))
    if f0 <= 0 or f1 <= 0:
        return float(S)
    return S + f0 * (1.0 - (1.0 - f1 / (n * f0 + f1)) ** extra_draws)


# --------------------------------------------------------------------------- #
# order statistics                                                            #
# --------------------------------------------------------------------------- #
def expected_max(values, m):
    """Exact expectation of the maximum of ``m`` draws from a finite list."""
    ys = sorted(values)
    N = len(ys)
    if N == 0 or m <= 0:
        return float('nan')
    tot, prev = 0.0, 0.0
    for i, y in enumerate(ys, start=1):
        cur = (i / N) ** m
        tot += y * (cur - prev)
        prev = cur
    return tot


def per_architecture(pool, mode, rng):
    """One merit per distinct key: the best, a random one, or the mean."""
    by = {}
    for p, a in pool:
        by.setdefault(p, []).append(a)
    if mode == 'best':
        return [max(v) for v in by.values()]
    if mode == 'random':
        return [v[rng.randrange(len(v))] for v in by.values()]
    return [sum(v) / len(v) for v in by.values()]


# --------------------------------------------------------------------------- #
# the tail fit, repeated here so the script stands alone                       #
# --------------------------------------------------------------------------- #
def gpd_pwm(exc):
    """Probability-weighted-moment fit of a generalised Pareto distribution."""
    x = sorted(exc)
    n = len(x)
    if n < 8:
        return float('nan'), float('nan')
    a0 = sum(x) / n
    a1 = sum((1.0 - (i - 0.35) / n) * v for i, v in enumerate(x, start=1)) / n
    den = a0 - 2 * a1
    if abs(den) < 1e-12:
        return float('nan'), float('nan')
    k = a0 / den - 2.0
    return -k, 2 * a0 * a1 / den


def endpoint_of(values, frac=TAIL_FRAC, kmin=TAIL_MIN):
    ys = sorted(values, reverse=True)
    k = max(kmin, int(frac * len(ys)))
    if k >= len(ys) - 1:
        return float('nan')
    u = ys[k]
    gamma, alpha = gpd_pwm([v - u for v in ys[:k]])
    if gamma != gamma or gamma >= 0:
        return float('nan')
    return u - alpha / gamma


def resample_by_key(pool_by_key, keys, rng):
    out = []
    for _ in keys:
        out.extend(pool_by_key[keys[rng.randrange(len(keys))]])
    return out


# --------------------------------------------------------------------------- #
def run(results='analysis/results', data='data'):
    rng = random.Random(SEED)
    gen, cor = read_pool(data)
    gkeys = [p for p, _ in gen]
    cnt, f = spectrum(gkeys)
    n, S = len(gen), len(cnt)
    f1, f2 = f.get(1, 0), f.get(2, 0)

    cov, cov_se = good_turing_coverage(n, f1)
    c1, c1_se, c1_lo, c1_hi = chao1(S, n, f1, f2)
    ace_est = ace(cnt, n, f)

    # merit per architecture, three readings of "the merit of an architecture"
    merit = {m: per_architecture(gen, m, random.Random(SEED + 1)) for m in
             ('best', 'random', 'mean')}

    # the reachable ceiling: the expected best over the whole reachable set
    reach = {}
    for m, vals in merit.items():
        reach[m] = dict(
            at_observed=expected_max(vals, S),
            at_chao1=expected_max(vals, c1),
            at_chao1_lo=expected_max(vals, c1_lo),
            at_chao1_hi=expected_max(vals, c1_hi),
            at_ace=expected_max(vals, ace_est) if ace_est == ace_est else float('nan'))

    # the nominal-budget curve, for the comparison the article quotes on
    gacc = [a for _, a in gen]
    nominal = {b: expected_max(gacc, b) for b in (CYCLE_N, RUN25_N, RUN50_N, n)}

    # how many candidates buy how many architectures, and what that is worth
    acc_rows = []
    for m in BUDGETS:
        S_m = (rarefaction(cnt, n, S, m) if m <= n
               else accumulation(n, S, f1, f2, m - n))
        acc_rows.append(dict(candidates=m, distinct=S_m,
                             e_max_generous=expected_max(merit['best'], S_m),
                             e_max_strict=expected_max(merit['random'], S_m),
                             e_max_nominal=expected_max(gacc, m),
                             share_of_reachable=S_m / c1))

    # ------------------------------------------------------------------ #
    # out-of-sample test of the tail fit's endpoint                      #
    # ------------------------------------------------------------------ #
    by_key = {}
    for p, a in gen:
        by_key.setdefault(p, []).append(a)
    keys = sorted(by_key)
    exceed, usable, margins = 0, 0, []
    rng2 = random.Random(SEED + 2)
    for _ in range(SPLITS):
        sh = keys[:]
        rng2.shuffle(sh)
        half = set(sh[:len(sh) // 2])
        A = [a for p in half for a in by_key[p]]
        Bv = [a for p in keys if p not in half for a in by_key[p]]
        eA = endpoint_of(A)
        if eA != eA or not Bv:
            continue
        usable += 1
        mB = max(Bv)
        if mB > eA:
            exceed += 1
        margins.append(eA - mB)
    margins.sort()
    rate_lo, rate_hi = wilson(exceed, usable) if usable else (float('nan'),) * 2

    best_key = max(gen, key=lambda r: r[1])[0]
    wo = [a for p in keys if p != best_key for a in by_key[p]]
    e_wo = endpoint_of(wo)
    pool_max = max(gacc)
    # the counted route put through the same test: drop the best architecture,
    # re-estimate the richness from the remaining spectrum and recount
    cnt_wo, f_wo = spectrum([p for p, _ in gen if p != best_key])
    c1_wo, _, _, _ = chao1(len(cnt_wo), len(wo), f_wo.get(1, 0), f_wo.get(2, 0))
    merit_wo = [max(by_key[p]) for p in keys if p != best_key]
    ceil_wo = expected_max(merit_wo, c1_wo)

    # ------------------------------------------------------------------ #
    # the endpoint ladder over contiguous size bands                     #
    # ------------------------------------------------------------------ #
    band_rows, band_keys, band_by = [], [], []
    for lo, hi in BANDS:
        sel = [(p, a) for p, a in gen if lo <= math.log10(p) < hi]
        bk = {}
        for p, a in sel:
            bk.setdefault(p, []).append(a)
        kk = sorted(bk)
        band_rows.append(dict(lo=lo, hi=hi, n=len(sel), keys=len(kk),
                              endpoint=endpoint_of([a for _, a in sel]),
                              maximum=max((a for _, a in sel), default=float('nan'))))
        band_keys.append(kk)
        band_by.append(bk)
    rng3 = random.Random(SEED + 3)
    mono, finite = 0, 0
    adjacent = [[0, 0] for _ in range(len(BANDS) - 1)]
    for _ in range(BOOT):
        es = [endpoint_of(resample_by_key(bb, kk, rng3))
              for bb, kk in zip(band_by, band_keys)]
        for i in range(len(BANDS) - 1):
            if es[i] == es[i] and es[i + 1] == es[i + 1]:
                adjacent[i][1] += 1
                if es[i + 1] > es[i]:
                    adjacent[i][0] += 1
        if all(e == e for e in es):
            finite += 1
            if all(es[i + 1] > es[i] for i in range(len(es) - 1)):
                mono += 1
    for i, row in enumerate(band_rows[:-1]):
        c, t = adjacent[i]
        row['p_next_above'] = c / t if t else float('nan')
        row['resamples'] = t

    s39 = None
    p39 = os.path.join(results, 's39_sampling_ceiling.json')
    if os.path.exists(p39):
        with open(p39) as fh:
            r39 = json.load(fh)
        s39 = dict(endpoint=r39['pool']['endpoint_moment'],
                   endpoint_mle=r39['pool']['endpoint_mle'],
                   gamma=r39['pool']['gamma_moment'],
                   endpoint_lo=r39['cluster_bootstrap']['endpoint_lo'],
                   endpoint_hi=r39['cluster_bootstrap']['endpoint_hi'],
                   e_at_625=r39['headroom']['at_625'])

    out = dict(
        seed=SEED, boot=BOOT, splits=SPLITS,
        pool=dict(n=n, distinct=S, f1=f1, f2=f2,
                  spectrum={str(k): f[k] for k in sorted(f)},
                  mean_candidates_per_key=n / S),
        coverage=dict(good_turing=cov, se=cov_se, unseen_mass=1 - cov),
        richness=dict(chao1=c1, chao1_se=c1_se, chao1_lo=c1_lo, chao1_hi=c1_hi,
                      ace=ace_est, observed_share=S / c1),
        reachable_ceiling=reach,
        nominal_curve={str(k): v for k, v in nominal.items()},
        accumulation=acc_rows,
        endpoint_out_of_sample=dict(
            splits_usable=usable, exceeded=exceed,
            rate=exceed / usable if usable else float('nan'),
            rate_lo=rate_lo, rate_hi=rate_hi,
            margin_median=margins[len(margins) // 2] if margins else float('nan'),
            margin_p05=margins[int(0.05 * len(margins))] if margins else float('nan'),
            without_best_architecture=e_wo, pool_maximum=pool_max,
            bounds_pool_maximum=bool(e_wo == e_wo and e_wo > pool_max),
            counted_without_best_architecture=ceil_wo,
            counted_richness_without_best=c1_wo),
        band_ladder=dict(rows=band_rows, resamples_finite=finite,
                         monotone=mono,
                         monotone_share=mono / finite if finite else float('nan')),
        s39_comparison=s39,
        corpus=dict(n=len(cor), distinct=len(spectrum([p for p, _ in cor])[0])),
    )

    # The ceiling is quoted as a span, because "the merit of an architecture"
    # has no single reading in a pool whose repeats are separately scored.
    # best-per-key credits every reachable architecture with the best score
    # such an architecture was ever seen to produce, so it is the GENEROUS end
    # and the right one to use for a ceiling; random-per-key keeps one score per
    # architecture and so truncates the tail, which is the STRICT end.
    ceil_hi = reach['best']['at_chao1']
    ceil_lo = reach['random']['at_chao1']
    # Every headroom in the article is measured above ONE operating point: the
    # expected best of a 25-cycle run's 625 candidates on the tail-extended
    # curve that s39 fits and that the ledger and s75 price on (0.6953).  This
    # report's own order statistic of the raw pool sits 0.0018 higher, and
    # quoting the two routes' headrooms above different operating points made
    # the counted route look 0.0019 nearer than it is.  s39 runs first, so its
    # operating point is used whenever its report is present.
    op625 = s39['e_at_625'] if s39 else nominal[RUN25_N]
    hr = ceil_hi - op625
    sat = next((r for r in acc_rows if r['share_of_reachable'] >= 0.99), acc_rows[-1])
    out['headline'] = dict(
        reachable_ceiling_generous=ceil_hi,
        reachable_ceiling_strict=ceil_lo,
        reachable_ceiling_generous_lo=reach['best']['at_chao1_lo'],
        reachable_ceiling_generous_hi=reach['best']['at_chao1_hi'],
        headroom_to_reachable_at_run25=hr,
        gpd_endpoint=s39['endpoint'] if s39 else float('nan'),
        operating_point_at_run25=op625,
        operating_point_source='s39 tail-extended curve' if s39 else 'this pool\'s order statistic',
        pool_order_statistic_at_run25=nominal[RUN25_N],
        gpd_headroom_at_run25=(s39['endpoint'] - op625) if s39 else float('nan'),
        gpd_above_whole_span=bool(s39 and s39['endpoint'] > ceil_hi),
        tighter_by=((s39['endpoint'] - op625) / hr) if (s39 and hr > 0) else float('nan'),
        saturation_candidates=sat['candidates'],
        saturation_share=sat['share_of_reachable'],
        saturation_multiple_of_run50=sat['candidates'] / RUN50_N)

    # the ledger's largest row against the counted headroom rather than the
    # fitted one, which is the comparison the Conclusion states
    p51 = os.path.join(results, 's51_accounting_ledger.json')
    if os.path.exists(p51):
        with open(p51) as fh:
            led = json.load(fh)['ledger_run25']
        out['headline']['T2_resolution_lo'] = led['T2_resolution_lo']
        out['headline']['T2_resolution_hi'] = led['T2_resolution_hi']
        out['headline']['resolution_over_counted_headroom_lo'] = led['T2_resolution_lo'] / hr
        out['headline']['resolution_over_counted_headroom_hi'] = led['T2_resolution_hi'] / hr
        out['headline']['resolution_over_fitted_headroom_lo'] = (
            led['T2_resolution_lo'] / out['headline']['gpd_headroom_at_run25'])
        out['headline']['resolution_over_fitted_headroom_hi'] = (
            led['T2_resolution_hi'] / out['headline']['gpd_headroom_at_run25'])

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's62_pool_richness.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'richness.dat'), 'w') as fh:
        fh.write('candidates distinct share_reachable e_max_generous e_max_strict '
                 'e_max_nominal\n')
        for r in acc_rows:
            fh.write('%d %.1f %.4f %.5f %.5f %.5f\n'
                     % (r['candidates'], r['distinct'], r['share_of_reachable'],
                        r['e_max_generous'], r['e_max_strict'], r['e_max_nominal']))
    with open(os.path.join(data, 'endpointoos.dat'), 'w') as fh:
        fh.write('quantity value\n')
        fh.write('exceedance_rate %.4f\n' % out['endpoint_out_of_sample']['rate'])
        fh.write('margin_median %.4f\n' % out['endpoint_out_of_sample']['margin_median'])
        fh.write('endpoint_without_best %.4f\n' % e_wo)
        fh.write('pool_maximum %.4f\n' % pool_max)
        for r in band_rows:
            fh.write('band_%s_%s %.4f\n' % (r['lo'], r['hi'], r['endpoint']))

    print('s62 the pool as a set of architectures, not a tail')
    print('  %d candidates carry %d distinct parameter counts, %.2f per count; '
          'singletons %d, doubletons %d' % (n, S, n / S, f1, f2))
    print('  Good-Turing coverage %.4f (SE %.4f): %.1f%% of the next candidate is an '
          'architecture already in the pool' % (cov, cov_se, 100 * cov))
    print('  Chao1 richness %.0f (95%% %.0f to %.0f); ACE %.0f; the pool has reached '
          '%.1f%% of it' % (c1, c1_lo, c1_hi, ace_est, 100 * S / c1))
    print('  the expected best over the WHOLE reachable set: %.4f generously (every '
          'reachable architecture credited with the best score one was seen to reach, '
          '95%% %.4f to %.4f) and %.4f strictly (one score per architecture)'
          % (ceil_hi, reach['best']['at_chao1_lo'], reach['best']['at_chao1_hi'], ceil_lo))
    print('    against a 25-cycle run\'s %.4f on the curve every headroom here is '
          'measured above (this pool\'s own order statistic there is %.4f), so sampling '
          'has at most %+.4f left to collect'
          % (op625, nominal[RUN25_N], hr))
    if s39:
        print('    the tail fit puts the endpoint at %.4f, above the whole span, and '
              'leaves %+.4f: it is %.2f times the headroom the architectures allow'
              % (s39['endpoint'], s39['endpoint'] - op625,
                 out['headline']['tighter_by']))
    print('    the generator stops adding architectures: %d candidates reach %.1f%% of '
          'the reachable set, %.0f times a 50-cycle run'
          % (sat['candidates'], 100 * sat['share_of_reachable'],
             out['headline']['saturation_multiple_of_run50']))
    for r in acc_rows:
        print('    %8d candidates -> %7.1f distinct (%5.1f%% of reachable), expected best '
              '%.4f generous / %.4f strict (nominal curve %.4f)'
              % (r['candidates'], r['distinct'], 100 * r['share_of_reachable'],
                 r['e_max_generous'], r['e_max_strict'], r['e_max_nominal']))
    o = out['endpoint_out_of_sample']
    print('  the tail fit\'s endpoint out of sample: a held-out half\'s best candidate '
          'passed it in %d of %d splits (%.1f%%, %.1f to %.1f%%)'
          % (o['exceeded'], o['splits_usable'], 100 * o['rate'], 100 * o['rate_lo'],
             100 * o['rate_hi']))
    print('    refitted without the pool\'s best architecture it is %.4f against a pool '
          'maximum of %.4f, which it does %sbound'
          % (e_wo, pool_max, '' if o['bounds_pool_maximum'] else 'not '))
    if 'resolution_over_counted_headroom_lo' in out['headline']:
        h = out['headline']
        print('    the score\'s resolution of %+.4f to %+.4f is %.2f to %.2f times the '
              'counted headroom, against %.2f to %.2f times the fitted one'
              % (h['T2_resolution_lo'], h['T2_resolution_hi'],
                 h['resolution_over_counted_headroom_lo'],
                 h['resolution_over_counted_headroom_hi'],
                 h['resolution_over_fitted_headroom_lo'],
                 h['resolution_over_fitted_headroom_hi']))
    print('    counted ceiling with the best architecture withheld: %.4f (richness %.0f)'
          % (ceil_wo, c1_wo))
    print('  the endpoint ladder over size bands:')
    for r in band_rows:
        tail = ('  P(next band above) %.3f' % r['p_next_above']) if 'p_next_above' in r else ''
        print('    10^%.1f-10^%.1f n = %4d, %3d counts: endpoint %.4f (max %.4f)%s'
              % (r['lo'], r['hi'], r['n'], r['keys'], r['endpoint'], r['maximum'], tail))
    print('    fully monotone in %d of %d architecture resamples (%.3f)'
          % (mono, finite, out['band_ladder']['monotone_share']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
