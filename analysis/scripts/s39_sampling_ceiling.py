#!/usr/bin/env python3
"""The sampling budget has a ceiling, and the pool's own tail locates it.

Appendix E fits the measured budget curve with $a + b\\ln n$ and notes that the
observed curve falls below that fit beyond about 150 candidates, so every
figure in the currency table of Section 6.3 is an upper bound on what a budget
buys.  This script replaces that caveat with a model, using nothing but the
2,418 scored candidates and the measured curve that are already shipped.

If the loop is the sampler the record test says it is, the best of a budget of
$n$ candidates is the maximum of $n$ draws from one fixed distribution, so the
whole budget curve is an order statistic of the candidate pool and needs no
curve fitting at all.  Two things follow and both are tested here.

First, the slope.  The order statistics of the pool predict the exchange rate
the currency table runs on -- accuracy per log candidate -- with no fitted
parameter, and the prediction is compared with the measured slope and with the
fitted one.  A practitioner who logs one cycle of scores can therefore obtain
the exchange rate of their own loop without running a budget sweep.

Second, the ceiling.  The pool's upper tail is fitted with a generalised Pareto
distribution over its $k$ largest values, by the moment estimator and by
maximum likelihood.  A negative shape puts the pool in the Weibull domain of
attraction, which means a finite upper endpoint: a largest one-epoch accuracy
that no sampling budget passes.  The endpoint is reported with a bootstrap
interval and a sweep over $k$, and the semiparametric distribution (empirical
below the threshold, the fitted tail above it) is used to extrapolate the
budget curve past the measured range, which the empirical distribution alone
cannot do because sampling from it can never exceed the pool maximum.

The same tail is then fitted inside and outside the size band of
Section 7.5, which separates two questions the band result does not: whether
restricting generation raises the ceiling or only the rate at which the budget
approaches it.

Everything here rests on one assumption -- that the 2,418 scores are draws from
one fixed distribution -- and the article's own data put part of it in doubt:
the generator repeats architectures, the duplicate rate rises over the cycles,
and the pool is nine runs of three generators rather than one sampler.  The
script therefore does not report an i.i.d. fit alone.  It measures how much
independent support the tail actually has (how many distinct parameter counts
the k largest scores come from, and how much of the tail the largest single
architecture size supplies), refits the tail on a deduplicated pool that keeps
one candidate per distinct parameter count, and replaces the i.i.d. bootstrap
interval with a cluster bootstrap that resamples parameter counts rather than
rows.  Parameter count is the only repeat key the shipped pool carries; the run
and generator labels that would allow a per-run refit are in the supplementary
archive and not in data/params_onepoch.dat, so that refit is named as a limit
and not performed here.

Reads data/params_onepoch.dat and data/budget.dat (both shipped with the
article) and the reports of s8 and s26.  Writes
analysis/results/s39_sampling_ceiling.json, data/ceiling.dat and
data/ordstat.dat.

Used in Sections 6.1 and 10 of the article; Sections S3, S15.1 and S15.2 of the
supplement; Table 2; Figures 1 and 8.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEED = 20261125
BOOT = 1000
K_HEAD = 200                 # headline k for the two large pools
K_SWEEP = [100, 150, 200, 250, 300]
SLOPE_RANGE = (8, 200)       # the span over which the exchange rate is compared
BANDS = [('in 1e6-1e7', 6.0, 7.0), ('outside 1e6-1e7', None, None),
         ('in 1e6.5-1e7', 6.5, 7.0)]
BUDGETS = [25, 100, 250, 625, 1250, 2500, 5000, 10000]
GAINS = [0.0116, 0.0234, 0.0335, 0.0720]


# ----------------------------------------------------------------- tail fits
def gpd_moment(xs, k):
    """Moment estimator of (gamma, sigma) for the k largest excesses."""
    u = xs[-k - 1]
    y = [t - u for t in xs[-k:]]
    m1 = sum(y) / k
    m2 = sum(t * t for t in y) / k
    var = m2 - m1 * m1
    if var <= 0:
        return None
    g = 0.5 * (1.0 - m1 * m1 / var)
    sig = 0.5 * m1 * (m1 * m1 / var + 1.0)
    return g, sig, u


def gpd_mle(xs, k):
    """Profile maximum likelihood for (gamma, sigma) on the k largest excesses."""
    u = xs[-k - 1]
    y = [t - u for t in xs[-k:] if t > u]
    if len(y) < 5:
        return None
    ymax = max(y)

    def nll(g, s):
        if s <= 0:
            return float('inf')
        if g < 0 and u + s / (-g) <= u + ymax:
            return float('inf')
        tot = 0.0
        for t in y:
            z = 1.0 + g * t / s
            if z <= 0:
                return float('inf')
            tot += math.log(s) + (1.0 + 1.0 / g) * math.log(z) if abs(g) > 1e-9 \
                else math.log(s) + t / s
        return tot

    best = None
    for gi in range(-1400, 600):
        g = gi / 1000.0
        if abs(g) < 1e-6:
            continue
        lo, hi = 1e-5, 2.0
        for _ in range(70):                      # golden-section on sigma
            a = lo + 0.382 * (hi - lo)
            b = lo + 0.618 * (hi - lo)
            if nll(g, a) < nll(g, b):
                hi = b
            else:
                lo = a
        s = 0.5 * (lo + hi)
        v = nll(g, s)
        if v < float('inf') and (best is None or v < best[0]):
            best = (v, g, s)
    if best is None:
        return None
    return best[1], best[2], u


def endpoint(g, sig, u):
    return u + sig / (-g) if g < 0 else float('inf')


# ------------------------------------------------- semiparametric order stats
def make_quantile(xs, k, g, sig, u):
    """Quantile function: empirical below u, the fitted GPD tail above it."""
    N = len(xs)
    p_u = 1.0 - k / N

    def Q(p):
        if p <= p_u:
            i = min(N - 1, max(0, int(math.ceil(p * N)) - 1))
            return xs[i]
        q = (1.0 - p) / (k / N)                  # tail survival, rescaled
        if abs(g) < 1e-9:
            return u - sig * math.log(q)
        return u + sig * (q ** (-g) - 1.0) / g
    return Q


def emax_model(Q, n, m=4000):
    """E[max of n iid draws] = int_0^1 Q(p^(1/n)) dp, by the midpoint rule."""
    tot = 0.0
    for j in range(m):
        p = (j + 0.5) / m
        tot += Q(p ** (1.0 / n))
    return tot / m


def emax_empirical(xs, n):
    """E[max of n iid draws from the empirical distribution], exactly."""
    N = len(xs)
    tot = 0.0
    for i, x in enumerate(xs, 1):
        tot += x * ((i / N) ** n - ((i - 1) / N) ** n)
    return tot


def ols(x, y):
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    return b, my - b * mx


def rms(a, b):
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)) / len(a))


def quant(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]


def clusters(pairs):
    """Group (params, accuracy) rows by parameter count.

    The parameter count is the only key in the shipped pool that marks a repeat
    of the same architecture, and the article already uses it as the clustering
    variable for the size relation of Section 7.1.
    """
    g = {}
    for prm, acc in pairs:
        g.setdefault(prm, []).append(acc)
    return g


def tail_support(pairs, k):
    """How much independent support the k largest scores carry."""
    top = sorted(pairs, key=lambda t: -t[1])[:k]
    g = clusters(top)
    biggest = max(g.items(), key=lambda kv: len(kv[1]))
    return dict(k=k, distinct_counts=len(g),
                distinct_share=len(g) / k,
                largest_cluster=len(biggest[1]),
                largest_cluster_params=int(biggest[0]),
                largest_cluster_share=len(biggest[1]) / k)


def dedup_pool(pairs, how, seed=0):
    """One candidate per distinct parameter count: the best, or a random one."""
    g = clusters(pairs)
    if how == 'max':
        return sorted(max(v) for v in g.values())
    rnd = random.Random(seed)
    return sorted(rnd.choice(v) for v in g.values())


def cluster_boot_tail(pairs, k, boot, seed):
    """Bootstrap the tail fit by resampling parameter counts, not rows."""
    g = list(clusters(pairs).values())
    rnd = random.Random(seed)
    gs, es, bounded = [], [], 0
    for _ in range(boot):
        xs = []
        for _ in range(len(g)):
            xs.extend(g[rnd.randrange(len(g))])
        xs.sort()
        if len(xs) <= k + 1:
            continue
        f = gpd_moment(xs, k)
        if f is None:
            continue
        gs.append(f[0])
        e = endpoint(*f)
        if math.isfinite(e):
            es.append(e)
            bounded += 1
    return dict(draws=len(gs), gamma_lo=quant(gs, 0.025), gamma_hi=quant(gs, 0.975),
                endpoint_lo=quant(es, 0.025) if es else None,
                endpoint_hi=quant(es, 0.975) if es else None,
                bounded_share=bounded / len(gs) if gs else 0.0)


def run(results, data):
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        rows = [ln.split() for ln in fh if ln.strip()]
    col = {h: i for i, h in enumerate(hdr)}
    gen = [(float(r[col['params']]), float(r[col['accuracy']])) for r in rows
           if r[col['source']] == 'generated']
    cor = [(float(r[col['params']]), float(r[col['accuracy']])) for r in rows
           if r[col['source']] == 'corpus']
    pool = sorted(a for _, a in gen)
    corpool = sorted(a for _, a in cor)

    with open(os.path.join(data, 'budget.dat')) as fh:
        fh.readline()
        brows = [ln.split() for ln in fh if ln.strip()]
    ns = [int(r[0]) for r in brows]
    meas = [float(r[1]) for r in brows]
    logfit = [float(r[2]) for r in brows]

    out = dict(seed=SEED, n_generated=len(pool), n_corpus=len(corpool),
               k_head=K_HEAD, boot=BOOT)

    # ---- the pool's tail ------------------------------------------------
    mom = gpd_moment(pool, K_HEAD)
    mle = gpd_mle(pool, K_HEAD)
    out['pool'] = dict(
        mean=sum(pool) / len(pool), maximum=max(pool),
        p999=pool[int(0.999 * (len(pool) - 1))],
        threshold=mom[2],
        gamma_moment=mom[0], sigma_moment=mom[1], endpoint_moment=endpoint(*mom),
        gamma_mle=mle[0], sigma_mle=mle[1], endpoint_mle=endpoint(*mle))

    random.seed(SEED)
    gs, es = [], []
    for _ in range(BOOT):
        bs = sorted(random.choices(pool, k=len(pool)))
        f = gpd_moment(bs, K_HEAD)
        if f is None:
            continue
        gs.append(f[0])
        e = endpoint(*f)
        if math.isfinite(e):
            es.append(e)
    out['pool'].update(gamma_lo=quant(gs, 0.025), gamma_hi=quant(gs, 0.975),
                       endpoint_lo=quant(es, 0.025), endpoint_hi=quant(es, 0.975),
                       bounded_share=len(es) / len(gs))

    out['k_sweep'] = []
    for k in K_SWEEP:
        f = gpd_moment(pool, k)
        out['k_sweep'].append(dict(k=k, gamma=f[0], endpoint=endpoint(*f)))

    # ---- how much independent support the tail has, and the fit without it --
    # The i.i.d. interval above treats the k largest scores as k independent
    # draws.  They are not: the generator repeats architectures, so the tail is
    # a set of clusters of one parameter count each.
    out['tail_support'] = tail_support(gen, K_HEAD)
    out['tail_support']['corpus'] = tail_support(cor, K_HEAD)

    out['dedup'] = dict(key='parameter count', seed=SEED, variants=[])
    for how in ('max', 'random'):
        xs = dedup_pool(gen, how, seed=SEED)
        # the same tail fraction as the headline fit, not the same k: k = 200 of
        # 2,418 is the top 8.3%, and a k that is a third of 575 puts the
        # threshold so low that the moment estimator returns an endpoint below
        # the observed maximum
        k = max(30, int(round(len(xs) * K_HEAD / len(gen))))
        f = gpd_moment(xs, k)
        mle_d = gpd_mle(xs, k)
        ep_d = endpoint(*f)
        out['dedup']['variants'].append(dict(
            how=how, n=len(xs), k=k, tail_fraction=k / len(xs), maximum=max(xs),
            gamma=f[0], endpoint=ep_d,
            above_observed_max=ep_d > max(xs),
            gamma_mle=mle_d[0] if mle_d else None,
            endpoint_mle=endpoint(*mle_d) if mle_d else None))
    DV = {v['how']: v for v in out['dedup']['variants']}
    out['dedup']['endpoint_spread'] = (max(v['endpoint'] for v in out['dedup']['variants'])
                                       - min(v['endpoint'] for v in out['dedup']['variants']))
    out['dedup']['all_bounded'] = all(v['gamma'] < 0 for v in out['dedup']['variants'])
    out['dedup']['all_above_observed_max'] = all(
        v['above_observed_max'] for v in out['dedup']['variants'])

    out['cluster_bootstrap'] = cluster_boot_tail(gen, K_HEAD, BOOT, SEED)
    out['cluster_bootstrap']['note'] = (
        'resamples the %d distinct parameter counts of the pool with replacement, keeping '
        'every candidate of a resampled count; the i.i.d. interval in out["pool"] resamples '
        'rows and is therefore narrower than the repeat structure of the pool allows'
        % len(clusters(gen)))
    out['cluster_bootstrap']['n_clusters'] = len(clusters(gen))
    out['cluster_bootstrap']['limit'] = (
        'the shipped pool carries no run or generator label, so the refit that would separate '
        'nine runs of three generators from one sampler needs the supplementary archive; what '
        'is bounded here is the effect of repeated architectures, not of pooling runs')

    # ---- the order-statistics model of the budget curve ------------------
    Q = make_quantile(pool, K_HEAD, mom[0], mom[1], mom[2])
    pred = [emax_model(Q, n) for n in ns]
    lo, hi = SLOPE_RANGE
    sel = [i for i, n in enumerate(ns) if lo <= n <= hi]
    b_meas, _ = ols([math.log(ns[i]) for i in sel], [meas[i] for i in sel])
    b_pred, _ = ols([math.log(ns[i]) for i in sel], [pred[i] for i in sel])
    b_fit, _ = ols([math.log(ns[i]) for i in sel], [logfit[i] for i in sel])
    off = sum(meas[i] - pred[i] for i in range(len(ns))) / len(ns)
    predo = [p + off for p in pred]

    spans = [('1-215', 1, 215), ('1-50', 1, 50), ('51-150', 51, 150),
             ('151-215', 151, 215)]
    out['budget_model'] = dict(
        slope_measured=b_meas, slope_predicted=b_pred, slope_logfit=b_fit,
        slope_ratio=b_pred / b_meas, slope_range=list(SLOPE_RANGE),
        per_doubling_measured=b_meas * math.log(2),
        per_doubling_predicted=b_pred * math.log(2),
        anchor_offset=off, fits=[])
    for lbl, a, b in spans:
        idx = [i for i, n in enumerate(ns) if a <= n <= b]
        out['budget_model']['fits'].append(dict(
            span=lbl, n=len(idx),
            rms_logfit=rms([meas[i] for i in idx], [logfit[i] for i in idx]),
            rms_ordstat=rms([meas[i] for i in idx], [pred[i] for i in idx]),
            rms_ordstat_anchored=rms([meas[i] for i in idx], [predo[i] for i in idx])))
    F = {f['span']: f for f in out['budget_model']['fits']}
    out['budget_model']['tail_improvement'] = (F['151-215']['rms_logfit']
                                               / F['151-215']['rms_ordstat_anchored'])

    # ---- how far the measured budget already went ------------------------
    ep = out['pool']['endpoint_moment']
    e25 = emax_model(Q, 25)
    out['headroom'] = dict(endpoint=ep, e_at_25=e25, curve=[])
    for n in BUDGETS:
        v = emax_model(Q, n)
        out['headroom']['curve'].append(dict(
            n=n, e_max=v, remaining=ep - v,
            spent_share=(v - e25) / (ep - e25)))
    H = {c['n']: c for c in out['headroom']['curve']}
    out['headroom'].update(
        at_1250=H[1250]['e_max'], remaining_at_1250=H[1250]['remaining'],
        spent_at_1250=H[1250]['spent_share'],
        at_625=H[625]['e_max'], remaining_at_625=H[625]['remaining'],
        spent_at_625=H[625]['spent_share'])

    # ---- the currency, re-priced on a bounded curve ----------------------
    s26 = json.load(open(os.path.join(results, 's26_budget_currency.json')))
    bfit = s26['fit']['b']
    out['currency'] = dict(log_slope=bfit, rows=[])
    base625 = emax_model(Q, 625)
    for d in GAINS:
        factor_log = math.exp(d / bfit)
        n = 625
        reach = None
        while n <= 10 ** 8:
            if emax_model(Q, n) - base625 >= d:
                reach = n / 625.0
                break
            n = int(n * 1.05) + 1
        out['currency']['rows'].append(dict(
            gain=d, factor_logfit=factor_log,
            factor_bounded=reach, reachable=reach is not None))
    for f in (1.5, 2.28, 3.26):
        out['currency'].setdefault('factors', []).append(dict(
            factor=f, worth_logfit=bfit * math.log(f),
            worth_bounded_625=emax_model(Q, int(round(625 * f))) - base625))

    # ---- the whole currency table on both curves -------------------------
    # The article priced every result through the logarithmic fit, whose slope
    # is anchored on the steep first decade and which this script shows to be
    # the worse model beyond about fifty candidates.  The table below prices
    # every row of it on both curves at one stated operating point, so the two
    # readings can be compared instead of mixed.  A row given as a budget
    # factor is converted to the accuracy it buys; a row given as an accuracy
    # is converted to the factor that buys it.
    def factor_for(d):
        """Budget factor, relative to a 25-cycle run, that buys d on the pool."""
        if d <= 0:
            return math.exp(d / bfit) if d else 1.0
        n = 625
        while n <= 10 ** 8:
            if emax_model(Q, n) - base625 >= d:
                return n / 625.0
            n = int(n * 1.05) + 1
        return None

    def worth_of(f):
        """Accuracy a budget factor f buys from a 25-cycle run, on the pool."""
        return emax_model(Q, max(1, int(round(625 * f)))) - base625

    DP = {(r['runs'], r['cycles']): r for r in s26['prices']['design_mde']}
    RP = {r['k']: r for r in s26['prices']['record_patience']}
    CV = s26['conversions']
    given_factor = [
        ('fine-tuning against the frozen generator', CV['fine_tuning_yield']['factor']),
        ('the rise of the yield hump', CV['yield_hump']['factor']),
        ('restricting generation to 1e6-1e7', 2.28),
        ('restricting generation to 1e6.5-1e7', 3.26),
    ]
    given_accuracy = [
        ('stopping at H/P > 2.0', -s26['prices']['stop_rule_hp']['accuracy']),
        ('stopping at record patience 10', -RP[10]['forgone']),
        ('stopping at record patience 20', -RP[20]['forgone']),
        ('smallest difference one run of 50 cycles resolves', DP[(1, 50)]['mde']),
        ('smallest difference six runs of 50 cycles resolve', DP[(6, 50)]['mde']),
        ('smallest difference twelve runs of 25 cycles resolve', DP[(12, 25)]['mde']),
        ("the selection score's own resolution, low", 0.0720),
        ("the selection score's own resolution, high", 0.0840),
        ('the gain the closest prior work reports', s26['prices']['prior_claim']['accuracy']),
    ]
    out['currency_table'] = dict(
        operating_point=dict(candidates=625, e_max=base625,
                             endpoint=ep, headroom=ep - base625),
        note=('rows given as a factor are converted to accuracy, rows given as '
              'an accuracy to a factor; the bounded column starts from the 625 '
              'candidates of a 25-cycle run, where the pool model puts the '
              'expected best at %.4f and the fitted endpoint %.4f above it'
              % (base625, ep - base625)),
        rows=[])
    for lbl, f in given_factor:
        wl, wb = bfit * math.log(f), worth_of(f)
        out['currency_table']['rows'].append(dict(
            result=lbl, given='factor', factor=f,
            accuracy_logfit=wl, accuracy_bounded=wb,
            ratio=(wl / wb) if wb else None))
    for lbl, d in given_accuracy:
        fb = factor_for(d)
        out['currency_table']['rows'].append(dict(
            result=lbl, given='accuracy', accuracy=d,
            factor_logfit=math.exp(d / bfit), factor_bounded=fb,
            reachable=fb is not None))
    # ---- what the endpoint's uncertainty does to the re-pricing ----------
    # The verdicts 'costs N times the budget' and 'no budget at all' compare a
    # gain with the distance from the operating point to the fitted endpoint, so
    # they inherit the endpoint's uncertainty.  Once that interval is the
    # cluster one rather than the i.i.d. one, the verdicts have to be reported
    # across it.  The sampler stays the shipped pool, repeats included, because
    # that is what the loop actually draws from; only the endpoint is varied.
    e1250 = H[1250]['e_max']
    cand = [('point estimate', ep),
            ('cluster bootstrap, lower', out['cluster_bootstrap']['endpoint_lo']),
            ('cluster bootstrap, upper', out['cluster_bootstrap']['endpoint_hi']),
            ('deduplicated, best per count', DV['max']['endpoint'])]
    out['endpoint_sensitivity'] = dict(e_at_625=base625, e_at_1250=e1250, rows=[])
    for lbl, E in cand:
        head625 = E - base625
        out['endpoint_sensitivity']['rows'].append(dict(
            endpoint=lbl, value=E, headroom_625=head625, headroom_1250=E - e1250,
            consistent_with_measured=E > e1250,
            reachable={('%+.4f' % d): (d < head625) for d in GAINS}))
    ES = out['endpoint_sensitivity']
    ES['unreachable_in_every_variant'] = [
        d for d in GAINS
        if all(not r['reachable']['%+.4f' % d] for r in ES['rows']
               if r['consistent_with_measured'])]
    ES['verdict_stable'] = len(ES['unreachable_in_every_variant']) > 0
    # the measured curve itself excludes the bottom of the fitted interval: a
    # 50-cycle run has already reached 0.70, so an endpoint below that is ruled
    # out by observation rather than by the fit
    ES['observationally_excluded'] = [r['endpoint'] for r in ES['rows']
                                      if not r['consistent_with_measured']]
    ES['endpoint_lower_bound_observed'] = e1250

    # ---- inside and outside the size band --------------------------------
    out['bands'] = []
    for lbl, a, b in BANDS:
        if a is None:
            xs = sorted(acc for p, acc in gen if not (6.0 <= math.log10(p) < 7.0))
        else:
            xs = sorted(acc for p, acc in gen if a <= math.log10(p) < b)
        k = max(30, min(K_HEAD, len(xs) // 8))
        f = gpd_moment(xs, k)
        random.seed(SEED + len(xs))
        bg, be = [], []
        for _ in range(BOOT // 2):
            bs = sorted(random.choices(xs, k=len(xs)))
            ff = gpd_moment(bs, k)
            if ff is None:
                continue
            bg.append(ff[0])
            e = endpoint(*ff)
            if math.isfinite(e):
                be.append(e)
        out['bands'].append(dict(
            label=lbl, n=len(xs), k=k, mean=sum(xs) / len(xs), maximum=max(xs),
            gamma=f[0], gamma_lo=quant(bg, 0.025), gamma_hi=quant(bg, 0.975),
            endpoint=endpoint(*f), endpoint_lo=quant(be, 0.025),
            endpoint_hi=quant(be, 0.975),
            e_max_25=emax_empirical(xs, 25)))
    band = sorted(acc for p, acc in gen if 6.0 <= math.log10(p) < 7.0)
    out['band_gain'] = []
    for n in (25, 100, 250, 625, 1250, 2500, 5000):
        out['band_gain'].append(dict(
            n=n, all=emax_empirical(pool, n), band=emax_empirical(band, n),
            gain=emax_empirical(band, n) - emax_empirical(pool, n)))
    BG = {r['n']: r for r in out['band_gain']}
    out['band_gain_25'] = BG[25]['gain']

    # the two levers priced without any curve at all, straight off the pool
    out['currency_table']['order_statistics_only'] = dict(
        note=('no fit of any kind: the expected maximum of n draws from the '
              'pool, at the per-cycle and the per-run budget'),
        band_per_cycle_25=out['band_gain_25'],
        band_per_run_625=[r for r in out['band_gain'] if r['n'] == 625][0]['gain'])

    out['band_gain_5000'] = BG[5000]['gain']

    # ---- the corpus pool, for contrast -----------------------------------
    fc = gpd_moment(corpool, K_HEAD)
    random.seed(SEED + 1)
    cg, ce = [], []
    for _ in range(BOOT // 2):
        bs = sorted(random.choices(corpool, k=len(corpool)))
        ff = gpd_moment(bs, K_HEAD)
        if ff is None:
            continue
        cg.append(ff[0])
        e = endpoint(*ff)
        if math.isfinite(e):
            ce.append(e)
    out['corpus'] = dict(n=len(corpool), maximum=max(corpool), gamma=fc[0],
                         gamma_lo=quant(cg, 0.025), gamma_hi=quant(cg, 0.975),
                         endpoint=endpoint(*fc), endpoint_lo=quant(ce, 0.025),
                         endpoint_hi=quant(ce, 0.975))

    out['headline'] = dict(
        gamma=out['pool']['gamma_moment'], gamma_lo=out['pool']['gamma_lo'],
        gamma_hi=out['pool']['gamma_hi'], endpoint=ep,
        endpoint_lo=out['pool']['endpoint_lo'], endpoint_hi=out['pool']['endpoint_hi'],
        # the interval the article reports, and what the tail actually rests on
        gamma_lo_cluster=out['cluster_bootstrap']['gamma_lo'],
        gamma_hi_cluster=out['cluster_bootstrap']['gamma_hi'],
        endpoint_lo_cluster=out['cluster_bootstrap']['endpoint_lo'],
        endpoint_hi_cluster=out['cluster_bootstrap']['endpoint_hi'],
        tail_distinct_counts=out['tail_support']['distinct_counts'],
        tail_largest_cluster=out['tail_support']['largest_cluster'],
        endpoint_dedup_max=DV['max']['endpoint'],
        endpoint_dedup_random=DV['random']['endpoint'],
        gamma_dedup_max=DV['max']['gamma'], gamma_dedup_random=DV['random']['gamma'],
        pool_max=max(pool), slope_ratio=b_pred / b_meas,
        tail_improvement=out['budget_model']['tail_improvement'],
        spent_at_1250=out['headroom']['spent_at_1250'],
        remaining_at_1250=out['headroom']['remaining_at_1250'])

    with open(os.path.join(results, 's39_sampling_ceiling.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'ordstat.dat'), 'w') as fh:
        fh.write('n measured logfit ordstat\n')
        for i, n in enumerate(ns):
            fh.write('%d %.6f %.6f %.6f\n' % (n, meas[i], logfit[i], pred[i]))
    with open(os.path.join(data, 'ceiling.dat'), 'w') as fh:
        fh.write('n e_max remaining spent_share\n')
        for c in out['headroom']['curve']:
            fh.write('%d %.6f %.6f %.5f\n' % (c['n'], c['e_max'], c['remaining'],
                                              c['spent_share']))

    p = out['pool']
    print('s39 the sampling ceiling of the candidate pool')
    print('  pool: %d scored candidates, mean %.4f, maximum %.4f'
          % (len(pool), p['mean'], p['maximum']))
    print('  upper tail over the k = %d largest: shape gamma = %+.3f (95%% %+.3f to %+.3f) '
          'by the moment estimator and %+.3f by maximum likelihood'
          % (K_HEAD, p['gamma_moment'], p['gamma_lo'], p['gamma_hi'], p['gamma_mle']))
    print('  a negative shape bounds the pool: endpoint %.4f, %.0f%% of resamples bounded'
          % (ep, 100 * p['bounded_share']))
    ts = out['tail_support']; cb = out['cluster_bootstrap']
    print('  the tail is not %d independent draws: the %d largest scores come from %d distinct '
          'parameter counts (%.0f%%), and one size (%d parameters) supplies %d of them'
          % (K_HEAD, K_HEAD, ts['distinct_counts'], 100 * ts['distinct_share'],
             ts['largest_cluster_params'], ts['largest_cluster']))
    print('  resampling the %d parameter counts rather than the rows: gamma %+.3f to %+.3f, '
          'endpoint %.4f to %.4f (%.0f%% bounded); the i.i.d. interval is %+.3f to %+.3f and '
          '%.4f to %.4f' % (cb['n_clusters'], cb['gamma_lo'], cb['gamma_hi'],
                            cb['endpoint_lo'], cb['endpoint_hi'], 100 * cb['bounded_share'],
                            p['gamma_lo'], p['gamma_hi'], p['endpoint_lo'], p['endpoint_hi']))
    for v in out['dedup']['variants']:
        print('  deduplicated to one candidate per parameter count (%s of each): n = %d, '
              'k = %d (top %.1f%%), maximum %.4f, gamma %+.3f, endpoint %.4f'
              % (v['how'], v['n'], v['k'], 100 * v['tail_fraction'], v['maximum'],
                 v['gamma'], v['endpoint']))
    for r in out['endpoint_sensitivity']['rows']:
        print('  endpoint %-30s %.4f: %s headroom %+.4f above a 25-cycle run; gains out of '
              'reach: %s' % (r['endpoint'], r['value'],
                             '' if r['consistent_with_measured'] else '(below the measured best '
                             'of a 50-cycle run, so excluded by observation)',
                             r['headroom_625'],
                             ', '.join(g for g, ok in r['reachable'].items() if not ok) or 'none'))
    print('  the tail stays bounded under every one of these: %s'
          % ('yes' if out['dedup']['all_bounded'] and cb['bounded_share'] > 0.9 else 'no'))
    print('  stable over k:', ', '.join('k=%d %.4f' % (r['k'], r['endpoint'])
                                        for r in out['k_sweep']))
    bm = out['budget_model']
    print('  exchange rate over n = %d to %d: measured %.5f per ln n, predicted from the '
          'pool %.5f (ratio %.2f), fitted %.5f'
          % (lo, hi, bm['slope_measured'], bm['slope_predicted'], bm['slope_ratio'],
             bm['slope_logfit']))
    for f in bm['fits']:
        print('    n = %-8s rms: log fit %.5f, order statistics %.5f, anchored %.5f'
              % (f['span'], f['rms_logfit'], f['rms_ordstat'], f['rms_ordstat_anchored']))
    print('  beyond 150 candidates the anchored model is %.0f times closer than the log fit'
          % bm['tail_improvement'])
    h = out['headroom']
    print('  at the audited budget of 1,250 candidates E[best] = %.4f, so %.0f%% of the climb '
          'from one cycle to the ceiling is spent and %.4f of accuracy remains'
          % (h['at_1250'], 100 * h['spent_at_1250'], h['remaining_at_1250']))
    for r in out['currency']['rows']:
        print('    a gain of %+.4f costs %.1f times the budget under the log fit and %s under '
              'the bounded curve' % (r['gain'], r['factor_logfit'],
                                     ('%.1f times' % r['factor_bounded']) if r['reachable']
                                     else 'no budget at all'))
    ct = out['currency_table']
    op = ct['operating_point']
    print('  the whole currency table on both curves, from the %d candidates of a 25-cycle '
          'run (E[best] %.4f, %.4f of headroom to the endpoint):'
          % (op['candidates'], op['e_max'], op['headroom']))
    for r in ct['rows']:
        if r['given'] == 'factor':
            print('    %-52s %.2f times the budget: %+.4f under the log fit, %+.4f on the '
                  'bounded curve (%.1f times less)'
                  % (r['result'], r['factor'], r['accuracy_logfit'],
                     r['accuracy_bounded'], r['ratio']))
        else:
            print('    %-52s %+.4f of accuracy: %.1f times the budget under the log fit, %s '
                  'on the bounded curve'
                  % (r['result'], r['accuracy'], r['factor_logfit'],
                     ('%.1f times' % r['factor_bounded']) if r['reachable']
                     else 'beyond the endpoint'))
    os_ = ct['order_statistics_only']
    print('    priced off the pool with no fit at all: the size band is worth %+.4f at a '
          "cycle's 25 draws and %+.4f at a run's 625"
          % (os_['band_per_cycle_25'], os_['band_per_run_625']))
    for b in out['bands']:
        print('  %-16s n = %4d  gamma %+.3f (%+.3f to %+.3f)  endpoint %.4f (%.4f to %.4f)'
              % (b['label'], b['n'], b['gamma'], b['gamma_lo'], b['gamma_hi'],
                 b['endpoint'], b['endpoint_lo'], b['endpoint_hi']))
    print('  the band is worth %+.4f at 25 candidates and %+.4f at 5,000: a rate, not a ceiling'
          % (out['band_gain_25'], out['band_gain_5000']))
    c = out['corpus']
    print('  corpus pool: gamma %+.3f (%+.3f to %+.3f), endpoint %.4f (%.4f to %.4f)'
          % (c['gamma'], c['gamma_lo'], c['gamma_hi'], c['endpoint'], c['endpoint_lo'],
             c['endpoint_hi']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
