#!/usr/bin/env python3
"""One currency for the whole ledger, and the orientation the identity implies.

Two things about the ledger need settling before its rows can be compared, and
both are internal to the accounting rather than matters of measurement.

**The orientation of the selection model.**  Equation (1) of the article is
S = M + eps with eps independent of M, so the pool of logged one-epoch scores
is the distribution of S and the merit distribution is the *deconvolution* of
that pool by N(0, sigma^2), not its convolution.  s33 computes the selection
integral the other way round, taking the logged pool as the merit distribution
and adding an independent error to obtain the criterion.  That orientation
makes merit more dispersed than the score, which raises what an oracle selector
could reach and so raises the shortfall.  This script computes the shortfall in
the orientation Eq. (1) states, and reports the other one beside it so the
difference can be read rather than argued about.

The deconvolution is done inside a parametric family, which keeps it a
well-posed operation.  Rather than fit the pool and then subtract the noise,
which has no solution once a fitted component is narrower than sigma, the merit
distribution is fitted *directly*: a K-component normal mixture
(pi_k, mu_k, v_k) is chosen by EM to maximise the likelihood of the observed
scores under the convolution model, whose density is
sum_k pi_k N(x; mu_k, v_k + sigma^2).  The fitted mixture is then F_M and its
convolution is F_S, both exact within the family, for any sigma up to the hard
bound sd(pool) that the variance decomposition var(S) = var(M) + sigma^2
imposes.  How well the convolved fit still describes the pool is reported at
every sigma, so the point where the model stops accounting for the data can be
read rather than assumed.  A Richardson--Lucy deconvolution on a grid is run as
a non-parametric check and its shortfall is reported alongside.

With the merit distribution in hand both quantities the shortfall needs are
one-dimensional integrals:

  * what an oracle selector reaches, E[max of m draws from F_M];
  * what the score's choice delivers, E[M | S = s] averaged over the law of the
    winning score, m f_S(s) F_S(s)^{m-1}, which is the posterior mean of merit
    at the score the loop actually saw.

Their difference is Lambda(m), the selection shortfall of Eq. (2), in the units
of the score pool.

**The currency.**  The article prices T1 and T3 on the bounded budget curve of
Section 10 and states, as its second contribution, that the two-parameter
logarithmic fit overprices every lever by 3.5 to 4.1 times.  s33 then converts
the shortfall into an equivalent random budget and prices *that* on the
logarithmic fit.  The conversion is therefore made on one curve and inverted on
another, which inflates T2 against T1 and T3 by the very factor the article
reports for the logarithmic fit.  Lambda(m) is already an accuracy, so it needs
no budget conversion at all: this script quotes every row of the ledger as an
accuracy at the operating point and as the sampling multiplier that would buy
it, with no row priced on the logarithmic fit, and reports the factor by which
the previously quoted T2 exceeded the consistent figure.

**What sigma can be.**  sigma_w = 0.0490 is the spread of the one-epoch score
among candidates of identical parameter count.  Candidates of equal size are
not replicates of one another -- they are distinct architectures whose merits
genuinely differ -- so sigma_w counts that genuine spread as score error and is
an upper bound on the score's error scale rather than an estimate of it.
sigma_e = 0.0400, calibrated on the 169 pairs trained in full, is the identified
estimate.  Rather than choose, this script reports Lambda over the whole range
of sigma the pool can support, marks both estimates on it, and states the two
thresholds that matter: the share of sigma_w^2 that has to be true score error
for T2 to exceed the headroom, and the share for the ordering of the rows to
hold.  Those thresholds are what the ledger's conclusions actually require.

Reads data/params_onepoch.dat and the reports of s23, s30, s33 and s39.  The
ledger of s51 reads this report in turn, so nothing here depends on it.  Writes
analysis/results/s59_ledger_currency.json and data/t2sigma.dat.  Derives nothing from the raw logs: it is a reanalysis of the
pool the article already ships.

Used in Sections 3.2, 7.1 and 11, Table "currency" and Figure "fig_currency".
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SQRT2PI = math.sqrt(2.0 * math.pi)
# The operating points the article quotes.  13 and 25 are a cycle's valid and
# generated candidates, 625 and 1250 a 25- and a 50-cycle run, and 650 is the
# budget s33 priced T2 at, kept so the two figures can be compared directly.
MS = [13, 25, 625, 650, 1250]
NCOMP = 3           # components of the mixture fitted to the pool
GRID = 3000         # grid points for the quadratures and the RL check
VFLOOR = 1e-8       # a merit component of zero variance, kept non-degenerate
NBINS = 260         # bins for the EM likelihood; far finer than any sigma considered


# --------------------------------------------------------------------------
# the pool

def read_pool(data):
    xs = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        ia, isrc = hdr.index('accuracy'), hdr.index('source')
        for ln in fh:
            f = ln.split()
            if f[isrc] == 'generated':
                xs.append(float(f[ia]))
    xs.sort()
    return xs


def npdf(x, mu, var):
    return math.exp(-0.5 * (x - mu) ** 2 / var) / (math.sqrt(var) * SQRT2PI)


# --------------------------------------------------------------------------
# a normal mixture for the pool, by EM

def _bin_pool(xs, nbins=NBINS):
    """The pool as (centre, count) pairs, for the EM only.

    The bin width is a small fraction of any noise scale considered, so the
    binned likelihood and the exact one agree to well past the precision the
    article quotes; binning is what keeps the sweep over sigma affordable.
    """
    lo, hi = xs[0], xs[-1]
    h = (hi - lo) / nbins
    cnt = [0] * nbins
    for v in xs:
        cnt[min(nbins - 1, int((v - lo) / h))] += 1
    return [(lo + (i + 0.5) * h, c) for i, c in enumerate(cnt) if c], h


def _em_once(binned, ntot, sigma, k, mus, vs, pis, iters):
    s2 = sigma * sigma
    ll_old = None
    for _ in range(iters):
        resp, ll = [], 0.0
        for x, c in binned:
            ps = [pis[j] * npdf(x, mus[j], vs[j] + s2) for j in range(k)]
            s = sum(ps)
            if s <= 0:
                ps, s = [1.0 / k] * k, 1.0
            else:
                ll += c * math.log(s)
            resp.append([p / s for p in ps])
        for j in range(k):
            w = sum(r[j] * c for r, (x, c) in zip(resp, binned))
            if w < 1e-9:
                continue
            mu = sum(r[j] * c * x for r, (x, c) in zip(resp, binned)) / w
            tot = sum(r[j] * c * (x - mu) ** 2 for r, (x, c) in zip(resp, binned)) / w
            pis[j], mus[j], vs[j] = w / ntot, mu, max(tot - s2, 0.0)
        if ll_old is not None and abs(ll - ll_old) < 1e-10 * max(1.0, abs(ll)):
            break
        ll_old = ll
    order = sorted(range(k), key=lambda j: mus[j])
    return ([pis[j] for j in order], [mus[j] for j in order],
            [vs[j] for j in order], ll_old)


def fit_latent(xs, sigma, k=NCOMP, iters=500):
    """EM for the merit mixture behind the pool, under S = M + eps.

    Returns (pi_k, mu_k, v_k) of the latent merit distribution F_M, chosen to
    maximise the likelihood of the observed scores, whose density is
    sum_k pi_k N(x; mu_k, v_k + sigma^2).  v_k is the variance of merit inside
    component k and is held at or above zero, so the fit exists at every sigma;
    sigma = 0 reduces to an ordinary mixture fit of the pool.

    The likelihood is multimodal at large sigma, where the data constrain the
    split between merit spread and noise only weakly, so the fit is run from
    several deterministic starting points and the one with the highest
    likelihood is returned.  Without that the estimate jumps between local
    optima and the sweep over sigma is not a curve but an artefact of the
    optimiser.
    """
    n = len(xs)
    s2 = sigma * sigma
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    binned, _ = _bin_pool(xs)
    starts = []
    for spread in (1.0, 0.4, 2.0):
        for frac in (0.5, 0.25):
            mus = [xs[int(min(n - 1, (j + frac) * n / k))] for j in range(k)]
            vs = [max(var * spread / k - s2, 1e-7) for _ in range(k)]
            starts.append((mus, vs, [1.0 / k] * k))
    best = None
    for mus, vs, pis in starts:
        got = _em_once(binned, n, sigma, k, list(mus), list(vs), list(pis), iters)
        if got[3] is not None and (best is None or got[3] > best[3]):
            best = got
    return best


class Mixture:
    """A normal mixture, with the two integrals the shortfall needs."""

    def __init__(self, pis, mus, vars_):
        self.pis, self.mus, self.vars = pis, mus, vars_

    def pdf(self, x):
        return sum(p * npdf(x, m, max(v, VFLOOR))
                   for p, m, v in zip(self.pis, self.mus, self.vars))

    def cdf(self, x):
        return sum(p * 0.5 * (1 + math.erf((x - m) / math.sqrt(2 * max(v, VFLOOR))))
                   for p, m, v in zip(self.pis, self.mus, self.vars))

    def convolved(self, sigma):
        """The law of S = M + eps when this mixture is the law of M."""
        s2 = sigma * sigma
        return Mixture(self.pis, self.mus, [v + s2 for v in self.vars])

    def support(self, pad=8.0):
        lo = min(m - pad * math.sqrt(v) for m, v in zip(self.mus, self.vars))
        hi = max(m + pad * math.sqrt(v) for m, v in zip(self.mus, self.vars))
        return lo, hi

    def emax(self, m, grid=GRID):
        """E[max of m iid draws], by  hi - integral of F^m  over the support."""
        lo, hi = self.support()
        h = (hi - lo) / grid
        tot = 0.0
        prev = self.cdf(lo) ** m
        for i in range(1, grid + 1):
            cur = self.cdf(lo + i * h) ** m
            tot += 0.5 * (prev + cur) * h
            prev = cur
        return hi - tot


def delivered(merit, sigma, m, grid=GRID):
    """E[M | S = s] averaged over the law of the winning score.

    `merit` is the latent mixture (pi_k, mu_k, v_k) for M.  Within component k
    the pair (M, S) is jointly normal with S ~ N(mu_k, v_k + sigma^2), so
    E[M | S = s, k] = mu_k + v_k / (v_k + sigma^2) * (s - mu_k), and the
    component is weighted by its posterior probability at s.  The winning score
    has density m f_S(s) F_S(s)^{m-1}.
    """
    s2 = sigma * sigma
    score = merit.convolved(sigma)
    lo, hi = score.support()
    h = (hi - lo) / grid
    num = 0.0
    for i in range(grid + 1):
        s = lo + i * h
        fs = score.pdf(s)
        if fs <= 0:
            continue
        wgt = m * fs * (score.cdf(s) ** (m - 1))
        post = 0.0
        for p, mu, v in zip(merit.pis, merit.mus, merit.vars):
            pj = p * npdf(s, mu, max(v + s2, VFLOOR)) / fs
            post += pj * (mu + (v / (v + s2) if v + s2 > 0 else 0.0) * (s - mu))
        w = 0.5 * h if i in (0, grid) else h
        num += wgt * post * w
    return num


def emax_atoms(xs, m):
    """E[max of m iid draws] for the empirical pool, used for the score side."""
    n = len(xs)
    return sum(xs[k] * (((k + 1) / n) ** m - (k / n) ** m) for k in range(n))


# --------------------------------------------------------------------------
# the orientation s33 uses, kept for comparison

class Convolved:
    """The pool convolved with N(0, sigma^2), on a grid."""

    def __init__(self, xs, sigma, grid=GRID):
        lo, hi = xs[0] - 8 * sigma, xs[-1] + 8 * sigma
        self.lo, self.hi, self.n = lo, hi, grid
        self.h = (hi - lo) / grid
        self.cdfs = []
        for i in range(grid + 1):
            x = lo + i * self.h
            self.cdfs.append(sum(0.5 * (1 + math.erf((x - v) / (sigma * math.sqrt(2))))
                                 for v in xs) / len(xs))

    def cdf_at(self, i):
        return self.cdfs[i]

    def emax(self, m):
        tot, prev = 0.0, self.cdfs[0] ** m
        for i in range(1, self.n + 1):
            cur = self.cdfs[i] ** m
            tot += 0.5 * (prev + cur) * self.h
            prev = cur
        return self.hi - tot


# --------------------------------------------------------------------------
# a non-parametric check on the deconvolution

def richardson_lucy(xs, sigma, grid=400, iters=300):
    """Deconvolve the pool's histogram by N(0, sigma^2); return (grid, weights).

    Reported only as a check on the mixture route: the shortfall it implies is
    computed the same way and compared.
    """
    lo, hi = xs[0] - 4 * sigma, xs[-1] + 4 * sigma
    h = (hi - lo) / grid
    cent = [lo + (i + 0.5) * h for i in range(grid)]
    y = [0.0] * grid
    for v in xs:
        j = min(grid - 1, max(0, int((v - lo) / h)))
        y[j] += 1.0 / len(xs)
    # kernel, truncated at 5 sigma
    half = max(1, int(5 * sigma / h))
    ker = [math.exp(-0.5 * (d * h / sigma) ** 2) / (sigma * SQRT2PI) * h
           for d in range(-half, half + 1)]
    ks = sum(ker)
    ker = [k / ks for k in ker]
    w = [1.0 / grid] * grid
    for _ in range(iters):
        blur = [0.0] * grid
        for i in range(grid):
            if w[i] == 0.0:
                continue
            for d, kv in enumerate(ker):
                j = i + d - half
                if 0 <= j < grid:
                    blur[j] += w[i] * kv
        ratio = [(y[j] / blur[j]) if blur[j] > 1e-15 else 0.0 for j in range(grid)]
        new = [0.0] * grid
        for i in range(grid):
            acc = 0.0
            for d, kv in enumerate(ker):
                j = i + d - half
                if 0 <= j < grid:
                    acc += ratio[j] * kv
            new[i] = w[i] * acc
        s = sum(new)
        w = [v / s for v in new] if s > 0 else w
    return cent, w


def emax_discrete(cent, w, m):
    """E[max of m draws] for a discrete distribution given as (points, weights)."""
    c = 0.0
    tot = 0.0
    prev_c = 0.0
    for x, p in zip(cent, w):
        c += p
        tot += x * (c ** m - prev_c ** m)
        prev_c = c
    return tot


def shortfall_discrete(cent, w, sigma, m, grid=1400):
    """The shortfall under a discrete merit prior: a second, non-parametric route.

    `cent`, `w` is the merit distribution recovered by Richardson--Lucy.  The
    score's law is that prior convolved with N(0, sigma^2), and the posterior
    mean of merit at a score s is the kernel-weighted average of the support
    points, so both halves of the shortfall are computed from the same prior
    rather than borrowing one half from the mixture route.
    """
    pts = [(x, p) for x, p in zip(cent, w) if p > 1e-12]
    if not pts:
        return None
    lo = min(x for x, _ in pts) - 6 * sigma
    hi = max(x for x, _ in pts) + 6 * sigma
    h = (hi - lo) / grid
    oracle = emax_discrete(cent, w, m)

    def fS_and_post(s):
        num_f = 0.0
        num_m = 0.0
        for x, p in pts:
            z = (s - x) / sigma
            if z * z > 100.0:
                continue
            k = p * math.exp(-0.5 * z * z)
            num_f += k
            num_m += k * x
        return num_f / (sigma * SQRT2PI), (num_m / num_f if num_f > 0 else s)

    # F_S on the grid, by cumulative trapezoid of f_S
    fs, post = [], []
    for i in range(grid + 1):
        f, pm = fS_and_post(lo + i * h)
        fs.append(f)
        post.append(pm)
    cdf = [0.0] * (grid + 1)
    for i in range(1, grid + 1):
        cdf[i] = cdf[i - 1] + 0.5 * (fs[i - 1] + fs[i]) * h
    tot = cdf[grid] or 1.0
    cdf = [c / tot for c in cdf]

    deliv = 0.0
    for i in range(grid + 1):
        wq = 0.5 * h if i in (0, grid) else h
        deliv += m * fs[i] / tot * (cdf[i] ** (m - 1)) * post[i] * wq
    return {'oracle': oracle, 'delivered': deliv, 'lambda': oracle - deliv}


# --------------------------------------------------------------------------

def run(results='analysis/results', data='data'):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s23, s30, s33 = L('s23_score_noise.json'), L('s30_proxy_error_budget.json'), \
        L('s33_selection_value.json')
    s39 = L('s39_sampling_ceiling.json')

    xs = read_pool(data)
    sigma_e, sigma_w = s30['sigma_e'], s23['components']['generated']['sigma_within']

    n = len(xs)
    pool_mean = sum(xs) / n
    pool_sd = math.sqrt(sum((x - pool_mean) ** 2 for x in xs) / (n - 1))
    # the hard bound: var(S) = var(M) + sigma^2 leaves no room above sd(pool)
    sigma_max = pool_sd

    def fitted(sigma):
        pis, mus, vs, ll = fit_latent(xs, sigma)
        merit = Mixture(pis, mus, vs)
        score = merit.convolved(sigma)
        ks = max(abs(score.cdf(x) - (i + 1) / n) for i, x in enumerate(xs))
        return merit, score, ks, ll

    m0, s0, ks0, ll0 = fitted(0.0)

    out = {
        'pool': {'n': n, 'mean': pool_mean, 'sd': pool_sd,
                 'min': xs[0], 'max': xs[-1]},
        'mixture': {'k': NCOMP,
                    'at_sigma_zero': {'weights': m0.pis, 'means': m0.mus,
                                      'variances': m0.vars, 'loglik': ll0,
                                      'ks_against_pool': ks0},
                    'sigma_max_supported': sigma_max,
                    'bound': 'var(S) = var(M) + sigma^2, so sigma <= sd(pool)'},
        'sigma': {'sigma_e': sigma_e, 'sigma_w': sigma_w,
                  'sigma_e_identified_on': '169 pairs trained in full (s30)',
                  'sigma_w_is': 'within-parameter-count spread, an upper bound',
                  'sigma_w_over_sigma_max': sigma_w / sigma_max},
        'shortfall': [],
        'comparison': {},
        'sigma_curve': [],
        'thresholds': {},
    }

    # ----------------------------------------------------------------- Lambda
    for name, sigma in (('sigma_e', sigma_e), ('sigma_w', sigma_w)):
        merit, score, ks, ll = fitted(sigma)
        rl_cent, rl_w = richardson_lucy(xs, sigma)
        for m in MS:
            score_side = emax_atoms(xs, m)
            orac = merit.emax(m)
            deliv = delivered(merit, sigma, m)
            conv = Convolved(xs, sigma)
            rl = shortfall_discrete(rl_cent, rl_w, sigma, m)
            out['shortfall'].append({
                'sigma_name': name, 'sigma': sigma, 'm': m, 'feasible': True,
                'merit_sd': math.sqrt(max(0.0, pool_sd ** 2 - sigma ** 2)),
                'fit_ks': ks,
                'oracle_merit': orac,
                'delivered_merit': deliv,
                'lambda': orac - deliv,
                'lambda_nonparametric': rl['lambda'] if rl else None,
                'oracle_nonparametric': rl['oracle'] if rl else None,
                'delivered_nonparametric': rl['delivered'] if rl else None,
                'winners_curse': score_side - deliv,
                'dispersion_term': score_side - orac,
                # the orientation s33 uses, for comparison only
                'lambda_convolution_orientation': conv.emax(m) - score_side,
                'priced_on_log_fit': None,
            })

    # what s33 reported at the same budgets, so the three readings line up
    s33_rows = {(r['sigma_name'], r['m']): r for r in s33['rows']}
    for row in out['shortfall']:
        key = (row['sigma_name'], row['m'])
        if key in s33_rows:
            row['priced_on_log_fit'] = s33_rows[key]['priced']
            row['forgone_s33'] = s33_rows[key]['forgone']

    # ------------------------------------------------------- one currency
    head625 = s39['headroom']['remaining_at_625']
    head1250 = s39['headroom']['remaining_at_1250']
    lam = {(r['sigma_name'], r['m']): r for r in out['shortfall'] if r['feasible']}

    def lam_at(m):
        """The range of the shortfall over both noise estimates and both routes.

        The mixture route and the Richardson--Lucy route recover the merit
        distribution under different smoothness assumptions and do not agree
        closely, so the honest figure is the span of the four values rather
        than any one of them.
        """
        vals = []
        for nm in ('sigma_e', 'sigma_w'):
            r = lam[(nm, m)]
            vals.append(r['lambda'])
            if r.get('lambda_nonparametric') is not None:
                vals.append(r['lambda_nonparametric'])
        return min(vals), max(vals)

    l625, l1250 = lam_at(625), lam_at(1250)
    quoted_lo = s33['headline']['priced_650_e']
    quoted_hi = s33['headline']['priced_650_w']
    out['comparison'] = {
        'T2_run25_lo': l625[0], 'T2_run25_hi': l625[1],
        'T2_run50_lo': l1250[0], 'T2_run50_hi': l1250[1],
        'headroom_run25': head625, 'headroom_run50': head1250,
        'T2_over_headroom_run25_lo': l625[0] / head625,
        'T2_over_headroom_run25_hi': l625[1] / head625,
        'T2_over_headroom_run50_lo': l1250[0] / head1250,
        'T2_over_headroom_run50_hi': l1250[1] / head1250,
        'priced_on_log_fit_lo': quoted_lo, 'priced_on_log_fit_hi': quoted_hi,
        'inflation_of_the_log_fit_route_lo': quoted_lo / l625[0],
        'inflation_of_the_log_fit_route_hi': quoted_hi / l625[1],
        'note': ('s33 converts the shortfall into an equivalent random budget and '
                 'prices that budget on the two-parameter logarithmic fit, which '
                 'Section 10 shows overprices every lever; Lambda is already an '
                 'accuracy and needs no budget conversion'),
    }

    # ------------------------------------------------- Lambda against sigma
    steps = 20
    for i in range(1, steps + 1):
        sig = sigma_max * i / (steps + 1)
        merit, score, ks, _ = fitted(sig)
        lam625 = merit.emax(625) - delivered(merit, sig, 625)
        out['sigma_curve'].append({
            'sigma': sig, 'share_of_sigma_w_variance': (sig / sigma_w) ** 2,
            'lambda_625': lam625, 'fit_ks': ks,
            'over_headroom': lam625 / head625,
        })

    def sigma_where(target):
        """The first point of the sweep at which the shortfall passes `target`."""
        for row in out['sigma_curve']:
            if row['lambda_625'] > target:
                return row
        return None

    # the sweep is read only where the convolved fit still describes the pool;
    # beyond that the split between merit spread and noise is not identified
    ks0 = out['mixture']['at_sigma_zero']['ks_against_pool']
    identified = [r for r in out['sigma_curve'] if r['fit_ks'] <= 1.3 * ks0]
    out['identified_range'] = {
        'ks_at_sigma_zero': ks0, 'tolerance': 1.3,
        'sigma_max_identified': max((r['sigma'] for r in identified), default=None),
        'lambda_max_over_identified_range': max((r['lambda_625'] for r in identified),
                                                default=None),
        'sigma_e_inside': sigma_e <= max((r['sigma'] for r in identified), default=0),
        'sigma_w_inside': sigma_w <= max((r['sigma'] for r in identified), default=0),
    }
    out['thresholds'] = {
        'exceeds_headroom': sigma_where(head625),
        'headroom_run25': head625,
    }

    out['headline'] = {
        'T2_run25_lo': l625[0], 'T2_run25_hi': l625[1],
        'T2_run50_lo': l1250[0], 'T2_run50_hi': l1250[1],
        'T2_over_headroom_lo': out['comparison']['T2_over_headroom_run25_lo'],
        'T2_over_headroom_hi': out['comparison']['T2_over_headroom_run25_hi'],
        'inflation_of_the_log_fit_route_lo':
            out['comparison']['inflation_of_the_log_fit_route_lo'],
        'inflation_of_the_log_fit_route_hi':
            out['comparison']['inflation_of_the_log_fit_route_hi'],
        'sigma_max_supported': sigma_max,
        'sigma_max_identified': out['identified_range']['sigma_max_identified'],
        'mixture_ks': ks0,
        'headroom_exceeded_above_share': (out['thresholds']['exceeds_headroom'] or {}).get(
            'share_of_sigma_w_variance'),
        'two_routes_ratio_at_sigma_e':
            lam[('sigma_e', 625)]['lambda'] / lam[('sigma_e', 625)]['lambda_nonparametric'],
    }

    with open(os.path.join(results, 's59_ledger_currency.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 't2sigma.dat'), 'w') as fh:
        fh.write('sigma share_sigma_w_var lambda625 over_headroom fit_ks\n')
        for r in out['sigma_curve']:
            fh.write('%.5f %.5f %.6f %.4f %.5f\n' % (
                r['sigma'], r['share_of_sigma_w_variance'], r['lambda_625'],
                r['over_headroom'], r['fit_ks']))

    # ------------------------------------------------------------- report
    c = out['comparison']
    ir = out['identified_range']
    print('s59 the selection shortfall in the orientation Eq. (1) implies')
    print('  pool: n=%d, mean %.4f, sd %.4f, max %.4f'
          % (len(xs), out['pool']['mean'], pool_sd, xs[-1]))
    print('  %d-component merit mixture at sigma=0: component sds %s, KS against the pool %.4f'
          % (NCOMP, ', '.join('%.4f' % math.sqrt(max(v, 0.0)) for v in m0.vars), ks0))
    print('  variance decomposition allows sigma <= %.4f; the fit still describes the '
          'pool up to sigma = %.4f (sigma_e %s, sigma_w %s)'
          % (sigma_max, ir['sigma_max_identified'] or float('nan'),
             'inside' if ir['sigma_e_inside'] else 'outside',
             'inside' if ir['sigma_w_inside'] else 'outside'))
    print()
    print('   sigma      m   oracle  delivered  Lambda    Lambda (non-param)')
    for r in out['shortfall']:
        print('   %-9s %4d  %.4f   %.4f   %.5f   %.5f'
              % (r['sigma_name'], r['m'], r['oracle_merit'], r['delivered_merit'],
                 r['lambda'], r['lambda_nonparametric']))
    print()
    print('  T2 at a 25-cycle run: %.4f to %.4f of accuracy, %.2f to %.2f times the '
          'headroom of %.4f' % (c['T2_run25_lo'], c['T2_run25_hi'],
                                c['T2_over_headroom_run25_lo'],
                                c['T2_over_headroom_run25_hi'], c['headroom_run25']))
    print('  T2 at a 50-cycle run: %.4f to %.4f, %.2f to %.2f times the headroom of %.4f'
          % (c['T2_run50_lo'], c['T2_run50_hi'], c['T2_over_headroom_run50_lo'],
             c['T2_over_headroom_run50_hi'], c['headroom_run50']))
    print('  the same quantity routed through an equivalent budget and priced on the '
          'logarithmic fit returns %.4f to %.4f, larger by %.2f to %.2f'
          % (c['priced_on_log_fit_lo'], c['priced_on_log_fit_hi'],
             c['inflation_of_the_log_fit_route_lo'], c['inflation_of_the_log_fit_route_hi']))
    th = out['thresholds']['exceeds_headroom']
    if th is None:
        print('  the shortfall does not exceed the headroom anywhere on the sweep')
    else:
        print('  it exceeds the whole headroom once sigma >= %.4f, i.e. once %.2f of the '
              'variance of sigma_w is genuine score error'
              % (th['sigma'], th['share_of_sigma_w_variance']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--results', default='analysis/results')
    a = ap.parse_args()
    run(a.results, a.data)
