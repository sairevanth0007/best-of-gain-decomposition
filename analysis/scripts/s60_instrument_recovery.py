#!/usr/bin/env python3
"""Do the instruments recover a quantity whose value is known?

Every price in this article's ledger is produced by one of the instruments of
Section 12, and each instrument is validated in the article the only way a
single testbed allows: against another instrument, on the same pipeline.  Two
estimates agreeing is weaker than either being right, and a reader deciding
whether to apply these instruments to a loop of their own is entitled to ask
the question a second pipeline cannot answer either -- whether the estimator
returns the truth when the truth is known.

This script answers it by construction.  It builds generate--score--fine-tune
loops in which the merit distribution, the score's error scale, the proposal's
upper endpoint and the worth of every term are set by hand, so each quantity
the instruments estimate has a value that is known exactly or to Monte Carlo
error.  It then runs *the article's own estimator functions*, imported from the
scripts that ship with it, on the simulated logs alone, and reports the bias of
each.  Nothing here reads the pipeline's data: the loops are synthetic and the
truth is an input.

Four blocks.

**1. Recovery under the identity's assumptions.**  Loops that satisfy (A1) to
(A3): candidates exchangeable from a fixed bounded F, score equal to merit plus
independent normal error.  Five instruments are scored against their truth --
the upper endpoint (s39's generalised Pareto fit), the score's error scale
(s23's variance decomposition), the best-of-n conversion of a throughput gain
(s42), the selection shortfall (the integral of s59), and the record count of a
fixed sampler (s5).

**2. The repeat key, which is the article's own weakest estimator.**  s23 reads
the score's error scale off the spread within groups of equal parameter count.
Candidates of equal size are distinct architectures whose merits genuinely
differ, so the groups are not replicates and the estimate carries that genuine
spread as if it were error.  Here the within-group merit spread tau is set by
hand and the estimator is run over a sweep of tau/sigma, which turns the
article's caveat into a measured inflation curve: the prediction
sigma_hat^2 = sigma^2 + tau^2 is checked, and the sweep says how much of
sigma_w the repeat key can be contributing at any assumed tau.

**3. Where the assumptions fail.**  (A2) is violated by letting the proposal
drift across cycles, which is what a loop that fine-tunes its own generator
does by construction, and (A3) by giving the score an error whose scale and
location depend on merit.  Each instrument is rerun over a sweep of the
violation and its error reported, so the identity's assumptions can be read as
a tolerance rather than a precondition.

**4. The two decisions.**  The stopping rule of Section 8 (s45's firing
function) is run on detector series with a known turning point, and the
prediction and confidence intervals of Section 4.3 on runs with a known
between-run variance, so the claimed distribution-free risk and the claimed
coverage are checked against the frequencies they assert.

Reads nothing.  Writes analysis/results/s60_instrument_recovery.json and
data/recovery.dat.  Pure Python and a fixed seed, so it reproduces exactly.

Used in Section 4.4 (sec:recovery), Table "recovery" and Figure "fig_recovery".
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# the article's own estimators, imported rather than reimplemented
from lib_stats import mean_ci_t, t_crit, betainc
import importlib.util


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_s5 = _load('s5_record_test')
_s23 = _load('s23_score_noise')
_s39 = _load('s39_sampling_ceiling')
_s42 = _load('s42_throughput_bestofn')
_s45 = _load('s45_conformal_stop')
_s59 = _load('s59_ledger_currency')

SEED = 20261205
NPOOL = 2418         # the size of the article's own candidate pool
NREP = 150           # synthetic loops per cell
GRID_TRUTH = 1400    # quadrature grid for the quantities the truth supplies
M_OP = 625           # the operating point of a 25-cycle run


# --------------------------------------------------------------------------
# the synthetic loop: a merit distribution with a known finite endpoint

class Truth:
    """Merit is a + (omega - a) * Beta(alpha, beta); the endpoint is exact.

    The shape is chosen to resemble the article's own pool -- a long lower tail
    and a short upper one -- so the estimators are exercised in the regime they
    are applied in, not on a convenient distribution.

    Every quantity the instruments are scored against is computed from this
    model by quadrature rather than simulated, so the truth carries no Monte
    Carlo error of its own and the comparison measures the estimator alone.
    Drawing a candidate uses a precomputed quantile table, which is what makes
    the simulated logs affordable in pure Python.
    """

    QGRID = 4096

    def __init__(self, a=0.10, omega=0.72, alpha=5.0, beta=2.2):
        self.a, self.omega, self.alpha, self.beta = a, omega, alpha, beta
        self._lognorm = (math.lgamma(alpha + beta) - math.lgamma(alpha)
                         - math.lgamma(beta))
        self._q = self._quantile_table()

    # ---- the model, on the unit interval and then scaled
    def _ucdf(self, u):
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        return betainc(self.alpha, self.beta, u)

    def _updf(self, u):
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return math.exp(self._lognorm + (self.alpha - 1) * math.log(u)
                        + (self.beta - 1) * math.log1p(-u))

    def cdf(self, x):
        return self._ucdf((x - self.a) / (self.omega - self.a))

    def pdf(self, x):
        return self._updf((x - self.a) / (self.omega - self.a)) / (self.omega - self.a)

    def _quantile_table(self):
        """Quantiles on a uniform probability grid, by bisection on the CDF."""
        qs = []
        for i in range(self.QGRID + 1):
            p = i / self.QGRID
            lo, hi = 0.0, 1.0
            for _ in range(42):
                mid = 0.5 * (lo + hi)
                if self._ucdf(mid) < p:
                    lo = mid
                else:
                    hi = mid
            qs.append(self.a + (self.omega - self.a) * 0.5 * (lo + hi))
        return qs

    def draw(self, rng):
        p = rng.random() * self.QGRID
        i = int(p)
        if i >= self.QGRID:
            return self._q[self.QGRID]
        f = p - i
        return self._q[i] + f * (self._q[i + 1] - self._q[i])

    def mean(self):
        return self.a + (self.omega - self.a) * self.alpha / (self.alpha + self.beta)

    def shifted(self, delta):
        """The same shape moved by `delta`, sharing the quantile table.

        Drift is a pure location shift here, so rebuilding the table for every
        cycle would cost far more than the simulation it serves.
        """
        other = object.__new__(Truth)
        other.a, other.omega = self.a + delta, self.omega + delta
        other.alpha, other.beta = self.alpha, self.beta
        other._lognorm = self._lognorm
        other._q = [q + delta for q in self._q]
        return other

    def emax(self, n, rng=None, grid=4000):
        """E[max of n draws], by quadrature: omega - integral of F^n."""
        h = (self.omega - self.a) / grid
        tot, prev = 0.0, self.cdf(self.a) ** n
        for i in range(1, grid + 1):
            cur = self.cdf(self.a + i * h) ** n
            tot += 0.5 * (prev + cur) * h
            prev = cur
        return self.omega - tot


def score_of(m, sigma, rng, a3_scale=0.0, a3_shift=0.0, centre=0.5):
    """S = M + eps.  a3_scale and a3_shift break (A3) in the two ways it breaks.

    a3_scale makes the error's scale depend on merit (heteroscedastic score),
    a3_shift makes its mean depend on merit (a score that compresses or
    stretches merit differences).  Both are zero in block 1.
    """
    sd = sigma * (1.0 + a3_scale * (m - centre) / max(centre, 1e-9))
    sd = max(sd, 1e-6)
    return m + a3_shift * (m - centre) + rng.gauss(0.0, sd)


# --------------------------------------------------------------------------
# block 1: recovery under (A1)-(A3)

def recover_endpoint(truth, rng, reps=NREP, n=NPOOL, ks=(100, 200, 400),
                     mle_at=200, mle_reps=25):
    """s39's generalised Pareto endpoint, against the known omega."""
    rows = []
    for k in ks:
        est_m, est_l = [], []
        for i in range(reps):
            xs = sorted(truth.draw(rng) for _ in range(n))
            fm = _s39.gpd_moment(xs, k)
            if fm:
                est_m.append(_s39.endpoint(*fm))
            # the profile maximum likelihood is far dearer than the moment
            # estimator, so it is run on a subset of the same pools
            if k == mle_at and i < mle_reps:
                fl = _s39.gpd_mle(xs, k)
                if fl:
                    est_l.append(_s39.endpoint(*fl))
        fin_m = [e for e in est_m if e != float('inf')]
        fin_l = [e for e in est_l if e != float('inf')]
        rows.append({
            'k': k, 'truth': truth.omega, 'mle_computed': k == mle_at,
            'moment_median': _median(fin_m), 'moment_bounded_share': len(fin_m) / max(1, len(est_m)),
            'mle_reps': mle_reps if k == mle_at else 0,
            'mle_median': _median(fin_l) if fin_l else None,
            'mle_bounded_share': (len(fin_l) / len(est_l)) if est_l else None,
            'moment_rel_bias': (_median(fin_m) / truth.omega - 1.0) if fin_m else None,
            'mle_rel_bias': (_median(fin_l) / truth.omega - 1.0) if fin_l else None,
            'moment_iqr': _iqr(fin_m), 'mle_iqr': _iqr(fin_l),
        })
    return rows


def recover_sigma(truth, rng, sigma, tau, reps=60, n=NPOOL, per_group=4):
    """s23's variance decomposition, against the known sigma.

    Each group is one value of the repeat key.  tau is the standard deviation of
    merit *within* a group: tau = 0 makes the key a true replicate key, tau > 0
    is the article's own situation, where candidates of equal parameter count
    are distinct architectures.
    """
    out = []
    for _ in range(reps):
        pool = []
        g = 0
        while len(pool) < n:
            g += 1
            base = truth.draw(rng)
            for _ in range(per_group):
                m = base + (rng.gauss(0.0, tau) if tau > 0 else 0.0)
                pool.append((g, score_of(m, sigma, rng)))
        d = _s23._oneway(pool[:n])
        if d:
            out.append(d['sigma_within'])
    est = _median(out)
    return {'sigma_true': sigma, 'tau': tau, 'tau_over_sigma': tau / sigma,
            'sigma_hat': est, 'ratio': est / sigma,
            'predicted': math.sqrt(sigma ** 2 + tau ** 2),
            'predicted_ratio': math.sqrt(sigma ** 2 + tau ** 2) / sigma,
            'rel_error_against_prediction':
                est / math.sqrt(sigma ** 2 + tau ** 2) - 1.0}


def recover_throughput(truth, rng, n0=325, n1=625, reps=NREP):
    """s42's best-of-n conversion of a supply gain, against the known truth."""
    truth_gain = truth.emax(n1) - truth.emax(n0)
    ests = []
    for _ in range(reps):
        pool = sorted(truth.draw(rng) for _ in range(NPOOL))
        ests.append(_s42.exp_max(pool, n1) - _s42.exp_max(pool, n0))
    est = _median(ests)
    return {'n_from': n0, 'n_to': n1, 'truth': truth_gain, 'estimate': est,
            'abs_error': est - truth_gain,
            'rel_error': est / truth_gain - 1.0 if truth_gain else None,
            'iqr': _iqr(ests)}


def lambda_truth(truth, sigma, rng=None, m=M_OP, reps=None,
                 a3_scale=0.0, a3_shift=0.0, grid=1400, sgrid=1100):
    """E[max M] - E[M at argmax S], by quadrature on the known model.

    The score of a candidate of merit x has mean x + a3_shift * (x - centre)
    and standard deviation sigma * (1 + a3_scale * (x - centre)/centre), which
    is the same error law `score_of` draws from.  Both halves are integrals
    over the known merit density, so the truth has no Monte Carlo error.
    """
    centre = truth.mean()
    h = (truth.omega - truth.a) / grid
    pts = [truth.a + i * h for i in range(grid + 1)]
    dens = [truth.pdf(x) for x in pts]
    norm = sum(dens) * h or 1.0
    dens = [d / norm for d in dens]
    mu = [x + a3_shift * (x - centre) for x in pts]
    sd = [max(sigma * (1.0 + a3_scale * (x - centre) / max(centre, 1e-9)), 1e-6)
          for x in pts]

    oracle = truth.emax(m)

    slo = min(mu) - 6 * max(sd)
    shi = max(mu) + 6 * max(sd)
    sh = (shi - slo) / sgrid
    fs, post = [], []
    for j in range(sgrid + 1):
        s = slo + j * sh
        nf, nm = 0.0, 0.0
        for x, d, m_, sd_ in zip(pts, dens, mu, sd):
            z = (s - m_) / sd_
            if z * z > 100.0:
                continue
            kv = d * math.exp(-0.5 * z * z) / sd_
            nf += kv
            nm += kv * x
        fs.append(nf * h)
        post.append(nm / nf if nf > 0 else 0.0)
    tot = sum(fs) * sh or 1.0
    fs = [f / tot for f in fs]
    cdf = [0.0] * (sgrid + 1)
    for j in range(1, sgrid + 1):
        cdf[j] = cdf[j - 1] + 0.5 * (fs[j - 1] + fs[j]) * sh
    last = cdf[sgrid] or 1.0
    cdf = [c / last for c in cdf]

    deliv = 0.0
    for j in range(sgrid + 1):
        wq = 0.5 * sh if j in (0, sgrid) else sh
        deliv += m * fs[j] * (cdf[j] ** (m - 1)) * post[j] * wq
    return oracle - deliv, oracle, deliv


def recover_lambda(truth, rng, sigma, m=M_OP, a3_scale=0.0, a3_shift=0.0):
    """s59's selection integral, run on a logged pool, against the MC truth."""
    lam_true, orac_true, deliv_true = lambda_truth(
        truth, sigma, rng, m, a3_scale=a3_scale, a3_shift=a3_shift)
    xs = sorted(score_of(truth.draw(rng), sigma, rng, a3_scale, a3_shift,
                         truth.mean()) for _ in range(NPOOL))
    pis, mus, vs, _ = _s59.fit_latent(xs, sigma)
    merit = _s59.Mixture(pis, mus, vs)
    lam_hat = merit.emax(m) - _s59.delivered(merit, sigma, m)
    return {'sigma': sigma, 'm': m, 'a3_scale': a3_scale, 'a3_shift': a3_shift,
            'truth': lam_true, 'estimate': lam_hat,
            'abs_error': lam_hat - lam_true,
            'rel_error': lam_hat / lam_true - 1.0 if lam_true else None,
            'oracle_truth': orac_true, 'delivered_truth': deliv_true}


def recover_records(truth, rng, cycles=25, per_cycle=25, reps=1200):
    """s5's record count against a fixed sampler's expectation, H_T."""
    exp_truth = _s5.harmonic(cycles)
    counts = []
    for _ in range(reps):
        best = -1e9
        c = 0
        seq = []
        for _ in range(cycles):
            b = max(truth.draw(rng) for _ in range(per_cycle))
            seq.append(b)
        c = len(_s5.records(seq))
        counts.append(c)
    mean = sum(counts) / len(counts)
    sd = math.sqrt(sum((c - mean) ** 2 for c in counts) / (len(counts) - 1))
    return {'cycles': cycles, 'expected_fixed_sampler': exp_truth,
            'simulated_mean': mean, 'simulated_sd': sd,
            'abs_error': mean - exp_truth,
            'rel_error': mean / exp_truth - 1.0}


# --------------------------------------------------------------------------
# block 3: drift, which breaks (A2)

def drift_effect(rng, deltas=(0.0, 0.002, 0.005, 0.010, 0.020), cycles=25,
                 per_cycle=25, reps=80, k=200):
    """Each instrument's error when the proposal drifts by delta per cycle."""
    rows = []
    base = Truth()
    for d in deltas:
        ends, slopes, recs = [], [], []
        for _ in range(reps):
            pool, seq = [], []
            for t in range(cycles):
                tr = base.shifted(d * t)
                cyc = [tr.draw(rng) for _ in range(per_cycle)]
                pool.extend(cyc)
                seq.append(max(cyc))
            xs = sorted(pool)
            fm = _s39.gpd_moment(xs, min(k, len(xs) // 4))
            if fm:
                e = _s39.endpoint(*fm)
                if e != float('inf'):
                    ends.append(e)
            recs.append(len(_s5.records(seq)))
        omega_end = base.omega + d * (cycles - 1)
        rows.append({
            'delta_per_cycle': d,
            'omega_first_cycle': base.omega, 'omega_last_cycle': omega_end,
            'endpoint_median': _median(ends),
            'endpoint_rel_bias_against_last': (_median(ends) / omega_end - 1.0) if ends else None,
            'records_mean': sum(recs) / len(recs),
            'records_expected_fixed': _s5.harmonic(cycles),
            'records_excess': sum(recs) / len(recs) - _s5.harmonic(cycles),
        })
    return rows


# --------------------------------------------------------------------------
# block 4: the two decisions

def stopping_risk(rng, reps=3000, cycles=50, threshold=2.0, confirm=1,
                  runs_fitted=6):
    """How often the rule fires before a run's own minimum, against 1/(r+1).

    The detector is built to rise monotonically through a turning point placed
    at random, with noise, which is the shape Section 8 measures; the bound
    being checked is distribution-free and asserts a risk of at most
    1/(runs_fitted + 1).
    """
    early = 0
    late = []
    for _ in range(reps):
        turn = rng.randint(15, 38)
        series = []
        for t in range(1, cycles + 1):
            # a ratio that crosses the threshold at the turning point
            series.append(threshold * (t / turn) ** 0.45 + rng.gauss(0, 0.02))
        fire = _s45._first_firing(series, threshold, confirm)
        if fire is None:
            continue
        if fire < turn:
            early += 1
        else:
            late.append(fire - turn)
    bound = 1.0 / (runs_fitted + 1)
    return {'reps': reps, 'threshold': threshold, 'confirmations': confirm,
            'runs_the_bound_assumes': runs_fitted,
            'claimed_bound': bound,
            'measured_early_rate': early / reps,
            'bound_holds': early / reps <= bound,
            'median_cycles_late': _median([float(x) for x in late])}


def interval_coverage(rng, reps=1500, runs=12, between=0.012, within=0.006):
    """Prediction interval against confidence interval, leaving one run out."""
    cov_pred, cov_conf, n = 0, 0, 0
    for _ in range(reps):
        mu = rng.gauss(0.0, 1.0) * 0.0
        vals = [mu + rng.gauss(0, between) + rng.gauss(0, within) for _ in range(runs)]
        for i in range(runs):
            rest = vals[:i] + vals[i + 1:]
            k = len(rest)
            mean = sum(rest) / k
            sd = math.sqrt(sum((v - mean) ** 2 for v in rest) / (k - 1))
            tc = t_crit(k - 1)
            # the interval for one further run, and the interval for the mean
            half_pred = tc * sd * math.sqrt(1.0 + 1.0 / k)
            half_conf = tc * sd / math.sqrt(k)
            if abs(vals[i] - mean) <= half_pred:
                cov_pred += 1
            if abs(vals[i] - mean) <= half_conf:
                cov_conf += 1
            n += 1
    return {'reps': reps, 'runs': runs, 'folds': n, 'nominal': 0.95,
            'prediction_interval_coverage': cov_pred / n,
            'confidence_interval_coverage': cov_conf / n,
            'ratio': (cov_pred / n) / (cov_conf / n)}


# --------------------------------------------------------------------------

def _median(v):
    if not v:
        return float('nan')
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _iqr(v):
    if len(v) < 4:
        return float('nan')
    s = sorted(v)
    return s[int(0.75 * len(s))] - s[int(0.25 * len(s))]


def run(results='analysis/results', data='data'):
    rng = random.Random(SEED)
    truth = Truth()

    out = {'seed': SEED, 'truth': {'merit': 'a + (omega-a) Beta(alpha,beta)',
                                   'a': truth.a, 'omega': truth.omega,
                                   'alpha': truth.alpha, 'beta': truth.beta,
                                   'mean': truth.mean(), 'pool_size': NPOOL,
                                   'operating_point': M_OP}}

    # ---- block 1
    out['endpoint'] = recover_endpoint(truth, rng)
    out['throughput'] = recover_throughput(truth, rng)
    out['records'] = recover_records(truth, rng)
    out['shortfall'] = [recover_lambda(truth, rng, s) for s in (0.02, 0.04, 0.06)]

    # ---- block 2: the repeat key
    out['repeat_key'] = [recover_sigma(truth, rng, 0.04, tau)
                         for tau in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06)]

    # ---- block 3: the assumptions as a tolerance
    out['drift_A2'] = drift_effect(rng)
    out['score_bias_A3'] = [
        recover_lambda(truth, rng, 0.04, a3_scale=sc, a3_shift=sh)
        for sc, sh in ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0),
                       (0.0, -0.10), (0.0, -0.25), (0.0, 0.10))]

    # ---- block 4: the two decisions
    out['stopping'] = stopping_risk(rng)
    out['intervals'] = interval_coverage(rng)

    # ---- headline
    best_end = min((r for r in out['endpoint'] if r['moment_rel_bias'] is not None),
                   key=lambda r: abs(r['moment_rel_bias']))
    out['headline'] = {
        'endpoint_best_k': best_end['k'],
        'endpoint_rel_bias': best_end['moment_rel_bias'],
        'endpoint_bounded_share': best_end['moment_bounded_share'],
        'throughput_rel_error': out['throughput']['rel_error'],
        'records_rel_error': out['records']['rel_error'],
        'shortfall_max_abs_rel_error': max(abs(r['rel_error']) for r in out['shortfall']),
        'repeat_key_inflation_at_tau_equals_sigma':
            next(r['ratio'] for r in out['repeat_key'] if abs(r['tau_over_sigma'] - 1.0) < 1e-9),
        'repeat_key_prediction_max_rel_error':
            max(abs(r['rel_error_against_prediction']) for r in out['repeat_key']),
        'drift_endpoint_bias_at_002': next(
            r['endpoint_rel_bias_against_last'] for r in out['drift_A2']
            if abs(r['delta_per_cycle'] - 0.002) < 1e-12),
        'drift_records_excess_at_002': next(
            r['records_excess'] for r in out['drift_A2']
            if abs(r['delta_per_cycle'] - 0.002) < 1e-12),
        'a3_shift_worst_rel_error': max(
            abs(r['rel_error']) for r in out['score_bias_A3'] if r['rel_error'] is not None),
        'stopping_measured_early_rate': out['stopping']['measured_early_rate'],
        'stopping_claimed_bound': out['stopping']['claimed_bound'],
        'prediction_interval_coverage': out['intervals']['prediction_interval_coverage'],
        'confidence_interval_coverage': out['intervals']['confidence_interval_coverage'],
        'interval_ratio': out['intervals']['ratio'],
    }

    with open(os.path.join(results, 's60_instrument_recovery.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'recovery.dat'), 'w') as fh:
        fh.write('instrument truth estimate rel_error\n')
        fh.write('endpoint %.5f %.5f %.5f\n' % (truth.omega, best_end['moment_median'],
                                                best_end['moment_rel_bias']))
        fh.write('throughput %.5f %.5f %.5f\n' % (out['throughput']['truth'],
                 out['throughput']['estimate'], out['throughput']['rel_error']))
        fh.write('records %.5f %.5f %.5f\n' % (out['records']['expected_fixed_sampler'],
                 out['records']['simulated_mean'], out['records']['rel_error']))
        for r in out['shortfall']:
            fh.write('shortfall_s%.2f %.5f %.5f %.5f\n'
                     % (r['sigma'], r['truth'], r['estimate'], r['rel_error']))
        fh.write('\n# the repeat key: within-group merit spread read as score error\n')
        fh.write('# tau_over_sigma sigma_hat_over_sigma predicted_ratio\n')
        for r in out['repeat_key']:
            fh.write('# %.2f %.4f %.4f\n' % (r['tau_over_sigma'], r['ratio'],
                                             r['predicted_ratio']))

    # ------------------------------------------------------------- report
    h = out['headline']
    print('s60 the instruments against a truth that is known by construction')
    print('  merit a + (omega-a) Beta(%.1f, %.1f) on [%.2f, %.2f], pool of %d, operating point %d'
          % (truth.alpha, truth.beta, truth.a, truth.omega, NPOOL, M_OP))
    print()
    print('  block 1, under (A1)-(A3)')
    for r in out['endpoint']:
        print('    endpoint k=%-4d moment %.4f (%+.1f%% of %.4f, bounded in %.0f%% of fits), '
              'mle %s' % (r['k'], r['moment_median'], 100 * (r['moment_rel_bias'] or 0),
                          r['truth'], 100 * r['moment_bounded_share'],
                          ('%.4f' % r['mle_median']) if r['mle_median'] else '   -  '))
    t = out['throughput']
    print('    throughput  truth %+.5f, s42 estimate %+.5f (%+.1f%%)'
          % (t['truth'], t['estimate'], 100 * t['rel_error']))
    rr = out['records']
    print('    records     expected %.3f, simulated %.3f (%+.1f%%)'
          % (rr['expected_fixed_sampler'], rr['simulated_mean'], 100 * rr['rel_error']))
    for r in out['shortfall']:
        print('    shortfall   sigma %.2f: truth %.5f, s59 estimate %.5f (%+.1f%%)'
              % (r['sigma'], r['truth'], r['estimate'], 100 * r['rel_error']))
    print()
    print('  block 2, the repeat key when groups are not replicates')
    print('    tau/sigma  sigma_hat/sigma  sqrt(1+(tau/sigma)^2)  error against it')
    for r in out['repeat_key']:
        print('      %.2f        %.3f            %.3f               %+.1f%%'
              % (r['tau_over_sigma'], r['ratio'], r['predicted_ratio'],
                 100 * r['rel_error_against_prediction']))
    print()
    print('  block 3, the assumptions as a tolerance')
    for r in out['drift_A2']:
        print('    drift %.3f/cycle: endpoint %+.1f%% of the last cycle\'s omega, '
              'records %+.2f above a fixed sampler'
              % (r['delta_per_cycle'], 100 * (r['endpoint_rel_bias_against_last'] or 0),
                 r['records_excess']))
    for r in out['score_bias_A3']:
        print('    score bias scale %+.2f shift %+.2f: shortfall %+.1f%%'
              % (r['a3_scale'], r['a3_shift'], 100 * (r['rel_error'] or 0)))
    print()
    print('  block 4, the two decisions')
    s = out['stopping']
    print('    stopping: fires early in %.3f of %d runs, against a claimed bound of %.3f -- %s'
          % (s['measured_early_rate'], s['reps'], s['claimed_bound'],
             'holds' if s['bound_holds'] else 'VIOLATED'))
    i = out['intervals']
    print('    intervals over %d folds: prediction %.3f, confidence %.3f, ratio %.2f '
          '(nominal %.2f)' % (i['folds'], i['prediction_interval_coverage'],
                              i['confidence_interval_coverage'], i['ratio'], i['nominal']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--results', default='analysis/results')
    a = ap.parse_args()
    run(a.results, a.data)
