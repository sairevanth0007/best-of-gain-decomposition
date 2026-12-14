#!/usr/bin/env python3
"""The identity when its two working assumptions fail, and what that costs here.

Proposition 3.1 is proved under (A1) to (A3), and two of the three are open to
the obvious objection.  (A2) asks that candidates be exchangeable draws from
one fixed proposal F, which a loop that fine-tunes its own generator violates
by construction -- changing F is the whole point of the fine-tuning.  (A3) asks
that the score be merit plus an error independent of merit, and Section 7.4
measures a displacement of 0.058 in the one contrast available, so the error is
not mean-independent of merit either.

Section 3.3 of the article states the two relaxations that answer this, and
each has a definite direction rather than merely a caveat.  This script is
their numerical companion: it evaluates, on the article's own pool, how much
the relaxations move the quantities the ledger quotes.

**(A2) relaxed: a proposal that changes every cycle.**  If cycle t draws n_t
candidates from its own F_t, then the law of the reported maximum is
prod_t F_t(x)^{n_t}, so the reported quantity is still a function of the supply,
the proposals and the error scale alone -- exhaustiveness survives word for
word, with F a sequence rather than a point.  What changes is the *estimate*:
the exchange rate of Section 6 is read off the pooled candidate pool, which
estimates the mixture Fbar = sum_t (n_t/N) F_t, and the weighted geometric mean
of the F_t never exceeds their weighted arithmetic mean, so

    prod_t F_t(x)^{n_t}  <=  Fbar(x)^N  for every x,

which makes the true maximum stochastically at least as large as the pooled
pool implies.  The pooled estimate of E_N is therefore a *lower* bound under
drift of any shape, and the headroom it reports an upper bound: drift cannot
make the article's prices too large by this route, only too small.  The block
below evaluates the gap at the drift the design actually measured -- the
half-to-half change in the per-cycle best accuracy, +0.0006 with an interval of
-0.0195 to +0.0207 -- and at twice its upper end.

**(A3) relaxed: a score that distorts merit.**  Write S = phi(M) + eps with eps
independent of M.  If phi is strictly increasing then the noiseless score has
the same argmax as merit, so a biased score with monotone bias costs the loop
nothing at all: the shortfall is a functional of the noise and of any
*non-monotonicity* in phi, not of the bias.  The displacement Section 7.4
measures is therefore not by itself a threat to T2, and the quantity that is
one -- how often full training reverses the score's order -- is what Section 7.2
measures directly.  The block below confirms the invariance numerically and
prices a non-monotone distortion of the size the data allow.

Reads data/params_onepoch.dat and the reports of s6, s30, s39, s51 and s59.
Writes analysis/results/s61_assumption_relaxation.json and data/relax.dat.

Used in Section 3.3 (sec:relaxed) and Section 14.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_s59 = _load('s59_ledger_currency')

CYCLES = 25
PER_CYCLE = 25
M_OP = CYCLES * PER_CYCLE          # 625, the operating point of a 25-cycle run
GRID = 2500


# --------------------------------------------------------------------------
# (A2): a proposal that drifts

def emax_product(xs, deltas, per_cycle, grid=GRID):
    """E[max] when cycle t draws per_cycle times from the pool shifted by deltas[t].

    The exact law of the maximum is the product of the per-cycle CDFs raised to
    their own counts, so E[max] = hi - integral of that product.
    """
    lo = xs[0] + min(deltas) - 1e-9
    hi = xs[-1] + max(deltas) + 1e-9
    n = len(xs)
    h = (hi - lo) / grid

    def cdf_shift(x, d):
        # empirical CDF of the pool shifted by d, evaluated at x
        y = x - d
        if y < xs[0]:
            return 0.0
        if y >= xs[-1]:
            return 1.0
        a, b = 0, n
        while a < b:
            mid = (a + b) // 2
            if xs[mid] <= y:
                a = mid + 1
            else:
                b = mid
        return a / n

    tot, prev = 0.0, None
    for i in range(grid + 1):
        x = lo + i * h
        p = 1.0
        for d in deltas:
            c = cdf_shift(x, d)
            if c <= 0.0:
                p = 0.0
                break
            p *= c ** per_cycle
        if prev is not None:
            tot += 0.5 * (prev + p) * h
        prev = p
    return hi - tot


def emax_mixture(xs, deltas, total, grid=GRID):
    """E[max of `total` draws] from the pooled mixture of the shifted pools."""
    lo = xs[0] + min(deltas) - 1e-9
    hi = xs[-1] + max(deltas) + 1e-9
    n, k = len(xs), len(deltas)
    h = (hi - lo) / grid

    def cdf_mix(x):
        acc = 0.0
        for d in deltas:
            y = x - d
            if y < xs[0]:
                continue
            if y >= xs[-1]:
                acc += 1.0
                continue
            a, b = 0, n
            while a < b:
                mid = (a + b) // 2
                if xs[mid] <= y:
                    a = mid + 1
                else:
                    b = mid
            acc += a / n
        return acc / k

    tot, prev = 0.0, None
    for i in range(grid + 1):
        p = cdf_mix(lo + i * h) ** total
        if prev is not None:
            tot += 0.5 * (prev + p) * h
        prev = p
    return hi - tot


# --------------------------------------------------------------------------
# (A3): a score that distorts merit

def shortfall_under(merit, sigma, m, phi, grid=1800):
    """E[max M] - E[M at argmax(phi(M)+eps)], for an arbitrary distortion phi.

    Merit is drawn from `merit` (a mixture); the score is phi(merit) plus an
    independent normal error.  Both halves are computed on a grid over merit,
    so a non-monotone phi is handled as naturally as a monotone one.
    """
    lo, hi = merit.support(pad=6.0)
    h = (hi - lo) / grid
    pts = [lo + i * h for i in range(grid + 1)]
    dens = [merit.pdf(x) for x in pts]
    tot = sum(dens) * h
    dens = [d / tot for d in dens]
    phis = [phi(x) for x in pts]

    oracle = merit.emax(m)

    # the score's marginal law, and E[M | S = s], on a grid over s
    slo, shi = min(phis) - 6 * sigma, max(phis) + 6 * sigma
    sg = 1200
    sh = (shi - slo) / sg
    fs, post = [], []
    for j in range(sg + 1):
        s = slo + j * sh
        nf, nm = 0.0, 0.0
        for x, d, p in zip(pts, dens, phis):
            z = (s - p) / sigma
            if z * z > 100.0:
                continue
            kv = d * math.exp(-0.5 * z * z)
            nf += kv
            nm += kv * x
        fs.append(nf * h / (sigma * _s59.SQRT2PI))
        post.append(nm / nf if nf > 0 else 0.0)
    norm = sum(fs) * sh or 1.0
    fs = [f / norm for f in fs]
    cdf = [0.0] * (sg + 1)
    for j in range(1, sg + 1):
        cdf[j] = cdf[j - 1] + 0.5 * (fs[j - 1] + fs[j]) * sh
    last = cdf[sg] or 1.0
    cdf = [c / last for c in cdf]

    deliv = 0.0
    for j in range(sg + 1):
        wq = 0.5 * sh if j in (0, sg) else sh
        deliv += m * fs[j] * (cdf[j] ** (m - 1)) * post[j] * wq
    return {'oracle': oracle, 'delivered': deliv, 'lambda': oracle - deliv}


# --------------------------------------------------------------------------

def run(results='analysis/results', data='data'):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s30, s51 = L('s30_proxy_error_budget.json'), L('s51_accounting_ledger.json')
    s59 = L('s59_ledger_currency.json')

    xs = _s59.read_pool(data)
    sigma = s30['sigma_e']
    head625 = s51['operating_points']['run25']['headroom']

    out = {'pool_n': len(xs), 'sigma_used': sigma, 'operating_point': M_OP,
           'headroom_run25': head625}

    # ----------------------------------------------------- (A2), the drift
    # the measured half-to-half change in the per-cycle best accuracy and the
    # ends of its interval, spread linearly over the cycles
    measured = {'point': 0.0006, 'ci_lo': -0.0195, 'ci_hi': 0.0207}
    out['drift'] = {'measured_half_to_half': measured, 'rows': []}
    base = emax_product(xs, [0.0] * CYCLES, PER_CYCLE)
    for label, total_shift in (('no drift', 0.0),
                               ('measured point estimate', measured['point']),
                               ('upper end of the interval', measured['ci_hi']),
                               ('twice the upper end', 2 * measured['ci_hi']),
                               ('lower end of the interval', measured['ci_lo'])):
        deltas = [total_shift * t / (CYCLES - 1) for t in range(CYCLES)]
        prod = emax_product(xs, deltas, PER_CYCLE)
        mix = emax_mixture(xs, deltas, M_OP)
        out['drift']['rows'].append({
            'drift': label, 'total_shift': total_shift,
            'emax_exact_product': prod,
            'emax_pooled_mixture': mix,
            'gap_exact_minus_pooled': prod - mix,
            'pooled_understates': prod >= mix - 1e-12,
            'gap_as_share_of_headroom': (prod - mix) / head625,
            'emax_change_against_no_drift': prod - base,
        })
    worst = max(out['drift']['rows'], key=lambda r: abs(r['gap_exact_minus_pooled']))
    out['drift']['largest_gap'] = worst
    out['drift']['direction_holds_in_all_rows'] = all(
        r['pooled_understates'] for r in out['drift']['rows'])

    # ------------------------------------------------ (A3), the distortion
    pis, mus, vs, _ = _s59.fit_latent(xs, sigma)
    merit = _s59.Mixture(pis, mus, vs)
    mean_m = sum(p * m for p, m in zip(pis, mus))
    disp = 0.058                      # the displacement measured in Section 7.4

    def ident(x):
        return x

    def compress(c):
        return lambda x: mean_m + c * (x - mean_m)

    def shifted(b):
        return lambda x: x + b

    def convex(c):
        return lambda x: x + c * (x - mean_m) ** 2 / max(1e-9, abs(mean_m))

    def reversal(width):
        """Slope -1 inside a window of half-width `width`: plainly non-monotone."""
        lo_w, hi_w = mean_m - width, mean_m + width
        return lambda x: x - 2.0 * min(max(x - lo_w, 0.0), 2.0 * width)

    cases = [
        ('phi(M) = M (A3 holds)', ident),
        ('a constant displacement of %.3f' % disp, shifted(disp)),
        ('a monotone compression to 0.70 of merit', compress(0.70)),
        ('a monotone compression to 0.40 of merit', compress(0.40)),
        ('a monotone convex distortion', convex(0.30)),
        ('a reversal over a window of %.3f' % disp, reversal(disp)),
        ('a reversal over a window of %.3f' % (2 * disp), reversal(2 * disp)),
    ]
    # the shortfall is evaluated at the identified noise scale and at a nearly
    # noiseless one, because Proposition 3.2's content is what survives sigma -> 0
    sigma_small = 0.002
    out['distortion'] = {'sigma': sigma, 'sigma_small': sigma_small,
                         'displacement_measured': disp, 'rows': []}
    lo_g, hi_g = merit.support(pad=5.0)
    grid_m = [lo_g + (hi_g - lo_g) * i / 600 for i in range(601)]
    for label, phi in cases:
        # monotonicity is checked on the merit grid, so the label is verified
        vals = [phi(x) for x in grid_m]
        is_mono = all(vals[i + 1] >= vals[i] - 1e-12 for i in range(len(vals) - 1))
        r = shortfall_under(merit, sigma, M_OP, phi)
        r0 = shortfall_under(merit, sigma_small, M_OP, phi)
        out['distortion']['rows'].append({
            'phi': label, 'is_monotone_on_grid': is_mono,
            'oracle': r['oracle'], 'delivered': r['delivered'], 'lambda': r['lambda'],
            'lambda_near_zero_noise': r0['lambda'],
        })
    baseline = out['distortion']['rows'][0]['lambda']
    baseline0 = out['distortion']['rows'][0]['lambda_near_zero_noise']
    for r in out['distortion']['rows']:
        r['excess_over_baseline'] = r['lambda'] - baseline
        r['excess_near_zero_noise'] = r['lambda_near_zero_noise'] - baseline0
    mono_rows = [r for r in out['distortion']['rows'] if r['is_monotone_on_grid']]
    nonmono = [r for r in out['distortion']['rows'] if not r['is_monotone_on_grid']]
    out['distortion']['max_monotone_deviation'] = max(
        abs(r['excess_over_baseline']) for r in mono_rows)
    out['distortion']['max_nonmonotone_excess'] = (
        max(r['excess_over_baseline'] for r in nonmono) if nonmono else None)
    # the proposition's own claim: at a vanishing noise scale a monotone phi
    # costs nothing and a non-monotone one costs something
    out['distortion']['monotone_cost_at_zero_noise'] = max(
        r['lambda_near_zero_noise'] for r in mono_rows)
    out['distortion']['nonmonotone_cost_at_zero_noise'] = (
        min(r['lambda_near_zero_noise'] for r in nonmono) if nonmono else None)

    out['headline'] = {
        'drift_largest_gap': worst['gap_exact_minus_pooled'],
        'drift_largest_gap_share_of_headroom': worst['gap_as_share_of_headroom'],
        'drift_pooled_understates_everywhere': out['drift']['direction_holds_in_all_rows'],
        'monotone_bias_changes_shortfall_by_at_most':
            out['distortion']['max_monotone_deviation'],
        'displacement_changes_shortfall_by': next(
            r['excess_over_baseline'] for r in out['distortion']['rows']
            if r['phi'].startswith('a constant displacement')),
        'monotone_cost_at_zero_noise': out['distortion']['monotone_cost_at_zero_noise'],
        'nonmonotone_cost_at_zero_noise': out['distortion']['nonmonotone_cost_at_zero_noise'],
        'baseline_shortfall': baseline,
        'shortfall_from_s59_mixture_route': next(
            r['lambda'] for r in s59['shortfall']
            if r['sigma_name'] == 'sigma_e' and r['m'] == M_OP),
    }

    with open(os.path.join(results, 's61_assumption_relaxation.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    with open(os.path.join(data, 'relax.dat'), 'w') as fh:
        fh.write('block label value share_of_headroom\n')
        for r in out['drift']['rows']:
            fh.write('drift "%s" %.6f %.5f\n' % (r['drift'], r['gap_exact_minus_pooled'],
                                                 r['gap_as_share_of_headroom']))
        for r in out['distortion']['rows']:
            fh.write('distortion "%s" %.6f %.5f\n' % (r['phi'], r['lambda'],
                                                      r['lambda'] / head625))

    # ------------------------------------------------------------ report
    print('s61 the identity with (A2) and (A3) relaxed, priced on this pool')
    print('  (A2) a proposal that drifts: the exact law of the maximum against the pooled pool')
    print('    drift                        exact      pooled     gap        share of headroom')
    for r in out['drift']['rows']:
        print('    %-26s %.5f   %.5f   %+.6f  %+.4f'
              % (r['drift'], r['emax_exact_product'], r['emax_pooled_mixture'],
                 r['gap_exact_minus_pooled'], r['gap_as_share_of_headroom']))
    print('    the pooled estimate is a lower bound in %s row'
          % ('every' if out['drift']['direction_holds_in_all_rows'] else 'NOT every'))
    print()
    print('  (A3) a score that distorts merit: the shortfall under phi')
    print('    phi                                       monotone  Lambda    at sigma=%.3f' % out['distortion']['sigma_small'])
    for r in out['distortion']['rows']:
        print('    %-41s %-9s %.5f   %.6f'
              % (r['phi'], 'yes' if r['is_monotone_on_grid'] else 'no',
                 r['lambda'], r['lambda_near_zero_noise']))
    print('    at a vanishing noise scale a monotone phi costs at most %.6f and a '
          'non-monotone one at least %s'
          % (out['distortion']['monotone_cost_at_zero_noise'],
             ('%.6f' % out['distortion']['nonmonotone_cost_at_zero_noise'])
             if out['distortion']['nonmonotone_cost_at_zero_noise'] is not None else 'n/a'))
    print('    a monotone bias moves the shortfall at sigma_e by at most %.6f'
          % out['distortion']['max_monotone_deviation'])
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--results', default='analysis/results')
    a = ap.parse_args()
    run(a.results, a.data)
