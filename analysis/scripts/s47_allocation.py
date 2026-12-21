#!/usr/bin/env python3
"""The allocation problem: how to spend a fixed candidate budget.

The article prices every effect it measures in one currency -- the sampling
budget that would buy the same best accuracy (Section 6.5, re-priced on the
bounded curve in Section 7.6).  Pricing is not allocating.  A practitioner with
a fixed budget still has to choose how to spend it, and three questions follow
that a currency table does not answer: whether to score many candidates
shallowly or fewer of them deeply, what two levers are worth together rather
than one at a time, and which of them are still worth pulling at the budget
they actually have.  All three are answerable from the shipped pool, because
the budget curve is an order statistic of it (s39) and the selection model of
s33 is an exact integral over it.

1. Depth against breadth.  A budget of T one-epoch evaluations buys m = T/k
   candidates scored for k epochs each.  Let the score be the merit plus an
   error whose variance is sigma^2((1 - lambda) + lambda/k): lambda is the
   share of the error variance that averaging over epochs removes, and
   1 - lambda the share that does not -- a candidate-specific displacement of
   the kind Section 7.7 measures, which no epoch budget touches.  Scoring
   deeper is then a trade of m against sigma, and the script solves it over the
   pool for both scales the article estimates (sigma_e = 0.0400 from the 169
   fully trained pairs, sigma_w = 0.0490 from the repeats).  The breakeven
   lambda* is the share at which two epochs first pay for themselves at a fixed
   budget.  At the per-cycle budget of 25 they never do, whatever lambda; at a
   whole run's 1,250 they do above lambda* = 0.4.  The two-epoch side study of
   Appendix B spent twice the budget per candidate and its picks finished
   below the one-epoch picks, which is evidence against a large lambda, though
   with five fully trained models it is not a measurement of one.

2. What the levers are worth together.  Each priced lever is a multiplier on
   the number of candidates: the validity gain is 1.50 (s42), matching the
   corpus's own size distribution 1.17 (s46), restricting generation to
   10^6-10^7 is 2.28 and to 10^6.5-10^7 3.26 (s34).  On a bounded curve their
   values do not add, and the script reports every pairwise deficit and the
   full stack, because a reader who adds the rows of the currency table will
   otherwise overstate what a loop with all of them would reach.

3. Which levers survive the budget.  Every value is also given as a share of
   the headroom the pool still has at that budget, which is what decides
   whether a lever is worth anything where the loop actually operates.

Two curves carry all of this and both are reported.  The empirical order
statistic of the pool cannot exceed the pool's own maximum, so it saturates
once the budget times the multiplier approaches the 2,418 candidates; the
generalised-Pareto tail fitted in s39 extends it and respects the fitted
endpoint instead.  Where the two disagree the empirical curve is the
conservative one and the saturation is flagged in the report.

Reads data/params_onepoch.dat and data/sizebudget.dat (shipped with the
article) and the reports of s23, s26, s30, s33, s34, s39, s42 and s46.  Writes
analysis/results/s47_allocation.json and data/alloc.dat.

Used in Sections 11.2, 12 and 13 of the article; Sections S3 and S4 of the
supplement; Table 4; Figures 1 and S33.
"""
import json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf

BUDGETS = [25, 125, 625, 1250, 5000]
EPOCHS = [1, 2, 4, 8]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BINS = 1200
SEED = 20261126


def _emax_atoms(xs, n):
    """E[max of n iid draws] from the empirical pool. Bounded by max(xs)."""
    N = len(xs)
    n = max(1, int(round(n)))
    return sum(xs[k] * (((k + 1) / N) ** n - (k / N) ** n) for k in range(N))


class TailQuantile:
    """Quantile function of the pool with the s39 generalised-Pareto tail above
    the threshold, so the expected maximum keeps rising towards the fitted
    endpoint instead of stopping at the pool's observed maximum."""

    def __init__(self, xs, threshold, gamma, sigma):
        self.xs = xs
        self.n = len(xs)
        self.u = threshold
        self.g = gamma
        self.s = sigma
        self.p_u = sum(1 for x in xs if x > threshold) / float(len(xs))

    def q(self, p):
        if p <= 0:
            return self.xs[0]
        if p >= 1 - self.p_u:
            t = max(1e-15, (1 - p) / self.p_u)
            if abs(self.g) < 1e-9:
                return self.u - self.s * math.log(t)
            return self.u + self.s / self.g * (t ** (-self.g) - 1)
        k = min(self.n - 1, max(0, int(p * self.n)))
        return self.xs[k]

    def emax(self, n, grid=4000):
        """E[max of n draws] = int_0^1 Q(t^(1/n)) dt, Simpson."""
        n = max(1, int(round(n)))
        h = 1.0 / grid
        f = [self.q(((i * h) ** (1.0 / n))) for i in range(grid + 1)]
        tot = 0.0
        for i in range(0, grid - 1, 2):
            tot += f[i] + 4 * f[i + 1] + f[i + 2]
        return tot * h / 3.0


class Selection:
    """E[merit of the candidate a score of noise sigma keeps out of m].

    The merit distribution is the empirical pool, binned on a fixed equal-width
    grid so that the extreme values keep their place; the integral over the
    score is Simpson on a grid whose step is tied to sigma.  Two checks are
    recorded in the report: at a small sigma the value returns the expected
    maximum of m draws from the pool, and at the working sigma it agrees with a
    seeded Monte Carlo draw.
    """

    def __init__(self, centres, weights, sigma, span):
        self.sigma = max(sigma, 1e-6)
        lo = min(centres) - 6 * self.sigma
        hi = max(centres) + 6 * self.sigma
        grid = max(400, int(math.ceil((hi - lo) / (self.sigma / 6.0))))
        grid = min(grid, 60000)
        grid += grid % 2
        self.h = (hi - lo) / grid
        inv = 1.0 / (self.sigma * math.sqrt(2 * math.pi))
        self.F, self.num = [], []
        for i in range(grid + 1):
            s = lo + i * self.h
            c = d = 0.0
            for w, cen in zip(weights, centres):
                z = (s - cen) / self.sigma
                c += w * norm_cdf(z)
                if abs(z) < 9:
                    d += w * cen * math.exp(-0.5 * z * z)
            self.F.append(c)
            self.num.append(d * inv)

    def merit(self, m):
        m = max(1, int(m))
        f = [self.num[i] * (self.F[i] ** (m - 1)) * m for i in range(len(self.F))]
        tot = 0.0
        for i in range(0, len(f) - 2, 2):
            tot += f[i] + 4 * f[i + 1] + f[i + 2]
        return tot * self.h / 3.0


def _mc_merit(xs, sigma, m, draws=40000, seed=SEED):
    rnd = random.Random(seed)
    n = len(xs)
    tot = 0.0
    for _ in range(draws):
        bw, bs = None, None
        for _ in range(m):
            w = xs[rnd.randrange(n)]
            s = w + rnd.gauss(0.0, sigma)
            if bs is None or s > bs:
                bs, bw = s, w
        tot += bw
    return tot / draws


def run(results, data):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s23, s26, s30 = L('s23_score_noise.json'), L('s26_budget_currency.json'), L('s30_proxy_error_budget.json')
    s34, s39 = L('s34_size_budget.json'), L('s39_sampling_ceiling.json')
    s42, s46 = L('s42_throughput_bestofn.json'), L('s46_corpus_determinants.json')
    slope = s26['fit']['b']
    endpoint = s39['headline']['endpoint']

    xs = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        ia, isrc = hdr.index('accuracy'), hdr.index('source')
        for ln in fh:
            f = ln.split()
            if f[isrc] == 'generated':
                xs.append(float(f[ia]))
    xs.sort()
    tail = TailQuantile(xs, s39['pool']['threshold'], s39['pool']['gamma_moment'],
                        s39['pool']['sigma_moment'])

    # binned pool for the selection integral
    lo, hi = xs[0], xs[-1]
    width = (hi - lo) / BINS
    counts = {}
    for x in xs:
        b = min(BINS - 1, int((x - lo) / width)) if width > 0 else 0
        counts[b] = counts.get(b, 0) + 1
    centres = [lo + (b + 0.5) * width for b in sorted(counts)]
    weights = [counts[b] / float(len(xs)) for b in sorted(counts)]

    # ---- 1. depth against breadth ----------------------------------------
    sigmas = dict(sigma_e=s30['sigma_e'], sigma_w=s23['sigma_within'])
    cache = {}

    def merit(sigma, m):
        key = round(sigma, 7)
        if key not in cache:
            cache[key] = Selection(centres, weights, key, hi - lo)
        return cache[key].merit(m)

    small = 0.0015
    checks = dict(
        small_sigma=dict(sigma=small, m=25, quadrature=merit(small, 25),
                         exact_order_statistic=_emax_atoms(xs, 25)),
        monte_carlo=dict(sigma=sigmas['sigma_e'], m=25, draws=40000, seed=SEED,
                         quadrature=merit(sigmas['sigma_e'], 25),
                         simulated=_mc_merit(xs, sigmas['sigma_e'], 25)))
    checks['small_sigma']['relative_error'] = abs(
        checks['small_sigma']['quadrature'] / checks['small_sigma']['exact_order_statistic'] - 1)
    checks['monte_carlo']['absolute_difference'] = abs(
        checks['monte_carlo']['quadrature'] - checks['monte_carlo']['simulated'])

    rows, breakeven = [], []
    for name, sigma in sigmas.items():
        for lam in LAMBDAS:
            for T in BUDGETS:
                for k in EPOCHS:
                    m = T // k
                    if m < 1:
                        continue
                    sk = sigma * math.sqrt((1 - lam) + lam / k)
                    rows.append(dict(scale=name, lam=lam, T=T, epochs=k, m=m,
                                     sigma_k=sk, merit=merit(sk, m)))
    best = {}
    for r in rows:
        key = (r['scale'], r['lam'], r['T'])
        if key not in best or r['merit'] > best[key]['merit']:
            best[key] = r
    for name, sigma in sigmas.items():
        for T in BUDGETS:
            base = merit(sigma, T)
            gap1 = merit(sigma * math.sqrt(0.5), T // 2) - base
            if gap1 <= 0:
                breakeven.append(dict(scale=name, T=T, lam_star=None,
                                      gap_at_one=gap1, never_pays=True))
                continue
            a, b = 0.0, 1.0
            for _ in range(24):
                mid = (a + b) / 2
                if merit(sigma * math.sqrt((1 - mid) + mid / 2.0), T // 2) - base < 0:
                    a = mid
                else:
                    b = mid
            breakeven.append(dict(scale=name, T=T, lam_star=(a + b) / 2,
                                  gap_at_one=gap1, never_pays=False))
    depth = dict(sigmas=sigmas, bins=len(centres), checks=checks, rows=rows,
                 best_epochs=[dict(scale=k[0], lam=k[1], T=k[2],
                                   epochs=v['epochs'], merit=v['merit'])
                              for k, v in sorted(best.items())],
                 breakeven=breakeven,
                 one_epoch_cells=sum(1 for v in best.values() if v['epochs'] == 1),
                 cells=len(best),
                 per_cycle_never_pays=all(r['never_pays'] for r in breakeven
                                          if r['T'] == BUDGETS[0]),
                 side_study=dict(
                     what='Appendix B, a two-epoch score: every candidate '
                          'trained for two epochs, so twice the budget per '
                          'candidate at the same candidate count',
                     one_epoch_picks=0.8950, two_epoch_picks=0.8780,
                     difference=0.8780 - 0.8950, n_models=5,
                     reading='evidence against a large lambda, not a '
                             'measurement of one'),
                 reading='two epochs pay at a fixed budget only where more '
                         'than lambda* of the score\'s error variance is the '
                         'kind that averaging removes')

    # ---- 2. what the levers are worth together ---------------------------
    rows2, hdr_c = [], None
    with open(os.path.join(data, 'sizebudget.dat')) as fh:
        for ln in fh:
            if ln.startswith('#'):
                if hdr_c is None:
                    hdr_c = ln[1:].split()
                else:
                    rows2.append(ln[1:].split())
    band_row = [r for r in rows2 if abs(float(r[hdr_c.index('quantile')]) - 0.95) < 1e-9][0]
    # Two groups, because the levers inside a group are alternatives and not
    # things a loop can do at once: the three size levers are three ways of
    # changing the same distribution, so stacking them would count it twice.
    levers = [
        dict(key='yield', group='validity', source='s42',
             label='fine-tuning against the frozen generator',
             factor=s42['frozen_pooled']['factor']),
        dict(key='corpus', group='size', source='s46',
             label='matching the corpus\'s own size distribution',
             factor=s46['size_prior']['factor']),
        dict(key='band67', group='size', source='s34',
             label='generating only in 10^6-10^7',
             factor=float(band_row[hdr_c.index('factor_6_7')])),
        dict(key='band657', group='size', source='s34',
             label='generating only in 10^6.5-10^7',
             factor=float(band_row[hdr_c.index('factor_65_7')]))]
    combos = [('yield', k) for k in ('corpus', 'band67', 'band657')]
    bykey = {lv['key']: lv for lv in levers}
    stacks = [dict(keys=list(c),
                   factor=bykey[c[0]]['factor'] * bykey[c[1]]['factor'])
              for c in combos]
    stack_factor = max(s_['factor'] for s_ in stacks)

    emp, gpd = {}, {}

    def Ee(n):
        n = max(1, int(round(n)))
        if n not in emp:
            emp[n] = _emax_atoms(xs, n)
        return emp[n]

    def Eg(n):
        n = max(1, int(round(n)))
        if n not in gpd:
            gpd[n] = tail.emax(n)
        return gpd[n]

    per_budget = []
    for n in BUDGETS:
        base_e, base_g = Ee(n), Eg(n)
        vals_e = {lv['key']: Ee(n * lv['factor']) - base_e for lv in levers}
        vals_g = {lv['key']: Eg(n * lv['factor']) - base_g for lv in levers}
        pairs = []
        for a, b in combos:
            joint = Eg(n * bykey[a]['factor'] * bykey[b]['factor']) - base_g
            ssum = vals_g[a] + vals_g[b]
            pairs.append(dict(a=a, b=b,
                              factor=bykey[a]['factor'] * bykey[b]['factor'],
                              sum=ssum, joint=joint, deficit=ssum - joint,
                              share_lost=(1 - joint / ssum) if ssum else None))
        strongest = max(pairs, key=lambda p: p['factor'])
        joint_e = Ee(n * stack_factor) - base_e
        joint_g = strongest['joint']
        sum_g = strongest['sum']
        per_budget.append(dict(
            n=n, e_max=base_e, e_max_tail=base_g,
            headroom=endpoint - base_g,
            saturated=n * stack_factor > len(xs),
            values=vals_e, values_tail=vals_g,
            value_shares={k: (v / (endpoint - base_g) if endpoint > base_g else None)
                          for k, v in vals_g.items()},
            logfit_values={lv['key']: slope * math.log(lv['factor']) for lv in levers},
            pairs=pairs,
            stack=dict(factor=stack_factor, keys=strongest['a'] + '+' + strongest['b'],
                       joint=joint_g, joint_empirical=joint_e,
                       sum=sum_g, deficit=sum_g - joint_g,
                       share_lost=(1 - joint_g / sum_g) if sum_g else None,
                       reaches=base_g + joint_g,
                       short_of_endpoint=endpoint - (base_g + joint_g))))

    survive = []
    for lv in levers:
        row = dict(key=lv['key'], label=lv['label'], factor=lv['factor'],
                   logfit=slope * math.log(lv['factor']))
        for b in per_budget:
            row['at_%d' % b['n']] = b['values_tail'][lv['key']]
            row['share_%d' % b['n']] = b['value_shares'][lv['key']]
        row['decay'] = (row['at_%d' % BUDGETS[0]] / row['at_%d' % BUDGETS[-1]]
                        if row['at_%d' % BUDGETS[-1]] else None)
        survive.append(row)

    b25 = per_budget[0]
    b1250 = [b for b in per_budget if b['n'] == 1250][0]
    out = dict(pool=dict(n=len(xs), mean=sum(xs) / len(xs), max=xs[-1],
                         endpoint=endpoint, threshold=tail.u, gamma=tail.g,
                         tail_share=tail.p_u, budget_slope=slope),
               depth_vs_breadth=depth, levers=levers, per_budget=per_budget,
               survival=survive,
               headline=dict(
                   per_cycle_never_pays=depth['per_cycle_never_pays'],
                   lam_star_1250=[r['lam_star'] for r in breakeven
                                  if r['scale'] == 'sigma_e' and r['T'] == 1250][0],
                   lam_star_625=[r['lam_star'] for r in breakeven
                                 if r['scale'] == 'sigma_e' and r['T'] == 625][0],
                   one_epoch_cells=depth['one_epoch_cells'], cells=depth['cells'],
                   stack_factor=stack_factor,
                   stack_sum_25=b25['stack']['sum'], stack_joint_25=b25['stack']['joint'],
                   stack_share_lost_25=b25['stack']['share_lost'],
                   stack_sum_1250=b1250['stack']['sum'],
                   stack_joint_1250=b1250['stack']['joint'],
                   stack_share_lost_1250=b1250['stack']['share_lost'],
                   reaches_1250=b1250['stack']['reaches'],
                   short_of_endpoint_1250=b1250['stack']['short_of_endpoint'],
                   worst_pair_deficit=max(p['deficit'] for b in per_budget for p in b['pairs']),
                   headroom_share_band657_25=b25['value_shares']['band657'],
                   headroom_share_band657_5000=[b for b in per_budget if b['n'] == 5000][0]['value_shares']['band657'],
                   headroom_shares_constant=max(
                       max(b['value_shares'][k] for b in per_budget)
                       - min(b['value_shares'][k] for b in per_budget)
                       for k in ('yield', 'corpus', 'band67', 'band657')),
                   headroom_share_yield=b25['value_shares']['yield'],
                   headroom_share_corpus=b25['value_shares']['corpus'],
                   headroom_share_band67=b25['value_shares']['band67']))

    with open(os.path.join(results, 's47_allocation.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'alloc.dat'), 'w') as fh:
        fh.write('n e_max e_tail headroom yield corpus band67 band657 stack stack_sum\n')
        for b in per_budget:
            v = b['values_tail']
            fh.write('%d %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n' % (
                b['n'], b['e_max'], b['e_max_tail'], b['headroom'], v['yield'],
                v['corpus'], v['band67'], v['band657'], b['stack']['joint'],
                b['stack']['sum']))
        fh.write('# lam T epochs merit_sigma_e\n')
        for r in rows:
            if r['scale'] == 'sigma_e':
                fh.write('# %.2f %d %d %.6f\n' % (r['lam'], r['T'], r['epochs'], r['merit']))

    print('s47 the allocation problem: how to spend a fixed candidate budget')
    c = depth['checks']
    print('  checks: at sigma = %.4f the selection integral returns %.5f against the exact '
          'expected maximum %.5f (relative error %.1e); at sigma = %.4f it returns %.5f '
          'against %.5f simulated over %d draws (difference %.5f)'
          % (c['small_sigma']['sigma'], c['small_sigma']['quadrature'],
             c['small_sigma']['exact_order_statistic'], c['small_sigma']['relative_error'],
             c['monte_carlo']['sigma'], c['monte_carlo']['quadrature'],
             c['monte_carlo']['simulated'], c['monte_carlo']['draws'],
             c['monte_carlo']['absolute_difference']))
    print('  depth against breadth, at a fixed budget of T one-epoch evaluations:')
    for r in breakeven:
        if r['never_pays']:
            print('    %s, T = %-4d: two epochs never pay, even if every part of the error '
                  'averages away (%+.5f at lambda = 1)' % (r['scale'], r['T'], r['gap_at_one']))
        else:
            print('    %s, T = %-4d: two epochs pay above lambda* = %.2f (%+.5f at lambda = 1)'
                  % (r['scale'], r['T'], r['lam_star'], r['gap_at_one']))
    print('    one epoch is the best choice in %d of the %d cells of the sweep'
          % (depth['one_epoch_cells'], depth['cells']))
    ss = depth['side_study']
    print('    the two-epoch side study spent twice the budget per candidate and its five '
          'picks finished %+.4f against the one-epoch picks: %s'
          % (ss['difference'], ss['reading']))
    print('  the levers as multipliers on the candidates, on the tail-extended curve:')
    for r in survive:
        print('    %-42s %.2f-fold  %+.4f at 25, %+.4f at 625, %+.4f at 5000 '
              '(%.4f on the logarithmic fit)'
              % (r['label'][:42], r['factor'], r['at_25'], r['at_625'], r['at_5000'],
                 r['logfit']))
    print('  the three size levers are alternatives, so only the pairs across the two groups '
          'can be stacked, and those do not add either:')
    for p in b25['pairs']:
        print('    %-8s + %-8s %.2f-fold  %+.4f together against %+.4f summed, '
              '%.0f%% of the sum lost at 25 candidates'
              % (p['a'], p['b'], p['factor'], p['joint'], p['sum'],
                 100 * p['share_lost']))
    print('  the strongest pair reaches %.4f at the audited budget of 1,250 candidates, '
          'still %.4f short of the pool\'s fitted endpoint %.4f'
          % (b1250['stack']['reaches'], b1250['stack']['short_of_endpoint'], endpoint))
    print('  and on the fitted tail each multiplier buys a near-constant share of whatever '
          'headroom is left -- %.0f%% for the validity gain, %.0f%% for the corpus match, '
          '%.0f%% and %.0f%% for the two bands, moving by at most %.3f over a 200-fold range '
          'of budget -- so a lever\'s absolute worth falls exactly as fast as the headroom'
          % (100 * out['headline']['headroom_share_yield'],
             100 * out['headline']['headroom_share_corpus'],
             100 * out['headline']['headroom_share_band67'],
             100 * out['headline']['headroom_share_band657_25'],
             out['headline']['headroom_shares_constant']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
