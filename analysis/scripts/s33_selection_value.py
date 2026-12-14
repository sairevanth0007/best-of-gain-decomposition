#!/usr/bin/env python3
"""What the one-epoch score is worth to the loop, in candidates.

Sections 7.1 and 7.2 say what the score cannot do: it cannot order candidates
inside the band it selects in, and it does not identify the best model.  A
practitioner reading that is entitled to the other half of the statement, since
the loop keeps the score and spends nothing on it.  The question has an answer
in the shipped data and it needs no new training.

Write F for the distribution of the one-epoch score over the 2,418 generated
candidates with a recorded parameter count, and let the merit of a candidate -
what full training would say about it - be its score plus an independent normal
error of scale sigma.  Section 7.1 estimates that scale twice over and from
disjoint data: sigma_w = 0.0490 from the spread of the score among candidates
of identical parameter count, and sigma_e = 0.0400 calibrated on the 169 pairs
that were trained in full (s30).  Then

  * the merit of the candidate the score keeps out of m is the maximum of m
    draws from F, because the error is independent of the score;
  * the merit of the candidate an oracle would keep is the maximum of m draws
    from the merit distribution G = F convolved with N(0, sigma^2);
  * the merit of a candidate chosen at random is the mean of G, which is the
    mean of F.

All three are one-dimensional integrals over the empirical pool, so the script
computes them exactly to quadrature error and simulates nothing.  The headline
is the equivalent budget: the number r of randomly chosen candidates whose best
matches, in merit, what the score picks out of m.  r/m is the share of its
sampling budget the score converts, and ln(m/r) priced on the budget curve of
Section 6.5 (+0.0284 per e-fold) is what the score's noise costs.

Both scale estimates are reported for every m, so the answer can be read
against either.

Reads data/params_onepoch.dat (shipped with the article) and the reports of
s23, s26 and s30.  Writes analysis/results/s33_selection_value.json and
data/selvalue.dat.

Used in Section 7.1 (sec:errbudget), its table, Fig. 16, the discussion and
the reporting checklist.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import norm_cdf

MS = [5, 13, 25, 50, 125, 650]
GRID = 4000


def _emax_atoms(xs, m):
    """E[max of m iid draws] for the empirical distribution of sorted atoms"""
    n = len(xs)
    return sum(xs[k] * (((k + 1) / n) ** m - (k / n) ** m) for k in range(n))


class Smoothed:
    """G = empirical F convolved with N(0, sigma^2), on a fixed grid."""

    def __init__(self, xs, sigma, grid=GRID):
        self.xs = xs
        self.sigma = sigma
        lo, hi = xs[0] - 6 * sigma, xs[-1] + 6 * sigma
        self.h = (hi - lo) / grid
        self.g = [lo + i * self.h for i in range(grid + 1)]
        n = len(xs)
        inv = 1.0 / (sigma * math.sqrt(2 * math.pi))
        self.cdf = []
        self.pdf = []
        for x in self.g:
            c = 0.0
            d = 0.0
            for s in xs:
                z = (x - s) / sigma
                c += norm_cdf(z)
                if abs(z) < 8:
                    d += math.exp(-0.5 * z * z)
            self.cdf.append(c / n)
            self.pdf.append(d * inv / n)

    def emax(self, m):
        """E[max of m draws], Simpson over the grid"""
        w = [m * (c ** (m - 1)) * p for c, p in zip(self.cdf, self.pdf)]
        f = [x * y for x, y in zip(self.g, w)]
        tot = 0.0
        for i in range(0, len(f) - 2, 2):
            tot += (f[i] + 4 * f[i + 1] + f[i + 2])
        return tot * self.h / 3.0

    def mean(self):
        return sum(self.xs) / len(self.xs)


def run(results, data):
    s23 = json.load(open(os.path.join(results, 's23_score_noise.json')))
    s26 = json.load(open(os.path.join(results, 's26_budget_currency.json')))
    s30 = json.load(open(os.path.join(results, 's30_proxy_error_budget.json')))
    b = s26['fit']['b']
    sigmas = dict(sigma_w=s23['sigma_within'], sigma_e=s30['sigma_e'])

    xs = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        ia, isrc = hdr.index('accuracy'), hdr.index('source')
        for ln in fh:
            f = ln.split()
            if f[isrc] == 'generated':
                xs.append(float(f[ia]))
    xs.sort()

    out = dict(n_pool=len(xs), pool_mean=sum(xs) / len(xs), pool_max=xs[-1],
               budget_slope=b, sigmas=sigmas, rows=[])
    for name, sigma in sigmas.items():
        G = Smoothed(xs, sigma)
        for m in MS:
            score = _emax_atoms(xs, m)
            oracle = G.emax(m)
            rnd = G.mean()
            # r: random draws whose best matches in merit what the score keeps out of m
            lo, hi = 1.0, float(m)
            for _ in range(80):
                mid = (lo + hi) / 2
                if G.emax(mid) < score:
                    lo = mid
                else:
                    hi = mid
            r = (lo + hi) / 2
            out['rows'].append(dict(
                sigma_name=name, sigma=sigma, m=m,
                merit_score=score, merit_oracle=oracle, merit_random=rnd,
                forgone=oracle - score, forgone_random=oracle - rnd,
                share_of_random_loss_avoided=1 - (oracle - score) / (oracle - rnd),
                equivalent_random=r, efficiency=r / m,
                priced=b * math.log(m / r)))

    pick = {(r['sigma_name'], r['m']): r for r in out['rows']}
    out['headline'] = dict(
        m_cycle_valid=13, m_cycle_generated=25,
        **{'%s_%d_%s' % (q, m, nm[-1]): pick[(nm, m)][q]
           for q in ('efficiency', 'priced', 'equivalent_random', 'forgone',
                     'share_of_random_loss_avoided')
           for m in (13, 25, 650) for nm in ('sigma_w', 'sigma_e')})

    with open(os.path.join(results, 's33_selection_value.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'selvalue.dat'), 'w') as fh:
        fh.write('m eff_w eff_e r_w r_e forgone_w forgone_e avoided_w avoided_e\n')
        for m in MS:
            w, e = pick[('sigma_w', m)], pick[('sigma_e', m)]
            fh.write('%d %.5f %.5f %.4f %.4f %.5f %.5f %.5f %.5f\n' % (
                m, w['efficiency'], e['efficiency'], w['equivalent_random'],
                e['equivalent_random'], w['forgone'], e['forgone'],
                w['share_of_random_loss_avoided'], e['share_of_random_loss_avoided']))

    print('s33 what the one-epoch score is worth to the loop, in candidates')
    print('  pool: %d generated candidates, mean %.4f, maximum %.4f'
          % (out['n_pool'], out['pool_mean'], out['pool_max']))
    print('  merit = score + N(0, sigma^2); sigma_w = %.4f (equal-size candidates), '
          'sigma_e = %.4f (the 169 trained pairs)' % (sigmas['sigma_w'], sigmas['sigma_e']))
    for name in ('sigma_w', 'sigma_e'):
        print('  with %s = %.4f:' % (name, sigmas[name]))
        print('      m    score keeps   oracle keeps   forgone   equivalent random r   r/m      '
              'cost     random loss avoided')
        for m in MS:
            r = pick[(name, m)]
            print('    %5d      %.4f        %.4f     %.4f        %7.2f        %.3f   %+.4f        %.3f'
                  % (m, r['merit_score'], r['merit_oracle'], r['forgone'],
                     r['equivalent_random'], r['efficiency'], r['priced'],
                     r['share_of_random_loss_avoided']))
    h = out['headline']
    print('  one cycle generates 25 candidates: the score converts %.1f%% of them (sigma_w) or '
          '%.1f%% (sigma_e), so its noise costs %.4f to %.4f of best accuracy on the budget curve'
          % (100 * h['efficiency_25_w'], 100 * h['efficiency_25_e'],
             min(h['priced_25_w'], h['priced_25_e']), max(h['priced_25_w'], h['priced_25_e'])))
    print('  and it still avoids %.1f%% of the merit a random pick would forgo'
          % (100 * h['share_of_random_loss_avoided_25_w']))
    print('  over a whole 50-cycle run (about 650 valid candidates) the converted share falls to '
          '%.1f%%, '
          'a cost of %.4f to %.4f' % (100 * h['efficiency_650_w'],
                                    min(h['priced_650_w'], h['priced_650_e']),
                                    max(h['priced_650_w'], h['priced_650_e'])))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
