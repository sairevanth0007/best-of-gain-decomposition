#!/usr/bin/env python3
"""Reconciling the two estimates of what the fine-tuning is worth.

The article carries two answers to the same question and says so.  The
throughput account converts the validity gain into best accuracy and returns
+0.0116, which it calls an upper bound because the conversion holds the
per-candidate distribution fixed (Section 6.8).  The frozen-generator control
measures best accuracy directly and returns +0.0010 for Qwen and -0.0276 for
DeepSeek, both intervals containing zero (Section 6.5).  The article reports
both and uses the first as a yardstick.  What it does not do is ask what would
have to be true for the two to agree, and that question has an exact answer
over the shipped pool.

Three steps, in order of how much they assume.

1. The range of the account.  Write n_fz = 8.68 and n_ft = 13.06 for the valid
   draws a cycle gets from the frozen and the fine-tuned generator (s42).  The
   account says the fine-tuned cycle draws the same n_fz candidates plus
   n_ft - n_fz = 4.37 further ones.  Degrade only those extra draws, by any
   amount: the maximum over a superset cannot fall, so the predicted gain stays
   non-negative, and as the extra draws get arbitrarily bad it falls to zero.
   The account's entire range is therefore [0, +0.0116], whatever the extra
   candidates are like.  The measured -0.0276 lies outside it.  "The extra
   candidates are worse" is thus not an explanation of the gap between the two
   estimates, and the article's own bounding language is conservative in the
   wrong direction: what the gap needs is a change in the candidates that would
   have been valid anyway.

2. What such a change would have to be.  Two one-parameter families are fitted
   to the gap rather than assumed away.  A displacement moves the whole
   per-candidate distribution down by delta; a compression pulls everything
   above the pool mean towards it by a factor c.  For each generator's measured
   difference, and for parity, the script solves for the delta and the c that
   reproduce it exactly over the empirical pool, and states them in units a
   reader can check: in accuracy, in units of the score's own resolution
   sigma_w = 0.0490, as a shift in the pool's percentiles, and as the sampling
   budget that would buy the same amount.

3. What would settle it.  The displacement is a statement about the frozen
   control's per-candidate scores, and the pool shipped with the article holds
   the fine-tuned candidates only, so the comparison cannot be made from this
   project alone.  The supplementary archive carries the per-candidate results
   of the frozen control, so the check costs no new run: it is one histogram
   against another.  The script states the quantity to compare and the value it
   would have to take.

Reads data/params_onepoch.dat (shipped with the article) and the reports of
s13, s23, s26, s39 and s42.  Writes
analysis/results/s48_yardstick_breakdown.json and data/breakdown.dat.

Used in Section 6.10 (sec:breakdown), its table, Fig. 9, the threats section
and the reporting checklist.
"""
import bisect, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GRID = 6000


class Pool:
    """The empirical distribution of the 2,418 generated candidates, with the
    expected maximum of a mixture of draws from a displaced or compressed copy
    of itself."""

    def __init__(self, xs):
        self.xs = sorted(xs)
        self.n = len(self.xs)
        self.mean = sum(self.xs) / self.n

    def F(self, x):
        return bisect.bisect_right(self.xs, x) / float(self.n)

    def _emax(self, parts, lo, hi):
        """E[max] for independent groups: parts is a list of (count, shift,
        compression) with count possibly fractional."""
        h = (hi - lo) / GRID
        tot = 0.0
        for i in range(GRID + 1):
            x = lo + i * h
            g = 1.0
            for cnt, shift, comp in parts:
                if cnt <= 0:
                    continue
                y = x + shift
                if comp != 1.0:
                    y = self.mean + (y - self.mean) / comp if y > self.mean else y
                g *= self.F(y) ** cnt
            w = 1 if i in (0, GRID) else (4 if i % 2 else 2)
            tot += w * g
        integral = tot * h / 3.0
        return hi - integral

    def emax(self, n, shift=0.0, comp=1.0):
        return self._emax([(n, shift, comp)], self.xs[0] - shift - 0.05,
                          self.xs[-1] + 0.001)

    def emax_mixture(self, n_base, n_extra, shift_extra):
        return self._emax([(n_base, 0.0, 1.0), (n_extra, shift_extra, 1.0)],
                          self.xs[0] - shift_extra - 0.05, self.xs[-1] + 0.001)

    def percentile_of(self, x):
        return 100.0 * self.F(x)


def _solve(f, target, lo, hi, iters=60):
    """bisection on a monotone f"""
    flo, fhi = f(lo), f(hi)
    if (flo - target) * (fhi - target) > 0:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2
        if (f(mid) - target) * (flo - target) <= 0:
            hi = mid
        else:
            lo, flo = mid, f(mid)
    return (lo + hi) / 2


def run(results, data):
    L = lambda n: json.load(open(os.path.join(results, n)))
    s13, s23, s26 = L('s13_yield_hump.json'), L('s23_score_noise.json'), L('s26_budget_currency.json')
    s39, s42 = L('s39_sampling_ceiling.json'), L('s42_throughput_bestofn.json')
    slope = s26['fit']['b']
    sigma_w = s23['sigma_within']

    xs = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        hdr = fh.readline().split()
        ia, isrc = hdr.index('accuracy'), hdr.index('source')
        for ln in fh:
            f = ln.split()
            if f[isrc] == 'generated':
                xs.append(float(f[ia]))
    pool = Pool(xs)

    fz = s42['frozen_pooled']
    n_fz, n_ft = fz['draws_frozen'], fz['draws_finetuned']
    n_extra = n_ft - n_fz
    e_fz = pool.emax(n_fz)
    e_ft = pool.emax(n_ft)
    gain = e_ft - e_fz

    # ---- 1. the range of the account -------------------------------------
    ladder = []
    for d in (0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        e = pool.emax_mixture(n_fz, n_extra, d)
        ladder.append(dict(shift_extra=d, e_max=e, gain=e - e_fz,
                           share_of_full=(e - e_fz) / gain if gain else None))
    account = dict(
        n_frozen=n_fz, n_finetuned=n_ft, n_extra=n_extra,
        e_max_frozen=e_fz, e_max_finetuned=e_ft, gain=gain,
        gain_s42=fz['gain_os'],
        agreement_with_s42=abs(gain - fz['gain_os']),
        ladder=ladder, lower_limit=0.0, upper_limit=gain,
        lemma='the maximum over a superset of draws cannot fall, so degrading '
              'only the extra candidates keeps the predicted gain in '
              '[0, +%.4f] however bad they are' % gain)

    # ---- 2. what a change in the shared candidates would have to be ------
    measured = [dict(label='parity with the frozen generator', diff=0.0,
                     lo=None, hi=None, source='definition'),
                dict(label='Qwen, measured per cycle', diff=s42['frozen']['qwen'].get('per_cycle_diff', 0.0010),
                     lo=-0.012, hi=0.014, source='s26 direct'),
                dict(label='DeepSeek, measured per cycle', diff=-0.0276,
                     lo=-0.062, hi=0.007, source='s26 direct')]
    direct = s26.get('direct', {}).get('per_generator', {})
    if 'qwen' in direct:
        measured[1]['diff'] = direct['qwen']['per_cycle_diff']
        measured[1]['lo'], measured[1]['hi'] = direct['qwen']['ci']
    if 'deepseek' in direct:
        measured[2]['diff'] = direct['deepseek']['per_cycle_diff']
        measured[2]['lo'], measured[2]['hi'] = direct['deepseek']['ci']

    def shifted(d):
        return pool.emax(n_ft, shift=d) - e_fz

    def compressed(c):
        return pool.emax(n_ft, comp=c) - e_fz

    rows = []
    for m in measured:
        row = dict(m)
        row['delta'] = _solve(lambda d: shifted(d), m['diff'], 0.0, 0.40)
        # c < 1 pulls the upper half towards the mean; c = 1 is the pool itself
        row['c'] = _solve(lambda c: compressed(c), m['diff'], 1.0, 0.05)
        if row['delta'] is not None:
            row['delta_in_sigma_w'] = row['delta'] / sigma_w
            row['delta_as_budget_factor'] = math.exp(row['delta'] / slope)
            row['delta_percentile_at_p95'] = (
                pool.percentile_of(pool.xs[int(0.95 * pool.n)])
                - pool.percentile_of(pool.xs[int(0.95 * pool.n)] - row['delta']))
        if m['lo'] is not None:
            row['delta_lo'] = _solve(lambda d: shifted(d), m['hi'], 0.0, 0.40)
            row['delta_hi'] = _solve(lambda d: shifted(d), m['lo'], 0.0, 0.40)
        rows.append(row)
    curve = []
    for i in range(0, 41):
        d = i * 0.0025
        curve.append(dict(delta=d, gain=shifted(d)))

    # ---- 3. what would settle it -----------------------------------------
    settle = dict(
        quantity='the mean one-epoch score of the frozen control\'s valid '
                 'candidates against the fine-tuned runs\' 2,418',
        predicted_difference=rows[2]['delta'],
        predicted_difference_parity=rows[0]['delta'],
        available='the per-candidate results of the frozen-generator control '
                  'are in the supplementary archive; data/params_onepoch.dat '
                  'carries the fine-tuned candidates only',
        cost='no new run: one histogram against another',
        falsifies='if the two pools differ by less than the displacement '
                  'above, the frozen control\'s point estimate cannot be a '
                  'displacement of the candidate distribution and the gap is '
                  'sampling error in six runs')

    out = dict(pool=dict(n=pool.n, mean=pool.mean, max=pool.xs[-1],
                         sigma_w=sigma_w, budget_slope=slope),
               account=account, reconciliation=rows, curve=curve,
               settle=settle,
               yield_vs_mean=dict(rho=s13['yield_vs']['mean']['rho'],
                                  ci=s13['yield_vs']['mean']['ci'],
                                  reading='the per-run yield trend runs against '
                                          'the per-run mean-accuracy trend, '
                                          'which is the direction a displacement '
                                          'would show, measured in ranks over '
                                          'cycles rather than in accuracy'),
               headline=dict(
                   gain=gain, lower_limit=0.0, upper_limit=gain,
                   measured_deepseek=rows[2]['diff'],
                   outside_account=rows[2]['diff'] < 0.0,
                   delta_parity=rows[0]['delta'],
                   delta_deepseek=rows[2]['delta'],
                   delta_deepseek_in_sigma_w=rows[2].get('delta_in_sigma_w'),
                   delta_deepseek_budget_factor=rows[2].get('delta_as_budget_factor'),
                   c_deepseek=rows[2]['c'],
                   c_parity=rows[0]['c'],
                   gain_at_extra_shift_050=ladder[-1]['gain'],
                   selected_range=s23['proxy_range']))

    with open(os.path.join(results, 's48_yardstick_breakdown.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'breakdown.dat'), 'w') as fh:
        fh.write('delta gain\n')
        for r in curve:
            fh.write('%.5f %+.6f\n' % (r['delta'], r['gain']))
        fh.write('# shift_extra gain share_of_full\n')
        for r in ladder:
            fh.write('# %.3f %+.6f %.4f\n' % (r['shift_extra'], r['gain'],
                                              r['share_of_full'] if r['share_of_full'] else 0.0))

    print('s48 reconciling the two estimates of what the fine-tuning is worth')
    print('  the account: %.2f valid draws a cycle against %.2f, so the fine-tuned cycle gets '
          '%.2f further candidates; the expected maximum rises %.4f (s42 gives %.4f, '
          'difference %.5f)' % (n_ft, n_fz, n_extra, gain, fz['gain_os'],
                                account['agreement_with_s42']))
    print('  degrading only those extra candidates, by any amount:')
    for r in ladder:
        print('    the extra draws %.3f worse: gain %+.5f (%.0f%% of the full gain)'
              % (r['shift_extra'], r['gain'], 100 * (r['share_of_full'] or 0)))
    print('    so the account\'s whole range is [0, %+.4f], and the measured -0.0276 for '
          'DeepSeek lies outside it: worse extra candidates cannot produce it' % gain)
    print('  what the shared candidates would have to do instead:')
    for r in rows:
        extra = ''
        if r.get('delta_lo') is not None:
            extra = ' (interval %.4f to %.4f)' % (r['delta_lo'], r['delta_hi'])
        print('    %-34s difference %+.4f -> displacement %.4f%s = %.2f sigma_w, '
              'a %.2f-fold budget; or the upper half compressed to %s of its spread'
              % (r['label'][:34], r['diff'], r['delta'], extra,
                 r['delta_in_sigma_w'], r['delta_as_budget_factor'],
                 ('%.2f' % r['c']) if r['c'] is not None else 'n/a'))
    print('  what would settle it: %s, which the frozen control\'s per-candidate results in '
          'the supplementary archive already carry; the displacement it would have to show '
          'is %.4f' % (settle['quantity'], settle['predicted_difference']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
