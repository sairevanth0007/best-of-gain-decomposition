#!/usr/bin/env python3
"""What a nominal sampling budget actually buys, once repeats are counted.

Every price in the ledger is a number of candidates, and the currency of
Section~\\ref{sec:currency} converts a sampling multiplier into accuracy on the
expected maximum of $n$ draws from the logged pool.  That conversion treats the
$n$ draws as $n$ fresh architectures.  The loop's own logs say they are not:
2,418 candidates carry 575 distinct parameter counts, and
Section~\\ref{sec:hump} already reports the refused-duplicate share rising from
14 to 21 per cent over the cycles.  A budget therefore has two sizes --- the
candidates generated, which is what it costs, and the distinct architectures
reached, which is what it buys --- and this script measures the gap between them
and re-prices the whole ledger across it.

The distinction is not bookkeeping.  Re-drawing an architecture the loop has
already scored re-rolls the score's error on a merit it has already drawn, so by
Corollary~\\ref{cor:accounts} a repeat pays into Term 2 and not into Term 3 or
Term 4: it buys another look at the same candidate, not another candidate.  A
loop that spends a quarter of its budget on repeats is therefore spending it on
the term the article prices separately, which is why the correction belongs in
the ledger rather than in a caveat.

Three things come out.  First the effective budget itself: the expected number
of distinct keys in a draw of $m$ candidates from the generator's own key
distribution, reported over the budgets the article quotes.  Second the
de-duplication lever, which is the one entry in this ledger that needs no new
generator, no prompt change, no decoding constraint and no further training ---
only a lookup against a key the loop already logs --- and which is priced here in
the same currency as the other rows.  Third the effect of the correction on the
rows already in the ledger: each is re-priced at the effective budget, and the
ratio it loses is reported, because a correction that moves every row by the
same factor leaves the ordering of the ledger alone and one that does not would
overturn the article's conclusion.

Prediction P4 of Section~\\ref{sec:predictions} --- each lever keeps a constant
share of a shrinking headroom --- is re-tested on the corrected curve, and
against the reachable ceiling of s62 rather than the tail fit's endpoint, which
is the harder test of the two because that ceiling is nearer.

Reads data/params_onepoch.dat and, where they are present, the reports of s51
(the ledger), s39 (the bounded curve) and s62 (the reachable ceiling).  Writes
analysis/results/s63_effective_budget.json, data/effbudget.dat and
data/ledger5.dat.  Standard library only.

Used in Sections 3.4 and 11 of the article; Sections S3, S7.2 and S14 of the
supplement; Figure S20.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BUDGETS = [25, 125, 625, 1250, 2418, 5000]
CYCLE_N, RUN25_N, RUN50_N = 25, 625, 1250
# the multipliers the article's ledger quotes, with the row each belongs to
LEVERS = [('T1_throughput', 'fine-tuning against the frozen generator', 1.5037),
          ('T3_corpus', "matching the corpus's own size distribution", 1.1739),
          ('T3_band67', 'restricting generation to 1e6-1e7', 2.2800),
          ('T3_band657', 'restricting generation to 1e6.5-1e7', 3.2600)]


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


def expected_max(values, m):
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


def key_counts(gen):
    cnt = {}
    for p, _ in gen:
        cnt[p] = cnt.get(p, 0) + 1
    return cnt


def n_eff(cnt, n, m):
    """Expected distinct architectures a budget of m candidates reaches.

    Rarefaction below the pool's own size and the spectrum's extrapolation
    above it, so the two join at m = n with no step and the curve is anchored
    on the 575 counts actually observed rather than on a model of them.  A run
    is only approximately a random subsample of the pool, since repeats cluster
    inside a run, and clustering can only lower the count: this reading is
    therefore the conservative one for a lever that is paid for by repeats.
    The alternative --- m draws with replacement from the observed key
    frequencies --- is reported beside it.
    """
    S = len(cnt)
    if m <= 0:
        return 0.0
    if m >= n:
        f = {}
        for v in cnt.values():
            f[v] = f.get(v, 0) + 1
        f1, f2 = f.get(1, 0), f.get(2, 0)
        f0 = f1 * (f1 - 1) / (2.0 * (f2 + 1))
        if f0 <= 0 or f1 <= 0:
            return float(S)
        return S + f0 * (1.0 - (1.0 - f1 / (n * f0 + f1)) ** (m - n))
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


def n_eff_with_replacement(cnt, n, m):
    return sum(1.0 - (1.0 - v / n) ** m for v in cnt.values())


def run(results='analysis/results', data='data'):
    gen = read_pool(data)
    acc = [a for _, a in gen]
    cnt = key_counts(gen)
    n, S = len(gen), len(cnt)

    # per-architecture merit, generous reading (see s62): every architecture
    # credited with the best score one of its candidates reached
    by = {}
    for p, a in gen:
        by.setdefault(p, []).append(a)
    per_arch = [max(v) for v in by.values()]

    # ------------------------------------------------------------------ #
    rows = []
    for m in BUDGETS:
        ne = n_eff(cnt, n, m)
        rows.append(dict(nominal=m, effective=ne, ratio=ne / m,
                         effective_with_replacement=n_eff_with_replacement(cnt, n, m),
                         e_max_nominal=expected_max(acc, m),
                         e_max_effective=expected_max(acc, ne),
                         cost=expected_max(acc, m) - expected_max(acc, ne),
                         e_max_arch_at_nominal=expected_max(per_arch, m),
                         e_max_arch_at_effective=expected_max(per_arch, ne)))

    # ------------------------------------------------------------------ #
    # the de-duplication lever, priced in the article's own currency       #
    # ------------------------------------------------------------------ #
    dedup = []
    for m in (CYCLE_N, RUN25_N, RUN50_N):
        ne = n_eff(cnt, n, m)
        dedup.append(dict(budget=m, effective=ne, multiplier=m / ne,
                          gain_candidate_curve=expected_max(acc, m) - expected_max(acc, ne),
                          gain_architecture_curve=(expected_max(per_arch, m)
                                                   - expected_max(per_arch, ne))))

    # ------------------------------------------------------------------ #
    # the ledger's rows, re-priced                                        #
    # ------------------------------------------------------------------ #
    repriced = {}
    for base in (CYCLE_N, RUN25_N):
        ne0 = n_eff(cnt, n, base)
        out_rows = []
        for key, label, mu in LEVERS:
            nom = expected_max(acc, base * mu) - expected_max(acc, base)
            eff = expected_max(acc, n_eff(cnt, n, base * mu)) - expected_max(acc, ne0)
            out_rows.append(dict(row=key, label=label, multiplier=mu,
                                 nominal=nom, effective=eff,
                                 retained=eff / nom if nom else float('nan')))
        ret = [r['retained'] for r in out_rows]
        repriced[str(base)] = dict(rows=out_rows, retained_min=min(ret),
                                   retained_max=max(ret), retained_span=max(ret) - min(ret),
                                   ordering_unchanged=bool(
                                       [r['row'] for r in sorted(out_rows, key=lambda r: r['nominal'])]
                                       == [r['row'] for r in sorted(out_rows, key=lambda r: r['effective'])]))

    # ------------------------------------------------------------------ #
    # P4 on the corrected curve, against the reachable ceiling            #
    # ------------------------------------------------------------------ #
    cap = None
    p62 = os.path.join(results, 's62_pool_richness.json')
    if os.path.exists(p62):
        with open(p62) as fh:
            cap = json.load(fh)['headline']['reachable_ceiling_generous']
    p4 = []
    if cap is not None:
        for m in BUDGETS:
            ne = n_eff(cnt, n, m)
            base = expected_max(acc, ne)
            head = cap - base
            e = {}
            for key, _, mu in LEVERS:
                gain = expected_max(acc, n_eff(cnt, n, m * mu)) - base
                e[key] = dict(gain=gain, share=gain / head if head > 0 else float('nan'))
            p4.append(dict(nominal=m, effective=ne, headroom=head, levers=e))
        spans = {}
        for key, _, _ in LEVERS:
            sh = [r['levers'][key]['share'] for r in p4 if r['headroom'] > 0]
            spans[key] = dict(lo=min(sh), hi=max(sh), span=max(sh) - min(sh))
    else:
        spans = {}

    led = None
    p51 = os.path.join(results, 's51_accounting_ledger.json')
    if os.path.exists(p51):
        with open(p51) as fh:
            led = json.load(fh)

    r25 = next(r for r in rows if r['nominal'] == RUN25_N)
    d25 = next(d for d in dedup if d['budget'] == RUN25_N)
    out = dict(
        pool=dict(n=n, distinct=S, candidates_per_key=n / S),
        budgets=rows, dedup_lever=dedup, repriced=repriced,
        p4_on_corrected_curve=dict(rows=p4, share_spans=spans,
                                   ceiling=cap),
        headline=dict(
            nominal=RUN25_N, effective=r25['effective'],
            ratio=r25['ratio'],
            dedup_gain=d25['gain_candidate_curve'],
            dedup_multiplier=d25['multiplier'],
            retained_span=repriced[str(RUN25_N)]['retained_span'],
            retained_min=repriced[str(RUN25_N)]['retained_min'],
            retained_max=repriced[str(RUN25_N)]['retained_max'],
            ordering_unchanged=repriced[str(RUN25_N)]['ordering_unchanged']),
    )
    if led is not None:
        try:
            t1 = led['ledger_run25']['T1_throughput']
            hd = led['operating_points']['run25']['headroom']
            out['headline']['finetuning_run25'] = t1
            out['headline']['dedup_over_finetuning'] = d25['gain_candidate_curve'] / t1
            out['headline']['dedup_share_of_gpd_headroom'] = d25['gain_candidate_curve'] / hd
            out['headline']['t3_best_single'] = led['ledger_run25']['T3_best_single']
            out['headline']['dedup_over_best_proposal_lever'] = (
                d25['gain_candidate_curve'] / led['ledger_run25']['T3_best_single'])
        except Exception:
            pass

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's63_effective_budget.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'effbudget.dat'), 'w') as fh:
        fh.write('nominal effective ratio e_max_nominal e_max_effective cost\n')
        for r in rows:
            fh.write('%d %.1f %.4f %.5f %.5f %.5f\n'
                     % (r['nominal'], r['effective'], r['ratio'], r['e_max_nominal'],
                        r['e_max_effective'], r['cost']))
    with open(os.path.join(data, 'ledger5.dat'), 'w') as fh:
        fh.write('row nominal effective retained label\n')
        fh.write('T0_dedup %.6f %.6f 1.000000 removing_the_repeats\n'
                 % (d25['gain_candidate_curve'], d25['gain_candidate_curve']))
        for r in repriced[str(RUN25_N)]['rows']:
            fh.write('%s %.6f %.6f %.6f %s\n'
                     % (r['row'], r['nominal'], r['effective'], r['retained'],
                        r['label'].replace(' ', '_')))

    print('s63 the budget has two sizes: candidates spent and architectures reached')
    print('  %d candidates carry %d distinct parameter counts' % (n, S))
    for r in rows:
        print('    nominal %5d -> effective %7.1f (%.3f of it); expected best %.5f '
              'against %.5f, a loss of %+.5f'
              % (r['nominal'], r['effective'], r['ratio'], r['e_max_nominal'],
                 r['e_max_effective'], -r['cost']))
    print('  the de-duplication lever, in the article\'s own currency:')
    for d in dedup:
        print('    at %5d candidates: a %.2f-fold effective budget, worth %+.4f on the '
              'candidate curve and %+.4f on the architecture curve'
              % (d['budget'], d['multiplier'], d['gain_candidate_curve'],
                 d['gain_architecture_curve']))
    if 'dedup_over_finetuning' in out['headline']:
        h = out['headline']
        print('    at a 25-cycle run that is %.1f times the %+.4f the fine-tuning buys, '
              '%.1f times the best proposal lever (%+.4f), and %.1f%% of the headroom the '
              'tail fit allows'
              % (h['dedup_over_finetuning'], h['finetuning_run25'],
                 h['dedup_over_best_proposal_lever'], h['t3_best_single'],
                 100 * h['dedup_share_of_gpd_headroom']))
    for base, blk in repriced.items():
        print('  the ledger\'s rows at a base of %s candidates, re-priced:' % base)
        for r in blk['rows']:
            print('    %-16s %.3f-fold: %+.5f nominal -> %+.5f effective (%.3f retained)'
                  % (r['row'], r['multiplier'], r['nominal'], r['effective'], r['retained']))
        print('    every row keeps %.3f to %.3f of its nominal worth (span %.3f); '
              'the ordering is %s'
              % (blk['retained_min'], blk['retained_max'], blk['retained_span'],
                 'unchanged' if blk['ordering_unchanged'] else 'CHANGED'))
    if p4:
        print('  P4 on the corrected curve, against the reachable ceiling %.4f:' % cap)
        for key, _, _ in LEVERS:
            s = spans[key]
            print('    %-16s share of headroom %.3f to %.3f (span %.3f)'
                  % (key, s['lo'], s['hi'], s['span']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
