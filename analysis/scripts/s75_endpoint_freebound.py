#!/usr/bin/env python3
"""Term 4 without a tail model, and the model class tested on a second pool.

Section~\\ref{sec:ceiling} reaches the upper endpoint of the candidate pool two
ways, and both are open to the same objection.  The generalised Pareto fit
extrapolates: it reads an endpoint off the shape of the 200 largest scores and
then asserts something about accuracies nothing has reached, and s62 shows it
does not survive its own out-of-sample test --- a held-out half's best candidate
passes it in 42.5% of splits.  The counting route extrapolates a richness
instead, and s73 shows the key it counts is coarser than an architecture.  A
reader who distrusts both is entitled to ask what the pool says about its own
ceiling with nothing fitted and nothing counted.

It says a good deal.  If further architectures are exchangeable with the k the
pool already holds, the rank of a further draw among the k+1 is uniform, so the
probability that it exceeds the largest observed is at most 1/(k+1) whatever
the distribution.  The same exchangeability turns the observed maximum into a
one-sided non-parametric tolerance bound: with confidence 1 - alpha it covers at
least alpha^(1/k) of further draws.  Both statements are distribution-free, both
are architecture-level rather than candidate-level, and neither asserts anything
about an accuracy no architecture has reached.  What they buy is a ceiling that
cannot fail an out-of-sample test, because it is the out-of-sample statement.

The second half of the script tests the article's model-class claim where it can
be tested twice.  The claim is not that the pool's budget curve has a particular
endpoint but that it is an order statistic and so bends, where the two-parameter
logarithmic fit the literature quotes does not.  That is checkable without any
loop: fit the logarithmic curve to the pool's own exact expected maximum over
budgets up to 150 candidates and ask what it predicts beyond that range.  The
test is then repeated on the corpus pool, produced by an evolutionary search
rather than by a language model, so the model class is scored on two pools drawn
by unrelated procedures.

Reads data/params_onepoch.dat and the reports of s39, s62 and s51 where they are
present.  Writes analysis/results/s75_endpoint_freebound.json,
data/freebound.dat and data/modelclass.dat.  Standard library only.

Used in Sections 10 and 11 of the article; Sections S3 and S10.4 of the
supplement; Figure S39.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CYCLE_N, RUN25_N, RUN50_N = 25, 625, 1250
FIT_LIMIT = 150
NS = [5, 10, 15, 20, 25, 35, 50, 75, 100, 125, 150,
      200, 300, 450, 625, 900, 1250, 1800, 2418]
ALPHAS = (0.05, 0.01)
RANKS = (1, 2, 5, 10)


def read_pools(data):
    pools = {'generated': [], 'corpus': []}
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_p, i_a) and f[i_s] in pools:
                pools[f[i_s]].append((int(float(f[i_p])), float(f[i_a])))
    return pools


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


def logfit(ns, ys):
    xs = [math.log(n) for n in ns]
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    den = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def free_bound(pool):
    best = {}
    for p, a in pool:
        best[p] = max(best.get(p, -1.0), a)
    keybest = sorted(best.values())
    k = len(keybest)
    out = dict(keys=k, candidates=len(pool), maximum=keybest[-1],
               exceedance_per_architecture=1.0 / (k + 1),
               exceedance_per_candidate=1.0 / (len(pool) + 1))
    out['tolerance'] = [dict(alpha=a, confidence=1 - a, coverage=a ** (1.0 / k))
                        for a in ALPHAS]
    out['ranks'] = [dict(rank=r, value=keybest[-r], bound=r / (k + 1.0))
                    for r in RANKS if r <= k]
    return out


def run(results='analysis/results', data='data'):
    pools = read_pools(data)

    free = {name: free_bound(pool) for name, pool in pools.items()}

    model = {}
    curves = {}
    for name, pool in pools.items():
        acc = [a for _, a in pool]
        cur = {n: expected_max(acc, n) for n in NS}
        curves[name] = cur
        a0, b0 = logfit([n for n in NS if n <= FIT_LIMIT],
                        [cur[n] for n in NS if n <= FIT_LIMIT])
        beyond = [n for n in NS if n > FIT_LIMIT]
        err = [a0 + b0 * math.log(n) - cur[n] for n in beyond]
        model[name] = dict(
            intercept=a0, rate=b0, fit_limit=FIT_LIMIT,
            mean_abs_error_beyond=sum(abs(e) for e in err) / len(err),
            max_abs_error_beyond=max(abs(e) for e in err),
            all_overpredict=all(e > 0 for e in err),
            at_run25=dict(exact=cur[RUN25_N], logfit=a0 + b0 * math.log(RUN25_N),
                          error=a0 + b0 * math.log(RUN25_N) - cur[RUN25_N]),
            at_pool=dict(n=max(NS), exact=cur[max(NS)],
                         logfit=a0 + b0 * math.log(max(NS)),
                         error=a0 + b0 * math.log(max(NS)) - cur[max(NS)]))

    out = dict(free_bound=free, model_class=model,
               headline=dict(
                   generated_max=free['generated']['maximum'],
                   generated_keys=free['generated']['keys'],
                   exceedance=free['generated']['exceedance_per_architecture'],
                   coverage_at_95=free['generated']['tolerance'][0]['coverage'],
                   logfit_error_at_run25_generated=model['generated']['at_run25']['error'],
                   logfit_error_at_run25_corpus=model['corpus']['at_run25']['error'],
                   replicates=(model['generated']['all_overpredict']
                               and model['corpus']['all_overpredict'])))

    # ---- the headroom the free bound leaves, in the ledger's own units ----- #
    s39 = os.path.join(results, 's39_sampling_ceiling.json')
    s62 = os.path.join(results, 's62_pool_richness.json')
    s51 = os.path.join(results, 's51_accounting_ledger.json')
    if os.path.exists(s51):
        led = json.load(open(s51))
        e25 = led['operating_points']['run25']['e_max']
        e50 = led['operating_points']['run50']['e_max']
        mx = free['generated']['maximum']
        head = dict(run25=mx - e25, run50=mx - e50, anchor=mx, basis='observed maximum')
        if os.path.exists(s39):
            head['fitted_endpoint'] = json.load(open(s39))['pool']['endpoint_moment']
            head['fitted_headroom_run25'] = head['fitted_endpoint'] - e25
        if os.path.exists(s62):
            r62 = json.load(open(s62))
            head['counted_ceiling'] = r62['headline']['reachable_ceiling_generous']
            head['counted_headroom_run25'] = head['counted_ceiling'] - e25
        t2 = led['terms']['T2']
        head['T2_lo'], head['T2_hi'] = t2['run25_lo'], t2['run25_hi']
        head['T2_over_free_headroom_lo'] = t2['run25_lo'] / head['run25']
        head['T2_over_free_headroom_hi'] = t2['run25_hi'] / head['run25']
        head['T2_exceeds_free_headroom'] = t2['run25_lo'] > head['run25']
        out['ledger'] = head

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's75_endpoint_freebound.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    with open(os.path.join(data, 'freebound.dat'), 'w') as fh:
        fh.write('pool keys maximum exceedance cover95 cover99\n')
        for name in ('generated', 'corpus'):
            d = free[name]
            fh.write('%s %d %.4f %.6f %.6f %.6f\n'
                     % (name, d['keys'], d['maximum'], d['exceedance_per_architecture'],
                        d['tolerance'][0]['coverage'], d['tolerance'][1]['coverage']))
    with open(os.path.join(data, 'modelclass.dat'), 'w') as fh:
        fh.write('n gen_exact gen_logfit cor_exact cor_logfit\n')
        for n in NS:
            g, c = model['generated'], model['corpus']
            fh.write('%d %.6f %.6f %.6f %.6f\n'
                     % (n, curves['generated'][n],
                        g['intercept'] + g['rate'] * math.log(n),
                        curves['corpus'][n],
                        c['intercept'] + c['rate'] * math.log(n)))

    print('s75 the pool\'s ceiling with nothing fitted, and the model class on two pools')
    for name in ('generated', 'corpus'):
        d = free[name]
        print('  %-9s pool: %d architecture keys, observed maximum %.4f' % (name, d['keys'], d['maximum']))
        print('    a further architecture exceeds it with probability at most 1/(k+1) = %.5f (%.3f%%)'
              % (d['exceedance_per_architecture'], 100 * d['exceedance_per_architecture']))
        for t in d['tolerance']:
            print('    with %.0f%% confidence it covers at least %.4f%% of further architecture draws'
                  % (100 * t['confidence'], 100 * t['coverage']))
        print('    and the r-th largest bounds the same way: %s'
              % ', '.join('%.4f at %.4f' % (r['value'], r['bound']) for r in d['ranks']))
    print('  the two-parameter logarithmic fit, fitted at n <= %d and asked beyond it:' % FIT_LIMIT)
    for name in ('generated', 'corpus'):
        m = model[name]
        print('    %-9s rate %.4f per ln n; mean |error| beyond %d = %.4f, worst %.4f; '
              'at 625 candidates it says %.4f where the order statistic is %.4f (%+.4f)'
              % (name, m['rate'], FIT_LIMIT, m['mean_abs_error_beyond'],
                 m['max_abs_error_beyond'], m['at_run25']['logfit'],
                 m['at_run25']['exact'], m['at_run25']['error']))
    print('    it over-predicts at every budget beyond the fitted range on both pools: %s'
          % out['headline']['replicates'])
    if 'ledger' in out:
        h = out['ledger']
        print('  in the ledger\'s units: the distribution-free anchor %.4f leaves %+.4f above a '
              '25-cycle run, against %+.4f counted and %+.4f fitted'
              % (h['anchor'], h['run25'], h.get('counted_headroom_run25', float('nan')),
                 h.get('fitted_headroom_run25', float('nan'))))
        print('    the score\'s resolution of %+.4f to %+.4f is %.2f to %.2f times that headroom '
              'and exceeds it outright: %s'
              % (h['T2_lo'], h['T2_hi'], h['T2_over_free_headroom_lo'],
                 h['T2_over_free_headroom_hi'], h['T2_exceeds_free_headroom']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
