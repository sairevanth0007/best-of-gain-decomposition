#!/usr/bin/env python3
"""The cycle the held-out loss turns is a property of the generator, not of the run.

Appendix~\\ref{app:power} prices every open question of the article in runs,
candidates, architectures or fully trained models, and one entry cannot be
bought with runs at all: the prediction interval for the cycle of the turn is
40.6 cycles wide at six runs and converges to about 28.7, because its width
tends to $2 z \\sigma$ with a between-run spread of $\\sigma = 7.31$ cycles.
Reaching ten cycles needs that spread to fall by a factor of 2.9, which
Appendix~\\ref{app:power} says takes a different pipeline or a covariate rather
than more runs.

This script looks for the covariate in the data already shipped, and finds that
the design contains it by construction.  The six 50-cycle runs are three
generators crossed with two seeding arms, so the turn's spread splits into a
between-generator part and a within-generator part, and the split is measurable
without a single further run.  The same split is applied to the six runs of the
monitored pipeline, which are three seeds crossed with two arms, so that the
grouping is tested twice on disjoint runs.

Three things are reported.  First the variance components and the share of the
turn's spread the grouping takes, with an exact permutation test over the
assignments the design admits --- which matters here, because with three groups
of two the permutation test has a floor and a result at that floor is the
strongest statement six runs can make, not a weak one.  Second the prediction
interval rebuilt within a group, which is the quantity
Appendix~\\ref{app:power} says no number of runs can reach.  Third a
prospective reading of the same covariate: the grouping is useful only if it can
be known before the turn, so the early slope of the held-out loss over the first
five cycles --- available at cycle five of any run --- is scored against the turn
it precedes.

The unit of independence of every statistic here is the generator or the arm and
not the run, so the counts are three and two, and the script reports them that
way.  A grouping that takes 99 per cent of a spread over three groups is three
points on a line, and the script says so: what six runs establish is that the
turn is not a run-level random quantity, and the width of a within-generator
interval is read as the width this design supports rather than as a
general one.

Reads data/htraj_min.dat, data/htraj_monitored.dat and data/htraj50.dat (all
shipped with the article) and, where it is present, the report of s45.  Writes
analysis/results/s64_turn_covariate.json and data/turncov.dat.  Standard
library only.

Used in Sections 7.1 and 7.2 of the article; Sections S3, S8.1, S14 and S15.1
of the supplement; Figure S23.
"""
import itertools, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import spearman, t_crit, f_sf                 # noqa: E402

# the six 50-cycle runs: run label -> (generator, seeding arm, column stem)
ORIGINAL = {
    'Qwen_V':     ('Qwen', 'vanilla', 'qwen_vanilla'),
    'Qwen_L':     ('Qwen', 'llmatic', 'qwen_llmatic'),
    'DeepSeek_V': ('DeepSeek', 'vanilla', 'deepseek_vanilla'),
    'DeepSeek_L': ('DeepSeek', 'llmatic', 'deepseek_llmatic'),
    'Mistral_V':  ('Mistral', 'vanilla', 'mistral_vanilla'),
    'Mistral_L':  ('Mistral', 'llmatic', 'mistral_llmatic'),
}
EARLY = 5                 # cycles of held-out loss the prospective reading uses


# --------------------------------------------------------------------------- #
def read_table(path):
    with open(path) as fh:
        head = fh.readline().replace('#', ' ').split()
        rows = []
        for line in fh:
            f = line.replace('#', ' ').split()
            if len(f) == len(head):
                rows.append(dict(zip(head, f)))
    return rows


def variance_components(groups):
    """One-way split of a list of groups of values: SS, eta^2, F, SDs."""
    vals = [v for g in groups for v in g]
    n, k = len(vals), len(groups)
    gm = sum(vals) / n
    ssb = sum(len(g) * (sum(g) / len(g) - gm) ** 2 for g in groups)
    ssw = sum(sum((v - sum(g) / len(g)) ** 2 for v in g) for g in groups)
    msb = ssb / (k - 1) if k > 1 else float('nan')
    msw = ssw / (n - k) if n > k else float('nan')
    nbar = n / k
    var_b = max(0.0, (msb - msw) / nbar) if msw == msw else float('nan')
    marginal = math.sqrt(sum((v - gm) ** 2 for v in vals) / (n - 1))
    return dict(n=n, k=k, ss_between=ssb, ss_within=ssw,
                eta2=ssb / (ssb + ssw) if (ssb + ssw) > 0 else float('nan'),
                F=msb / msw if msw else float('inf'),
                p=f_sf(msb / msw, k - 1, n - k) if msw else 0.0,
                sd_within=math.sqrt(msw) if msw == msw else float('nan'),
                sd_between=math.sqrt(var_b), sd_marginal=marginal,
                reduction=marginal / math.sqrt(msw) if msw else float('inf'))


def exact_perm_grouping(values, sizes):
    """Share of assignments of ``values`` to groups of ``sizes`` with SS_between
    at least the observed one.  Exhaustive, so it reports its own floor."""
    n = len(values)
    gm = sum(values) / n

    def ssb_of(parts):
        return sum(len(p) * (sum(p) / len(p) - gm) ** 2 for p in parts)

    def split(seq):
        out, i = [], 0
        for s in sizes:
            out.append(list(seq[i:i + s]))
            i += s
        return out

    obs = ssb_of(split(values))
    total = atleast = 0
    best = -1.0
    for perm in itertools.permutations(range(n)):
        v = [values[i] for i in perm]
        s = ssb_of(split(v))
        total += 1
        if s >= obs - 1e-9:
            atleast += 1
        if s > best:
            best = s
    floor = 0
    for perm in itertools.permutations(range(n)):
        v = [values[i] for i in perm]
        if ssb_of(split(v)) >= best - 1e-9:
            floor += 1
    return dict(assignments=total, at_least_observed=atleast, p=atleast / total,
                maximal_ss=best, observed_ss=obs,
                at_maximum=bool(abs(obs - best) < 1e-9),
                floor_p=floor / total)


def prediction_interval_width(sd, k, alpha=0.05):
    """Width of a 95% interval for one further unit from k units of spread sd."""
    return 2 * t_crit(k - 1, alpha) * sd * math.sqrt(1.0 + 1.0 / k)


# --------------------------------------------------------------------------- #
def run(results='analysis/results', data='data'):
    mins = {r['run']: r for r in read_table(os.path.join(data, 'htraj_min.dat'))}
    mon = read_table(os.path.join(data, 'htraj_monitored.dat'))
    traj = read_table(os.path.join(data, 'htraj50.dat'))

    # ---------------- the six original runs, grouped by generator ---------- #
    by_gen = {}
    for lab, (gen, arm, stem) in ORIGINAL.items():
        by_gen.setdefault(gen, []).append(float(mins[lab]['probe_cycle_min']))
    gen_names = sorted(by_gen, key=lambda g: sum(by_gen[g]) / len(by_gen[g]))
    groups = [by_gen[g] for g in gen_names]
    vc_gen = variance_components(groups)
    flat = [v for g in groups for v in g]
    perm_gen = exact_perm_grouping(flat, [len(g) for g in groups])

    pi_marginal = prediction_interval_width(vc_gen['sd_marginal'], len(flat))
    pi_within = prediction_interval_width(vc_gen['sd_within'], 2) \
        if vc_gen['sd_within'] > 0 else 0.0
    # the honest within-group interval uses the pooled within SD on its own df
    df_w = vc_gen['n'] - vc_gen['k']
    pi_within_pooled = 2 * t_crit(df_w) * vc_gen['sd_within'] * math.sqrt(1.0 + 1.0 / 2)

    # ---------------- the monitored pipeline, grouped by arm --------------- #
    by_arm = {}
    for r in mon:
        by_arm.setdefault(r['arm'], []).append(float(r['cycle_min']))
    arm_names = sorted(by_arm, key=lambda a: sum(by_arm[a]) / len(by_arm[a]))
    vc_arm = variance_components([by_arm[a] for a in arm_names])
    flat_arm = [v for a in arm_names for v in by_arm[a]]
    perm_arm = exact_perm_grouping(flat_arm, [len(by_arm[a]) for a in arm_names])

    # ---------------- the prospective reading ------------------------------ #
    # slope of log held-out loss over the first EARLY cycles, per run; known at
    # cycle 5 and therefore usable before the turn
    cyc = [int(r['cycle']) for r in traj]
    early = {}
    for lab, (gen, arm, stem) in ORIGINAL.items():
        col = stem + '_H'
        vals = [(c, float(r[col])) for c, r in zip(cyc, traj) if c <= EARLY]
        xs = [c for c, _ in vals]
        ys = [math.log(v) for _, v in vals]
        xb, yb = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - xb) ** 2 for x in xs)
        early[lab] = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / den
    turns = {lab: float(mins[lab]['probe_cycle_min']) for lab in ORIGINAL}

    # at the generator level, which is the unit this covariate has
    gen_slope, gen_turn = [], []
    for g in gen_names:
        labs = [l for l, v in ORIGINAL.items() if v[0] == g]
        gen_slope.append(sum(early[l] for l in labs) / len(labs))
        gen_turn.append(sum(turns[l] for l in labs) / len(labs))
    rho_gen = spearman(gen_slope, gen_turn)
    # exact permutation over the 3! orderings of three generators
    orders = list(itertools.permutations(range(len(gen_names))))
    conc = sum(1 for o in orders
               if spearman([gen_slope[i] for i in o], gen_turn) >= rho_gen - 1e-12)
    rho_run = spearman([early[l] for l in ORIGINAL], [turns[l] for l in ORIGINAL])

    s45 = None
    p45 = os.path.join(results, 's45_conformal_stop.json')
    if os.path.exists(p45):
        with open(p45) as fh:
            r45 = json.load(fh)
        for k in ('turn_prediction', 'turn', 'prediction'):
            if k in r45:
                s45 = r45[k]
                break

    out = dict(
        early_cycles=EARLY,
        original=dict(
            runs={l: dict(generator=ORIGINAL[l][0], arm=ORIGINAL[l][1],
                          turn=turns[l], early_log_slope=early[l]) for l in ORIGINAL},
            generators=gen_names,
            turns_by_generator={g: by_gen[g] for g in gen_names},
            variance_components=vc_gen, permutation=perm_gen,
            prediction_interval=dict(
                marginal_width=pi_marginal, within_width=pi_within_pooled,
                narrowing=pi_marginal / pi_within_pooled if pi_within_pooled else float('inf'),
                target_width=10.0,
                meets_target=bool(pi_within_pooled <= 10.0))),
        monitored=dict(arms=arm_names, turns_by_arm={a: by_arm[a] for a in arm_names},
                       variance_components=vc_arm, permutation=perm_arm),
        prospective=dict(
            generator_level=dict(n=len(gen_names), rho=rho_gen,
                                 orderings=len(orders), as_extreme=conc,
                                 p=conc / len(orders), floor_p=1.0 / len(orders)),
            run_level_rho=rho_run,
            slopes={g: s for g, s in zip(gen_names, gen_slope)},
            turns={g: t for g, t in zip(gen_names, gen_turn)}),
        s45_turn_prediction=s45,
        headline=dict(
            eta2_generator=vc_gen['eta2'],
            sd_within=vc_gen['sd_within'], sd_marginal=vc_gen['sd_marginal'],
            reduction=vc_gen['reduction'], required_reduction=2.9,
            pi_marginal=pi_marginal, pi_within=pi_within_pooled,
            permutation_p=perm_gen['p'], permutation_floor=perm_gen['floor_p'],
            at_permutation_floor=perm_gen['at_maximum'],
            eta2_arm_monitored=vc_arm['eta2']),
    )

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's64_turn_covariate.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'turncov.dat'), 'w') as fh:
        fh.write('run generator arm turn early_log_slope\n')
        for l in sorted(ORIGINAL, key=lambda l: turns[l]):
            fh.write('%s %s %s %.0f %.4f\n'
                     % (l, ORIGINAL[l][0], ORIGINAL[l][1], turns[l], early[l]))
        for r in mon:
            fh.write('mon-%s-%s monitored_pipeline %s %s nan\n'
                     % (r['arm'], r['seed'], r['arm'], r['cycle_min']))

    print('s64 the turn is a generator property, not a run property')
    print('  turns by generator: ' + '; '.join(
        '%s %s' % (g, [int(v) for v in by_gen[g]]) for g in gen_names))
    v = vc_gen
    print('  the generator takes %.4f of the turn\'s spread (F = %.1f on %d and %d df, '
          'p = %.4f)' % (v['eta2'], v['F'], v['k'] - 1, v['n'] - v['k'], v['p']))
    print('    within-generator SD %.3f cycles against a marginal SD of %.3f: a reduction '
          'of %.2f, where Appendix C needs %.1f'
          % (v['sd_within'], v['sd_marginal'], v['reduction'], 2.9))
    pg = perm_gen
    print('    exact permutation over all %d assignments: p = %.4f, and the design\'s floor '
          'is %.4f, which the observed grouping %s'
          % (pg['assignments'], pg['p'], pg['floor_p'],
             'attains' if pg['at_maximum'] else 'does not attain'))
    pi = out['original']['prediction_interval']
    print('  the 95%% prediction interval for one further run: %.1f cycles marginally, '
          '%.1f within a known generator (%.1f times narrower), target 10.0 -> %s'
          % (pi['marginal_width'], pi['within_width'], pi['narrowing'],
             'met' if pi['meets_target'] else 'not met'))
    print('  the monitored pipeline, grouped by arm: turns %s, eta^2 = %.4f, exact '
          'permutation p = %.4f (floor %.4f)'
          % ('; '.join('%s %s' % (a, [int(x) for x in by_arm[a]]) for a in arm_names),
             vc_arm['eta2'], perm_arm['p'], perm_arm['floor_p']))
    pr = out['prospective']['generator_level']
    print('  prospective: the log-slope of the held-out loss over cycles 1-%d, known at '
          'cycle %d, orders the three generators\' turns with rho = %+.3f (exact p = %.4f '
          'over %d orderings, floor %.4f); at the run level rho = %+.3f'
          % (EARLY, EARLY, pr['rho'], pr['p'], pr['orderings'], pr['floor_p'], rho_run))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
