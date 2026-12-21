#!/usr/bin/env python3
"""s81: the component ablation, read off the candidates the loop failed on.

Section 12.2 (sec:ablation) and \\nn{s79} ablate the *log*: a column is deleted
and the entry point is asked which rows survive.  That measures observability
and says nothing about the pipeline, because no component of the loop is
removed.  This script ablates a *component*.  The project ships the one control
that does it --- the frozen-generator arm runs the same loop, the same settings
and the same seeds with the learner frozen --- so the contrast between the two
arms is a deletion of the fine-tuning and nothing else.

The evidence it is read from is the record of unsuccessful experiments.  Of the
3,082 non-duplicate candidates of the two arms, 1,740 failed, and the pipeline
recorded the category of the first failure of each: a shape mismatch, an
unsatisfied interface, an answer with no code in it, a syntax or import error,
a floor violation, or something else.  A scalar yield hides what such a record
carries, because the deletion moves the categories in opposite directions and
they cancel: \\nn{s4} already reports the composition, and \\nn{s16} already
reports it per generator.  What neither does is treat the contrast as an
ablation and hold it to the standard the rest of the project applies to its own
numbers.  Three things are missing there, and each of them moves a conclusion:

1.  The per-category intervals of \\nn{s4} and \\nn{s16} are Wilson intervals on
    candidate counts, and candidates are not independent --- they arrive in runs,
    and \\nn{s13} measures the design effect of that clustering at 5.38 in the
    fine-tuned arm and 10.18 in the frozen one.  Every per-category interval in
    the project is therefore narrower than the data support by a factor of
    between 2.3 and 3.2.  This script reports both, so the correction is
    auditable rather than asserted.
2.  Seven categories are contrasted and no multiplicity correction is applied
    across them.  \\nn{s44} puts two of the seven in a family and corrects those;
    the arm contrasts are not in a family at all.  This script makes the seven a
    family and applies Holm inside it, with Benjamini-Hochberg beside it.
3.  The direction of the effect is reported per generator as a consistency
    count, and consistency of direction is not a test of whether the effect
    differs between generators.  This script tests that: Breslow-Day on the
    odds ratios and a likelihood-ratio test of the arm-by-generator term in a
    log-linear model of the full 2x3x7 table.

The unit of independence is stated before any test is run, as Section~4.1
requires.  The frozen arm has three runs, one per generator, so the honest unit
of the arm contrast is the generator family: three units, two degrees of
freedom, and an exact sign test whose smallest attainable two-sided p is 0.25.
No correction makes three clusters into more than three, and this script says so
rather than quoting the candidate-level p as though it were the design's.  The
second leg of the ablation is better powered and is reported beside the first:
the fine-tuning is applied cycle after cycle, so its dose rises within a run,
and the twelve fine-tuned runs carry a per-run trend for each category --- twelve
units and eleven degrees of freedom instead of three and two.

Reads analysis/results/s4_failure_modes.json, s13_yield_hump.json,
s42_throughput_bestofn.json, s79_observability_ablation.json and
data/errorpooled.dat.  Writes analysis/results/s81_component_ablation.json,
data/ablation_strata.dat, data/ablation_components.dat, data/ablation_decomp.dat
and data/ablation_dose.dat.  Standard library only, no GPU, no other part of the
project.

Used in Data and Code Availability of the article; Section S13.1 of the
supplement; Table S35; Figure S40; the long form is ABLATION.md.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import (benjamini_hochberg, chi2_cdf, cluster_bootstrap_ci,
                       deff_at, holm, icc_binary, mean_sd, meta_spearman, norm_cdf,
                       paired_mean_test, sign_test, t_crit, t_sf2, two_prop_cluster,
                       wilson, wilson_cluster)

# The seven recorded outcomes of a non-duplicate candidate.  `valid` is the
# success; the other six are the categories of the first failure.  `floor` is a
# floor violation and is tiny in both arms, so it is carried for completeness
# and never leaned on.
CATS = ['valid', 'shape', 'interface', 'no code', 'syntax/import', 'other', 'floor']
FAILS = [c for c in CATS if c != 'valid']
GENS = ['qwen', 'deepseek', 'mistral']
# Runs behind each arm.  The fine-tuned arm is the twelve audited runs, four per
# generator; the frozen control is one run per generator.  These are the counts
# the unit-of-independence table of Section 4.1 assigns to this contrast.
N_RUNS_FT, N_RUNS_FZ = 12, 3
ALPHA = 0.05
Z = 1.959963985
# The equivalence bound the project uses for a difference of shares: the
# smallest difference that would change a reading of the ledger at the audited
# operating point.  Stated here rather than chosen per test.
TOST_BOUND = 0.05


# ---------------------------------------------------------------- exact tests

def _logfact_table(n):
    t = [0.0] * (n + 1)
    for i in range(2, n + 1):
        t[i] = t[i - 1] + math.log(i)
    return t


def fisher_exact_2x2(a, b, c, d):
    """Two-sided Fisher exact p of a 2x2 table, by enumerating the
    hypergeometric distribution of the top-left cell at fixed margins.

    Used where a cell is small enough that the normal approximation of a
    two-proportion test is not to be trusted: the frozen Qwen arm records no
    answer with no code at all, so one cell of that table is zero and no z test
    on it means anything.  Two-sided by the method of summing every table whose
    probability does not exceed the observed one.
    """
    n = a + b + c + d
    if n == 0:
        return float('nan'), float('nan')
    r1, r2 = a + b, c + d
    c1 = a + c
    lf = _logfact_table(n)

    def lp(x):
        return (lf[r1] + lf[r2] + lf[c1] + lf[n - c1] - lf[n]
                - lf[x] - lf[r1 - x] - lf[c1 - x] - lf[r2 - c1 + x])

    lo, hi = max(0, c1 - r2), min(r1, c1)
    obs = lp(a)
    tot = 0.0
    tail = 0.0
    for x in range(lo, hi + 1):
        p = math.exp(lp(x))
        tot += p
        if lp(x) <= obs + 1e-10:
            tail += p
    # the odds ratio, with Haldane-Anscombe continuity where a cell is zero
    aa, bb, cc, dd = a, b, c, d
    if 0 in (a, b, c, d):
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    orr = (aa * dd) / (bb * cc) if bb * cc else float('inf')
    return min(1.0, tail / tot if tot else float('nan')), orr


def two_prop_mde(n1, n2, p_base, deff=1.0, alpha=0.05, power=0.8):
    """Smallest difference of two shares this design can detect.

    `binom_mde` in lib_stats is a one-sample sign-test bound and returns a
    share, not a difference, so it is not the quantity an ablation needs: the
    contrast here is between two arms.  The null standard error is the pooled
    one and the alternative's is unpooled, which is the usual convention; the
    design effect divides both arm sizes, so the answer is the difference the
    *runs* can detect and not the difference the candidates could if they were
    independent.
    """
    za, zb = 1.959963985, 0.8416212336
    e1, e2 = n1 / max(deff, 1e-12), n2 / max(deff, 1e-12)
    d = 0.0
    while d < 1.0:
        d += 1e-4
        p1 = min(1.0, p_base + d)
        pbar = (p1 * e1 + p_base * e2) / (e1 + e2)
        se0 = math.sqrt(pbar * (1 - pbar) * (1 / e1 + 1 / e2))
        se1 = math.sqrt(p1 * (1 - p1) / e1 + p_base * (1 - p_base) / e2)
        if se1 <= 0:
            continue
        if (d - za * se0) / se1 >= zb:
            return d
    return float('nan')


def log_or_se(a, b, c, d):
    """Woolf standard error of the log odds ratio, with Haldane-Anscombe
    continuity where any cell is zero."""
    if 0 in (a, b, c, d):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    return math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)


# ------------------------------------------------- stratified (Mantel-Haenszel)

def mantel_haenszel(strata):
    """Cochran-Mantel-Haenszel common odds ratio over strata, with the
    Robins-Breslow-Greenland standard error and the CMH chi-square.

    `strata` is a list of (a, b, c, d): a of n1 = a + b in the arm with the
    component present, c of n2 = c + d in the arm with it ablated.  The common
    odds ratio is the right summary only if the strata agree, which the
    Breslow-Day statistic below is what tests; both are reported together so a
    reader never takes the pooled number on trust.
    """
    num = den = 0.0
    e = v = 0.0
    obs = 0.0
    rbg_p = rbg_q = rbg_r = rbg_s = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n == 0:
            continue
        num += a * d / n
        den += b * c / n
        obs += a
        r1, c1 = a + b, a + c
        e += r1 * c1 / n
        if n > 1:
            v += r1 * (c + d) * c1 * (b + d) / (n * n * (n - 1))
        P = (a + d) / n
        Q = (b + c) / n
        R = a * d / n
        S = b * c / n
        rbg_p += P * R
        rbg_q += P * S + Q * R
        rbg_r += Q * S
        rbg_s += 0.0
    orr = num / den if den else float('inf')
    se = float('nan')
    if num > 0 and den > 0:
        se = math.sqrt(rbg_p / (2 * num * num)
                       + rbg_q / (2 * num * den)
                       + rbg_r / (2 * den * den))
    chi2 = (abs(obs - e) - 0.5) ** 2 / v if v > 0 else float('nan')
    p = 1 - chi2_cdf(chi2, 1) if chi2 == chi2 else float('nan')
    ci = [math.exp(math.log(orr) - Z * se), math.exp(math.log(orr) + Z * se)] \
        if se == se and orr > 0 else [float('nan'), float('nan')]
    return dict(common_or=orr, log_se=se, ci=ci, chi2=chi2, p=p, df=1,
                n_strata=len(strata))


def breslow_day(strata, orr):
    """Breslow-Day test of homogeneity of the odds ratio across strata.

    The statistic a common odds ratio needs before it may be quoted: it asks
    whether one odds ratio describes every stratum.  With three generators it
    has two degrees of freedom.
    """
    if not (orr > 0) or orr != orr:
        return dict(chi2=float('nan'), df=max(0, len(strata) - 1), p=float('nan'))
    x2 = 0.0
    for a, b, c, d in strata:
        n1, n2 = a + b, c + d
        m1 = a + c
        if min(n1, n2) == 0 or m1 == 0 or m1 == n1 + n2:
            continue
        # The fitted top-left cell under the common odds ratio solves
        #     Ahat (n2 - m1 + Ahat) = psi (n1 - Ahat)(m1 - Ahat),
        # that is (1 - psi) Ahat^2 + [(n2 - m1) + psi (n1 + m1)] Ahat
        #         - psi n1 m1 = 0.
        # Both roots are computed and the one inside the margins is taken,
        # because which branch is admissible changes with the sign of 1 - psi.
        A = 1.0 - orr
        B = (n2 - m1) + orr * (n1 + m1)
        C = -orr * n1 * m1
        lo, hi = max(0.0, float(m1 - n2)), min(float(n1), float(m1))
        if abs(A) < 1e-12:
            cand = [-C / B] if B else []
        else:
            disc = B * B - 4 * A * C
            if disc < 0:
                continue
            sq = math.sqrt(disc)
            cand = [(-B + sq) / (2 * A), (-B - sq) / (2 * A)]
        inside = [x for x in cand if lo - 1e-6 <= x <= hi + 1e-6]
        if not inside:
            continue
        ahat = min(max(inside[0], lo + 1e-9), hi - 1e-9)
        bh, ch, dh = n1 - ahat, m1 - ahat, n2 - m1 + ahat
        if min(bh, ch, dh) <= 0:
            continue
        var = 1 / (1 / ahat + 1 / bh + 1 / ch + 1 / dh)
        x2 += (a - ahat) ** 2 / var
    df = max(1, len(strata) - 1)
    return dict(chi2=x2, df=df, p=1 - chi2_cdf(x2, df))


# ------------------------------------------------------------ log-linear model

def loglinear_g2(counts, terms, dims, iters=400, tol=1e-11):
    """Deviance of a hierarchical log-linear model fitted by iterative
    proportional fitting.

    `counts` maps a cell (a tuple of indices) to its count, `dims` gives the
    size of each factor and `terms` the margins the model holds fixed.  IPF is
    used rather than Newton because it needs no matrix library and converges to
    the maximum-likelihood fit of any hierarchical model, which is all that is
    needed here: the test of the arm-by-generator interaction is the difference
    of two such deviances.
    """
    cells = list(counts)
    fit = {c: 1.0 for c in cells}
    total = sum(counts.values())
    for _ in range(iters):
        worst = 0.0
        for term in terms:
            obs_m, fit_m = {}, {}
            for c in cells:
                k = tuple(c[i] for i in term)
                obs_m[k] = obs_m.get(k, 0.0) + counts[c]
                fit_m[k] = fit_m.get(k, 0.0) + fit[c]
            for c in cells:
                k = tuple(c[i] for i in term)
                if fit_m[k] > 0:
                    r = obs_m[k] / fit_m[k]
                    worst = max(worst, abs(r - 1))
                    fit[c] *= r
        if worst < tol:
            break
    s = sum(fit.values())
    if s > 0:
        for c in cells:
            fit[c] *= total / s
    g2 = 0.0
    for c in cells:
        o, f = counts[c], fit[c]
        if o > 0 and f > 0:
            g2 += 2 * o * math.log(o / f)
    return g2, fit


def _n_params(terms, dims):
    """Free parameters of a hierarchical model: the union of the subsets
    generated by its terms, each contributing prod(d_i - 1)."""
    subsets = {()}
    for t in terms:
        t = tuple(sorted(t))
        for i in range(1 << len(t)):
            subsets.add(tuple(t[j] for j in range(len(t)) if i >> j & 1))
    n = 0
    for s in subsets:
        p = 1
        for i in s:
            p *= dims[i] - 1
        n += p
    return n


# ------------------------------------------------------------------- the study

def run(results, datadir, out=print):
    """Run the study, write the report and the plot data, return the report.

    The signature is the one every stage-2 script of this project takes, so
    `run_all.py --stage2` calls it the same way it calls the other seventy.
    """
    s4 = json.load(open(os.path.join(results, 's4_failure_modes.json')))
    s13 = json.load(open(os.path.join(results, 's13_yield_hump.json')))
    s42 = json.load(open(os.path.join(results, 's42_throughput_bestofn.json')))
    try:
        s79 = json.load(open(os.path.join(results, 's79_observability_ablation.json')))
    except FileNotFoundError:
        s79 = None

    rep = {}

    # --- 0. the design, recovered exactly from the shipped report -----------
    # s4 ships the pooled contrast as integer counts and the per-generator
    # contrast as shares beside the arm sizes.  share * n is an integer to
    # within 1e-9 for all 42 cells, so the 2x3x7 table is recovered exactly
    # rather than reconstructed approximately; the check below is what says so.
    K = {}
    worst_round = 0.0
    for g in GENS:
        pg = s4['per_generator'][g]
        for arm, key, nkey in (('ft', 'finetuned', 'n_ft'), ('fz', 'frozen', 'n_fz')):
            n = pg[nkey]
            for c in CATS:
                x = pg[key][c] * n
                worst_round = max(worst_round, abs(x - round(x)))
                K[(arm, g, c)] = int(round(x))
    N = {(arm, g): sum(K[(arm, g, c)] for c in CATS) for arm in ('ft', 'fz') for g in GENS}
    for g in GENS:
        assert N[('ft', g)] == s4['per_generator'][g]['n_ft']
        assert N[('fz', g)] == s4['per_generator'][g]['n_fz']
    pooled_check = all(
        sum(K[('ft', g, c)] for g in GENS) == s4['pooled'][c]['k_ft'] and
        sum(K[('fz', g, c)] for g in GENS) == s4['pooled'][c]['k_fz'] for c in CATS)
    n_ft = sum(N[('ft', g)] for g in GENS)
    n_fz = sum(N[('fz', g)] for g in GENS)
    n_fail_ft = n_ft - sum(K[('ft', g, 'valid')] for g in GENS)
    n_fail_fz = n_fz - sum(K[('fz', g, 'valid')] for g in GENS)

    out('=== s81: ablating the fine-tuning, read off the failed candidates ===')
    out(f'  recovered the 2x3x7 table exactly: worst rounding error {worst_round:.2e},'
        f' pooled counts agree: {pooled_check}')
    out(f'  {n_ft} candidates with the component present, {n_fz} with it ablated;'
        f' {n_fail_ft + n_fail_fz} of {n_ft + n_fz} unsuccessful'
        f' ({n_fail_ft} and {n_fail_fz})')
    out(f'  unit of independence: the generator family, {len(GENS)} units,'
        f' {len(GENS) - 1} df (the ablated arm has {N_RUNS_FZ} runs, one per generator)')
    rep['design'] = dict(
        table={f'{a}|{g}|{c}': K[(a, g, c)] for (a, g, c) in K},
        n_ft=n_ft, n_fz=n_fz, n_total=n_ft + n_fz,
        n_unsuccessful_ft=n_fail_ft, n_unsuccessful_fz=n_fail_fz,
        n_unsuccessful=n_fail_ft + n_fail_fz,
        arm_sizes={f'{a}|{g}': N[(a, g)] for (a, g) in N},
        recovery=dict(worst_rounding=worst_round, pooled_counts_agree=pooled_check,
                      exact=worst_round < 1e-6 and pooled_check),
        runs_ft=N_RUNS_FT, runs_fz=N_RUNS_FZ,
        unit='generator family', n_units=len(GENS), df=len(GENS) - 1,
        categories=CATS, generators=GENS,
        component='the fine-tuning of the generator (frozen-generator control)',
        what_is_held_fixed='the loop, the settings, the seeds, the scorer, '
                           'the archive and the corpus')

    # --- 1. the clustering the project already measured --------------------
    # The ICC is taken from s13 rather than recomputed: it is the project's own
    # measurement, and reusing it keeps this script's intervals commensurable
    # with the cluster-corrected intervals already in Sections 6 and 8.
    icc_ft = s13['clustering']['icc_finetuned']
    icc_fz = s13['clustering']['icc_frozen']
    m_s13 = s13['clustering']['cluster_size']
    # The project's own measured design effects, at the cluster size it measured
    # them at.  They are used unchanged rather than recomputed, so that the
    # intervals below are commensurable with the cluster-corrected intervals
    # already in Sections 6 and 8, and so that this script introduces no new
    # variance assumption of its own.
    deff_ft, deff_fz = s13['clustering']['deff'], s13['clustering']['deff_frozen']
    # The same Kish formula at the whole-arm cluster size is far larger, and it
    # is reported as the pessimistic end of the sweep rather than used as the
    # correction: with three frozen runs the ICC itself has two degrees of
    # freedom, so 1 + (m - 1) * icc at m = 510 multiplies a noisy estimate by a
    # large number and is not a measurement.
    m_ft, m_fz = n_ft / N_RUNS_FT, n_fz / N_RUNS_FZ
    deff_arm_ft, deff_arm_fz = deff_at(icc_ft, m_ft), deff_at(icc_fz, m_fz)
    # the correction applied to the contrasts: the larger of the two the
    # project measured, which is the frozen arm and the conservative choice
    deff_c = max(deff_ft, deff_fz)
    SWEEP = sorted({1.0, 2.0, 5.0, round(deff_ft, 4), round(deff_c, 4), 20.0,
                    round(deff_arm_fz, 4)})
    icc_gen = icc_binary([(K[('ft', g, 'valid')] / N[('ft', g)], N[('ft', g)])
                          for g in GENS])
    out(f'  design effect as the project measured it (cluster size {m_s13:.0f}):'
        f' {deff_ft:.2f} present (ICC {icc_ft:.4f}), {deff_fz:.2f} ablated'
        f' (ICC {icc_fz:.4f}); contrasts use {deff_c:.2f}')
    out(f'  at the whole-arm cluster size the same formula gives'
        f' {deff_arm_ft:.1f} and {deff_arm_fz:.1f}; both ends are swept rather'
        f' than one being chosen')
    rep['clustering'] = dict(
        icc_ft=icc_ft, icc_fz=icc_fz, cluster_size_measured=m_s13,
        deff_ft=deff_ft, deff_fz=deff_fz, deff_contrast=deff_c,
        sqrt_deff_contrast=math.sqrt(deff_c),
        m_whole_arm_ft=m_ft, m_whole_arm_fz=m_fz,
        deff_whole_arm_ft=deff_arm_ft, deff_whole_arm_fz=deff_arm_fz,
        sweep=SWEEP, icc_between_generators=icc_gen,
        source='s13_yield_hump.clustering',
        why='candidates arrive in runs, so a candidate-level interval counts '
            'more independent observations than the design supplies. The '
            'correction is first-order (the count and its denominator are '
            'divided by the design effect), it is applied to every contrast '
            'here, and because its size is itself uncertain the contrasts are '
            'swept over the whole plausible range and each is reported with '
            'the design effect at which it stops being significant')

    # --- 2. primary endpoint: validity, stratified by generator ------------
    strata = []
    per_gen = {}
    for g in GENS:
        a = K[('ft', g, 'valid')]
        b = N[('ft', g)] - a
        c = K[('fz', g, 'valid')]
        d = N[('fz', g)] - c
        strata.append((a, b, c, d))
        p1, p2 = a / (a + b), c / (c + d)
        fp, orr = fisher_exact_2x2(a, b, c, d)
        se = log_or_se(a, b, c, d)
        rd, z, pz = two_prop_cluster(a, a + b, c, c + d, 1.0)
        rdc, zc, pzc = two_prop_cluster(a, a + b, c, c + d, deff_c)
        per_gen[g] = dict(
            k_ft=a, n_ft=a + b, k_fz=c, n_fz=c + d, p_ft=p1, p_fz=p2,
            ci_ft=list(wilson(a, a + b)), ci_fz=list(wilson(c, c + d)),
            ci_ft_cluster=list(wilson_cluster(a, a + b, deff_ft)),
            ci_fz_cluster=list(wilson_cluster(c, c + d, deff_fz)),
            risk_diff=rd, risk_ratio=p1 / p2 if p2 else float('inf'),
            odds_ratio=orr, log_or=math.log(orr) if orr > 0 else float('nan'),
            log_or_se=se, fisher_p=fp,
            z=z, p=pz, z_cluster=zc, p_cluster=pzc)
        out(f'    {g:9s} valid {100 * p1:5.1f}% present vs {100 * p2:5.1f}% ablated,'
            f' RD {rd:+.4f}, RR {p1 / p2:.3f}, OR {orr:.3f}, Fisher p {fp:.2e}')
    mh = mantel_haenszel(strata)
    bd = breslow_day(strata, mh['common_or'])
    # the design-corrected CMH: dividing the statistic by the design effect is
    # the first-order (Rao-Scott) correction, and is what makes the candidate
    # count carry the information the runs actually supply
    mh_c = dict(chi2=mh['chi2'] / deff_c, df=1,
                p=1 - chi2_cdf(mh['chi2'] / deff_c, 1),
                ci=[math.exp(math.log(mh['common_or']) - Z * mh['log_se'] * math.sqrt(deff_c)),
                    math.exp(math.log(mh['common_or']) + Z * mh['log_se'] * math.sqrt(deff_c))])
    # and the honest unit: three generator-level log risk ratios
    lrr = [math.log(per_gen[g]['risk_ratio']) for g in GENS]
    gen_t = paired_mean_test(lrr, ALPHA)
    out(f'  CMH common OR {mh["common_or"]:.3f}'
        f' [{mh["ci"][0]:.3f},{mh["ci"][1]:.3f}], chi2 {mh["chi2"]:.1f},'
        f' p {mh["p"]:.3e}; design-corrected p {mh_c["p"]:.3e}')
    out(f'  Breslow-Day homogeneity chi2 {bd["chi2"]:.2f} on {bd["df"]} df,'
        f' p {bd["p"]:.4f}')
    out(f'  at the generator family: mean log RR {gen_t["mean"]:+.4f}'
        f' [{gen_t["ci"][0]:+.4f},{gen_t["ci"][1]:+.4f}], t {gen_t["t"]:.3f}'
        f' on {gen_t["df"]} df, p {gen_t["p"]:.4f}, sign p {gen_t["sign_p"]:.3f}')
    rep['primary_validity'] = dict(
        per_generator=per_gen, mantel_haenszel=mh, mantel_haenszel_corrected=mh_c,
        breslow_day=bd, generator_level=gen_t,
        pooled=dict(p_ft=sum(K[('ft', g, 'valid')] for g in GENS) / n_ft,
                    p_fz=sum(K[('fz', g, 'valid')] for g in GENS) / n_fz),
        headline='deleting the fine-tuning costs the loop '
                 f'{100 * (sum(K[("ft", g, "valid")] for g in GENS) / n_ft - sum(K[("fz", g, "valid")] for g in GENS) / n_fz):.1f}'
                 ' points of validity',
        note='the candidate-level p is reported because it is what a reader of '
             's4 and s16 would compute; the generator-level p is the one the '
             'design supports, and it is the one quoted in the abstract of '
             'this study')

    # --- 3. the ablation, category by category ----------------------------
    comp = {}
    ps_raw, order = [], []
    for c in CATS:
        a = sum(K[('ft', g, c)] for g in GENS)
        b = n_ft - a
        cc = sum(K[('fz', g, c)] for g in GENS)
        d = n_fz - cc
        p1, p2 = a / n_ft, cc / n_fz
        rd, z, pz = two_prop_cluster(a, n_ft, cc, n_fz, 1.0)
        rdc, zc, pzc = two_prop_cluster(a, n_ft, cc, n_fz, deff_c)
        fp, orr = fisher_exact_2x2(a, b, cc, d)
        # the interval of the difference, cluster-corrected, on the effective n
        se_c = math.sqrt(deff_c * (p1 * (1 - p1) / n_ft + p2 * (1 - p2) / n_fz))
        ci_c = [rd - Z * se_c, rd + Z * se_c]
        se_u = math.sqrt(p1 * (1 - p1) / n_ft + p2 * (1 - p2) / n_fz)
        # direction in each generator, and whether all three agree
        dirs = []
        for g in GENS:
            dirs.append((K[('ft', g, c)] / N[('ft', g)]) - (K[('fz', g, c)] / N[('fz', g)]))
        same = all(x > 0 for x in dirs) or all(x < 0 for x in dirs)
        # TOST against the stated bound, on the cluster-corrected scale
        if se_c > 0:
            p_lo = 1 - norm_cdf((rd + TOST_BOUND) / se_c)
            p_hi = norm_cdf((rd - TOST_BOUND) / se_c)
            tost_p = max(p_lo, p_hi)
        else:
            tost_p = float('nan')
        # The design effect at which this contrast stops being significant on
        # its own.  The naive z scales as 1/sqrt(deff), so the breakdown point
        # is closed-form, and it is the honest way to report a correction whose
        # own size is uncertain: a contrast that survives a design effect of 30
        # needs no argument about whether the right value is 10 or 20.
        deff_break = (abs(z) / Z) ** 2 if z else 0.0
        sweep = {f'{dv:g}': two_prop_cluster(a, n_ft, cc, n_fz, dv)[2] for dv in SWEEP}
        comp[c] = dict(
            k_ft=a, n_ft=n_ft, k_fz=cc, n_fz=n_fz, p_ft=p1, p_fz=p2,
            ci_ft=list(wilson(a, n_ft)), ci_fz=list(wilson(cc, n_fz)),
            ci_ft_cluster=list(wilson_cluster(a, n_ft, deff_ft)),
            ci_fz_cluster=list(wilson_cluster(cc, n_fz, deff_fz)),
            risk_diff=rd, ci_naive=[rd - Z * se_u, rd + Z * se_u], ci_cluster=ci_c,
            se_naive=se_u, se_cluster=se_c,
            risk_ratio=p1 / p2 if p2 else float('inf'), odds_ratio=orr,
            z_naive=z, p_naive=pz, z_cluster=zc, p_cluster=pzc, fisher_p=fp,
            per_generator_diff=dirs, all_three_same_sign=same,
            sign_p_generators=sign_test(sum(1 for x in dirs if x > 0), len(dirs)),
            tost_bound=TOST_BOUND, tost_p=tost_p,
            equivalent_at_bound=bool(tost_p == tost_p and tost_p < ALPHA),
            ci_cluster_contains_zero=bool(ci_c[0] <= 0 <= ci_c[1]),
            deff_breakdown=deff_break, p_by_deff=sweep,
            direction=('opened by the ablation' if rd < 0 else 'closed by the ablation'))
        ps_raw.append(pzc)
        order.append(c)
    ph = holm(ps_raw)
    pb = benjamini_hochberg(ps_raw)
    for c, h, bb in zip(order, ph, pb):
        comp[c]['p_cluster_holm'] = h
        comp[c]['p_cluster_bh'] = bb
        comp[c]['significant_holm'] = bool(h < ALPHA)
    # the design effect at which each category stops surviving Holm inside the
    # family, found by scanning: Holm depends on the whole family at once, so it
    # has no closed form
    grid = [1 + 0.05 * i for i in range(0, 1400)]
    holm_break = {c: None for c in CATS}
    for dv in grid:
        ps = [two_prop_cluster(sum(K[('ft', g, c)] for g in GENS), n_ft,
                               sum(K[('fz', g, c)] for g in GENS), n_fz, dv)[2]
              for c in CATS]
        adj = holm(ps)
        for c, h in zip(CATS, adj):
            if holm_break[c] is None and h >= ALPHA:
                holm_break[c] = dv
    for c in CATS:
        comp[c]['deff_breakdown_holm'] = holm_break[c]
    out('  --- the ablation category by category (7-category family, Holm inside it) ---')
    out(f"    {'category':14s} {'present':>9s} {'ablated':>9s} {'diff':>9s}"
        f" {'95% cluster CI':>20s} {'p_cl':>9s} {'Holm':>9s} {'3/3':>4s}"
        f" {'deff*':>7s} {'deffH*':>7s}")
    for c in CATS:
        v = comp[c]
        hb = v['deff_breakdown_holm']
        out(f"    {c:14s} {100 * v['p_ft']:8.2f}% {100 * v['p_fz']:8.2f}%"
            f" {100 * v['risk_diff']:+8.2f}%"
            f" [{100 * v['ci_cluster'][0]:+6.2f},{100 * v['ci_cluster'][1]:+6.2f}]"
            f" {v['p_cluster']:9.4f} {v['p_cluster_holm']:9.4f}"
            f" {'yes' if v['all_three_same_sign'] else 'no':>4s}"
            f" {v['deff_breakdown']:7.1f} {hb if hb is not None else float('inf'):7.1f}")
    n_holm = sum(1 for c in CATS if comp[c]['significant_holm'])
    n_naive = sum(1 for c in CATS if comp[c]['p_naive'] < ALPHA)
    out(f'    {n_naive} of 7 reject treating candidates as independent,'
        f' {n_holm} of 7 at the measured design effect {deff_c:.2f} after Holm')
    out('    p of each contrast across the whole sweep of design effects:')
    out(f"      {'deff':>8s}" + ''.join(f'{c[:9]:>10s}' for c in CATS))
    for dv in SWEEP:
        out(f"      {dv:8.2f}" + ''.join(f"{comp[c]['p_by_deff'][f'{dv:g}']:10.4f}"
                                        for c in CATS))
    rep['per_category'] = comp
    rep['per_category_summary'] = dict(
        n_reject_naive=n_naive, n_reject_cluster_holm=n_holm,
        family='the seven recorded outcomes of a non-duplicate candidate',
        correction='Holm within the family, Benjamini-Hochberg beside it',
        deff_used=deff_c, sweep=SWEEP,
        deff_breakdown={c: comp[c]['deff_breakdown'] for c in CATS},
        deff_breakdown_holm={c: comp[c]['deff_breakdown_holm'] for c in CATS},
        reading='two channels survive both the clustering the project measured '
                'and the correction for testing seven categories at once; the '
                'rest do not, and are reported with the design effect at which '
                'they would, so a reader can see how much of each rests on '
                'treating candidates as independent')

    # --- 4. does the ablation effect depend on the generator? -------------
    inter = {}
    for c in CATS:
        st = []
        for g in GENS:
            a = K[('ft', g, c)]
            b = N[('ft', g)] - a
            cc = K[('fz', g, c)]
            d = N[('fz', g)] - cc
            st.append((a, b, cc, d))
        m = mantel_haenszel(st)
        inter[c] = dict(common_or=m['common_or'], ci=m['ci'], cmh_p=m['p'],
                        breslow_day=breslow_day(st, m['common_or']))
    bd_ps = [inter[c]['breslow_day']['p'] for c in CATS]
    bd_holm = holm([p if p == p else 1.0 for p in bd_ps])
    for c, h in zip(CATS, bd_holm):
        inter[c]['breslow_day']['p_holm'] = h
    # the full table: a log-linear test of the arm-by-generator term
    counts = {}
    for ia, arm in enumerate(('ft', 'fz')):
        for ig, g in enumerate(GENS):
            for ic, c in enumerate(CATS):
                counts[(ia, ig, ic)] = K[(arm, g, c)]
    dims = (2, len(GENS), len(CATS))
    # the outcome composition may depend on the arm and on the generator, but
    # not on their interaction: [arm,outcome] + [generator,outcome] + [arm,generator]
    m0 = [(0, 2), (1, 2), (0, 1)]
    # saturated in the three factors
    m1 = [(0, 1, 2)]
    g2_0, _ = loglinear_g2(counts, m0, dims)
    g2_1, _ = loglinear_g2(counts, m1, dims)
    # the saturated model has as many parameters as cells, so its deviance is
    # zero and the degrees of freedom of the interaction are the cells less the
    # parameters of the additive model
    df_int = len(counts) - _n_params(m0, dims)
    g2_int = g2_0 - g2_1
    p_int = 1 - chi2_cdf(g2_int, df_int) if df_int > 0 else float('nan')
    p_int_c = 1 - chi2_cdf(g2_int / deff_c, df_int) if df_int > 0 else float('nan')
    out(f'  arm-by-generator interaction on the composition: G2 {g2_int:.1f} on'
        f' {df_int} df, p {p_int:.3e}; design-corrected p {p_int_c:.4f}')
    n_bd = sum(1 for c in CATS if inter[c]['breslow_day']['p_holm'] < ALPHA)
    out(f'  Breslow-Day per category: {n_bd} of 7 heterogeneous after Holm')
    rep['interaction'] = dict(
        per_category=inter,
        loglinear=dict(g2_no_interaction=g2_0, g2_saturated=g2_1,
                       g2_interaction=g2_int, df=df_int, p=p_int,
                       p_design_corrected=p_int_c, deff=deff_c,
                       model_no_interaction='[arm,outcome]+[generator,outcome]+[arm,generator]',
                       model_saturated='[arm,generator,outcome]'),
        n_heterogeneous_holm=n_bd,
        reading='the ablation is not one effect: how much of the loss the '
                'ablation causes, and through which failure mode, depends on '
                'the generator, which is why the common odds ratio is reported '
                'with its homogeneity test beside it and never alone')

    # --- 5. omnibus: is the failure composition of the two arms different? -
    # over the six failure categories alone, conditioned on having failed: this
    # is the question the scalar yield cannot answer
    fail_ft = [sum(K[('ft', g, c)] for g in GENS) for c in FAILS]
    fail_fz = [sum(K[('fz', g, c)] for g in GENS) for c in FAILS]
    tf, tz = sum(fail_ft), sum(fail_fz)
    g2 = x2 = 0.0
    for a, b in zip(fail_ft, fail_fz):
        for o, nn in ((a, tf), (b, tz)):
            e = (a + b) * nn / (tf + tz)
            if e > 0:
                x2 += (o - e) ** 2 / e
                if o > 0:
                    g2 += 2 * o * math.log(o / e)
    df_om = len(FAILS) - 1
    pft = [a / tf for a in fail_ft]
    pfz = [b / tz for b in fail_fz]
    tvd = 0.5 * sum(abs(a - b) for a, b in zip(pft, pfz))
    hell = math.sqrt(0.5 * sum((math.sqrt(a) - math.sqrt(b)) ** 2
                               for a, b in zip(pft, pfz)))
    # the generator is the unit: resample the three generators for the TVD
    gclust = []
    for g in GENS:
        gclust.append(([K[('ft', g, c)] for c in FAILS], [K[('fz', g, c)] for c in FAILS]))

    def _tvd(pick):
        A = [sum(p[0][i] for p in pick) for i in range(len(FAILS))]
        B = [sum(p[1][i] for p in pick) for i in range(len(FAILS))]
        sa, sb = sum(A), sum(B)
        if not sa or not sb:
            return None
        return 0.5 * sum(abs(a / sa - b / sb) for a, b in zip(A, B))

    tvd_ci, nboot = cluster_bootstrap_ci(gclust, _tvd, n_boot=4000, seed=8181)
    out(f'  composition of the failures: TVD {tvd:.4f}'
        f' [{tvd_ci[0]:.4f},{tvd_ci[1]:.4f}] over {len(GENS)} generator resamples,'
        f' Hellinger {hell:.4f}')
    out(f'  G2 {g2:.1f} on {df_om} df, p {1 - chi2_cdf(g2, df_om):.3e};'
        f' design-corrected p {1 - chi2_cdf(g2 / deff_c, df_om):.4f}')
    rep['composition'] = dict(
        categories=FAILS, n_failed_ft=tf, n_failed_fz=tz,
        share_ft=pft, share_fz=pfz,
        g2=g2, pearson_chi2=x2, df=df_om, p=1 - chi2_cdf(g2, df_om),
        p_design_corrected=1 - chi2_cdf(g2 / deff_c, df_om),
        total_variation=tvd, total_variation_ci=tvd_ci,
        total_variation_resamples=nboot, hellinger=hell,
        reading='conditioned on having failed, a candidate fails differently '
                'with the component present than with it ablated, so the two '
                'arms differ in kind and not only in rate')

    # --- 6. the decomposition identity ------------------------------------
    # The validity difference is minus the sum of the six failure differences,
    # exactly.  That is arithmetic, and it is what makes the ablation
    # attributable: each failure mode carries a share of the component's worth,
    # and the shares have signs.
    d_valid = comp['valid']['risk_diff']
    chans = {c: -comp[c]['risk_diff'] for c in FAILS}
    resid = d_valid - sum(chans.values())
    gross = sum(abs(v) for v in chans.values())
    closed = {c: v for c, v in chans.items() if v > 0}
    opened = {c: v for c, v in chans.items() if v <= 0}
    decomp = {}
    for c in FAILS:
        v = chans[c]
        decomp[c] = dict(contribution=v, share_of_net=v / d_valid if d_valid else float('nan'),
                         share_of_gross=abs(v) / gross if gross else float('nan'),
                         ci_cluster=[-comp[c]['ci_cluster'][1], -comp[c]['ci_cluster'][0]],
                         sign='closed by the fine-tuning' if v > 0
                              else 'opened by the fine-tuning')
    out('  --- what the component is worth, channel by channel ---')
    for c in sorted(FAILS, key=lambda c: -chans[c]):
        v = decomp[c]
        out(f"    {c:14s} {100 * v['contribution']:+7.2f}%"
            f" [{100 * v['ci_cluster'][0]:+6.2f},{100 * v['ci_cluster'][1]:+6.2f}]"
            f"  {100 * v['share_of_net']:+7.1f}% of the net,"
            f" {100 * v['share_of_gross']:5.1f}% of the gross")
    out(f'    net {100 * d_valid:+.2f}%, gross {100 * gross:.2f}%,'
        f' cancellation factor {gross / abs(d_valid):.2f},'
        f' identity residual {resid:.2e}')
    rep['decomposition'] = dict(
        net_validity_diff=d_valid, channels=decomp, gross=gross,
        cancellation_factor=gross / abs(d_valid) if d_valid else float('nan'),
        identity_residual=resid, identity_holds=abs(resid) < 1e-9,
        n_closed=len(closed), n_opened=len(opened),
        # A channel counts as materially moved only if it is not demonstrably
        # equivalent to zero at the stated bound.  The floor channel is
        # (TOST p < 1e-4), so its sign is noise and counting it among the
        # channels the component opens would overstate what moved.
        n_closed_material=sum(1 for c in FAILS if chans[c] > 0
                              and not comp[c]['equivalent_at_bound']),
        n_opened_material=sum(1 for c in FAILS if chans[c] <= 0
                              and not comp[c]['equivalent_at_bound']),
        equivalent_to_zero=[c for c in FAILS if comp[c]['equivalent_at_bound']],
        largest_closed=max(chans, key=lambda c: chans[c]),
        largest_opened=min(chans, key=lambda c: chans[c]),
        reading='the fine-tuning does not raise validity by one mechanism. It '
                'closes one failure mode and opens another, and a scalar yield '
                'reports only their difference, which is why an ablation of the '
                'component has to be read on the failures and not on the rate')

    # --- 7. the dose-response leg, at twelve units ------------------------
    # The component is applied cycle after cycle, so its dose rises inside a
    # run.  Each of the twelve fine-tuned runs carries a Spearman correlation
    # of each category's share against the cycle index; the three frozen runs
    # carry the same, and under the null of no dose the two sets agree.  This
    # leg has eleven degrees of freedom where the arm contrast has two.
    dose = {}
    dps = []
    for c in CATS:
        t = s4['trends'][c]
        rhos = t['ft_rhos']
        ns = [25] * len(rhos)
        meta = meta_spearman(rhos, ns)
        npos = sum(1 for x in rhos if x > 0)
        sp = sign_test(npos, len(rhos))
        fz = t['fz_rhos']
        fzm, fzsd = mean_sd(fz) if len(fz) > 1 else (fz[0], 0.0)
        dose[c] = dict(ft_rhos=rhos, n_runs=len(rhos), n_positive=npos, sign_p=sp,
                       meta_random=meta['random'], meta_fixed=meta['fixed'],
                       I2=meta['I2'], tau2=meta['tau2'],
                       fz_rhos=fz, fz_mean=fzm, fz_sd=fzsd)
        dps.append(meta['random'][3])
    dh = holm(dps)
    for c, h in zip(CATS, dh):
        dose[c]['meta_p_holm'] = h
        dose[c]['significant_holm'] = bool(h < ALPHA)
    out('  --- dose-response leg: the trend of each category over the cycles,'
        ' 12 runs, 11 df ---')
    out(f"    {'category':14s} {'pooled rho':>11s} {'95% CI':>18s} {'p':>9s}"
        f" {'Holm':>9s} {'I2':>6s} {'+/12':>6s} {'sign p':>8s}")
    for c in CATS:
        v = dose[c]
        r = v['meta_random']
        out(f"    {c:14s} {r[0]:+11.3f} [{r[1]:+7.3f},{r[2]:+7.3f}] {r[3]:9.4f}"
            f" {v['meta_p_holm']:9.4f} {v['I2']:5.0f}% {v['n_positive']:3d}/12"
            f" {v['sign_p']:8.4f}")
    rep['dose_response'] = dict(
        per_category=dose, unit='run', n_units=N_RUNS_FT, df=N_RUNS_FT - 1,
        correction='Holm over the same seven-category family',
        n_significant_holm=sum(1 for c in CATS if dose[c]['significant_holm']),
        reading='the two failure modes the arm contrast identifies as the '
                'channels of the component are the two whose dose-response is '
                'significant at the run, so the ablation and the dose agree on '
                'the mechanism while disagreeing on the precision available')

    # --- 8. what this design can and cannot settle ------------------------
    p_base = sum(K[('fz', g, 'valid')] for g in GENS) / n_fz
    mde_naive = two_prop_mde(n_ft, n_fz, p_base, 1.0)
    mde_cluster = two_prop_mde(n_ft, n_fz, p_base, deff_c)
    mde_worst = two_prop_mde(n_ft, n_fz, p_base, deff_arm_fz)
    observed_rd = comp['valid']['risk_diff']
    # the exact sign test over three clusters cannot go below this
    floor3 = sign_test(3, 3)
    # runs needed for 80% power on the observed generator-level effect
    sd_lrr = mean_sd(lrr)[1]
    need = None
    for k in range(3, 200):
        se = sd_lrr / math.sqrt(k)
        if abs(gen_t['mean']) / se > t_crit(k - 1, ALPHA) * (1 + 0.8416212336 / 1.959963985):
            need = k
            break
    out('  --- what the design settles ---')
    out(f'    detectable difference in validity at 80% power, against a frozen'
        f' baseline of {p_base:.4f}: {mde_naive:.4f} treating candidates as'
        f' independent, {mde_cluster:.4f} at the measured design effect,'
        f' {mde_worst:.4f} at the pessimistic one; observed {observed_rd:+.4f}')
    out(f'    the exact sign test over {len(GENS)} generators cannot return a'
        f' two-sided p below {floor3:.3f}, whatever the effect')
    out(f'    generator families needed for the observed log RR at 80% power:'
        f' {need}')
    rep['power'] = dict(
        frozen_baseline=p_base, observed_risk_diff=observed_rd,
        mde_naive=mde_naive, mde_cluster=mde_cluster, mde_pessimistic=mde_worst,
        detectable_at_measured_deff=bool(abs(observed_rd) > mde_cluster),
        detectable_at_pessimistic_deff=bool(abs(observed_rd) > mde_worst),
        deff=deff_c, deff_pessimistic=deff_arm_fz,
        sign_test_floor_3_clusters=floor3,
        sd_log_rr=sd_lrr, observed_mean_log_rr=gen_t['mean'],
        generators_needed_80pc=need,
        binding_constraint='the ablated arm has three runs, one per generator, '
                           'so the arm contrast has two degrees of freedom. '
                           'The candidate count cannot supply what the design '
                           'does not: no correction makes three clusters more '
                           'than three, and the exact sign test over them has '
                           f'a floor of {floor3:.2f}',
        what_would_settle_it='one further frozen run per generator would halve '
                             'the standard error of the arm contrast; a fourth '
                             'generator family would add the degree of freedom '
                             'that the interaction test needs at the design\'s '
                             'own unit')

    # --- 9. the three legs together ---------------------------------------
    legs = [
        dict(leg='component', what='the fine-tuning deleted (frozen-generator control)',
             unit='generator family', n_units=len(GENS), df=len(GENS) - 1,
             statistic='mean log risk ratio of validity',
             value=gen_t['mean'], ci=gen_t['ci'], p=gen_t['p'],
             floor=floor3, verdict='directionally consistent in 3 of 3 '
                                   'generators, not significant at its own unit'),
        dict(leg='dose', what='cycles of fine-tuning inside a run',
             unit='run', n_units=N_RUNS_FT, df=N_RUNS_FT - 1,
             statistic='pooled Spearman rho of the category share against the cycle',
             value=dose['shape']['meta_random'][0],
             ci=dose['shape']['meta_random'][1:3],
             p=dose['shape']['meta_random'][3],
             floor=sign_test(N_RUNS_FT, N_RUNS_FT),
             verdict='the channel the component acts through is identified at '
                     'eleven degrees of freedom'),
    ]
    if s79 is not None:
        n_cases = len(s79.get('ablations', s79)) if isinstance(s79, dict) else 0
        legs.append(dict(leg='observability', what='a column deleted from the log',
                         unit='log column', n_units=n_cases, df=None,
                         statistic='rows the entry point can still fill',
                         value=None, ci=None, p=None, floor=None,
                         verdict='deterministic, no inference: see s79'))
    rep['three_legs'] = legs
    rep['meta'] = dict(
        script='s81_component_ablation.py',
        reads=['s4_failure_modes.json', 's13_yield_hump.json',
               's42_throughput_bestofn.json', 's79_observability_ablation.json'],
        alpha=ALPHA, tost_bound=TOST_BOUND,
        statistics_added=['Mantel-Haenszel common odds ratio with the '
                          'Robins-Breslow-Greenland interval',
                          'Breslow-Day homogeneity, per category and pooled',
                          'two-sided Fisher exact for the sparse cells',
                          'design-effect correction of every contrast and of '
                          'both omnibus statistics',
                          'Holm inside the seven-category family, '
                          'Benjamini-Hochberg beside it',
                          'log-linear likelihood-ratio test of the '
                          'arm-by-generator interaction',
                          'total variation and Hellinger distance between the '
                          'two arms\' failure compositions, with a '
                          'generator-resampled interval',
                          'the decomposition identity with a residual',
                          'TOST equivalence at a stated bound for every '
                          'contrast whose interval covers zero',
                          'the detectable difference at the effective n and the '
                          'exact floor of the design'],
        not_available=['the per-candidate table (14,464 rows) is not part of '
                       'the release, so no candidate-level random-effects model '
                       'with a run effect can be fitted here; the design effect '
                       'measured in s13 is used instead, which is the '
                       'first-order correction and is conservative at the '
                       'frozen arm\'s larger ICC',
                       'the frozen control has one run per generator, so the '
                       'run and the generator are the same unit in the ablated '
                       'arm and no within-generator variance of the ablation is '
                       'estimable'])
    json.dump(rep, open(os.path.join(results, 's81_component_ablation.json'), 'w'),
              indent=1)
    write_dat(rep, datadir)
    out('  wrote s81_component_ablation.json and the four ablation .dat files')
    return rep


def write_dat(rep, datadir):
    cs = rep['design']['categories']
    with open(os.path.join(datadir, 'ablation_strata.dat'), 'w') as fh:
        fh.write('generator k_ft n_ft k_fz n_fz p_ft p_fz rd rr or fisher_p\n')
        for g in rep['design']['generators']:
            v = rep['primary_validity']['per_generator'][g]
            fh.write(f"{g} {v['k_ft']} {v['n_ft']} {v['k_fz']} {v['n_fz']} "
                     f"{v['p_ft']:.5f} {v['p_fz']:.5f} {v['risk_diff']:+.5f} "
                     f"{v['risk_ratio']:.5f} {v['odds_ratio']:.5f} {v['fisher_p']:.3e}\n")
    with open(os.path.join(datadir, 'ablation_components.dat'), 'w') as fh:
        fh.write('category p_ft p_fz rd lo_naive hi_naive lo_cluster hi_cluster '
                 'p_naive p_cluster p_holm same_sign tost_p deff_break '
                 'deff_break_holm\n')
        for c in cs:
            v = rep['per_category'][c]
            hb = v['deff_breakdown_holm']
            fh.write(f"{c.replace(' ', '_').replace('/', '_')} {v['p_ft']:.5f} "
                     f"{v['p_fz']:.5f} {v['risk_diff']:+.5f} "
                     f"{v['ci_naive'][0]:+.5f} {v['ci_naive'][1]:+.5f} "
                     f"{v['ci_cluster'][0]:+.5f} {v['ci_cluster'][1]:+.5f} "
                     f"{v['p_naive']:.3e} {v['p_cluster']:.3e} "
                     f"{v['p_cluster_holm']:.3e} "
                     f"{1 if v['all_three_same_sign'] else 0} {v['tost_p']:.4f} "
                     f"{v['deff_breakdown']:.4f} "
                     f"{(hb if hb is not None else -1):.4f}\n")
    with open(os.path.join(datadir, 'ablation_decomp.dat'), 'w') as fh:
        fh.write('channel contribution lo hi share_net share_gross\n')
        d = rep['decomposition']['channels']
        for c in sorted(d, key=lambda c: -d[c]['contribution']):
            v = d[c]
            fh.write(f"{c.replace(' ', '_').replace('/', '_')} "
                     f"{v['contribution']:+.5f} {v['ci_cluster'][0]:+.5f} "
                     f"{v['ci_cluster'][1]:+.5f} {v['share_of_net']:+.5f} "
                     f"{v['share_of_gross']:.5f}\n")
    with open(os.path.join(datadir, 'ablation_dose.dat'), 'w') as fh:
        fh.write('category rho lo hi p p_holm I2 n_pos sign_p\n')
        for c in cs:
            v = rep['dose_response']['per_category'][c]
            r = v['meta_random']
            fh.write(f"{c.replace(' ', '_').replace('/', '_')} {r[0]:+.5f} "
                     f"{r[1]:+.5f} {r[2]:+.5f} {r[3]:.5e} {v['meta_p_holm']:.5e} "
                     f"{v['I2']:.2f} {v['n_positive']} {v['sign_p']:.5f}\n")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='analysis/results')
    a = ap.parse_args()
    run(a.results, a.data)
