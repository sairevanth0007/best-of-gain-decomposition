#!/usr/bin/env python3
"""The two component-ablation figures, in the style of the other forty-nine.

Kept as its own module rather than appended to make_figures.py so that these
figures can be rebuilt without touching the file the other figures are in.
Greyscale only, so they read in monochrome (JAIR rule), and the panel letters
are in the titles, as they are in every other figure of this project.

`fig_ablation.pdf` is the ablation itself: the deletion per generator, the
contrast on every recorded outcome, what the component is worth channel by
channel, and the same channels against the dose.  `fig_ablation_deff.pdf` is
the sensitivity of all of it to the one assumption that is not a measurement
--- how many independent observations the candidates carry --- and what the
design can detect at each value of it.

Reads analysis/results/s81_component_ablation.json.  Writes
figures/fig_ablation.pdf and figures/fig_ablation_deff.pdf.
"""
import importlib.util
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.6, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.labelsize': 8, 'lines.linewidth': 1.0,
                     'figure.dpi': 200, 'font.family': 'serif', 'pdf.fonttype': 42})
GREY = ['0.0', '0.35', '0.6']
MK = ['o', 's', '^', 'v', 'D', '*', 'P']
SHORT = {'valid': 'valid', 'shape': 'shape', 'interface': 'interface',
         'no code': 'no code', 'syntax/import': 'syntax', 'other': 'other',
         'floor': 'floor'}
ANN = 7.0   # the annotation size: one step down from the base, and the floor


def _s81(results):
    return json.load(open(os.path.join(results, 's81_component_ablation.json')))


def fig_ablation(results, figdir, fig_out=None):
    s = _s81(results)
    cats, gens = s['design']['categories'], s['design']['generators']
    comp, dose = s['per_category'], s['dose_response']['per_category']
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 5.0))
    (axa, axb), (axc, axd) = ax

    # (a) the primary endpoint, one pair per generator.  The bars are Wilson
    # intervals on the effective sample size of each arm, so they count runs.
    pg = s['primary_validity']['per_generator']
    for i, g in enumerate(gens):
        v = pg[g]
        for val, ci, c, mk, lab in ((v['p_ft'], v['ci_ft_cluster'], GREY[0], 'o',
                                     'fine-tuning present'),
                                    (v['p_fz'], v['ci_fz_cluster'], GREY[2], 's',
                                     'fine-tuning ablated')):
            axa.errorbar([i], [val], yerr=[[val - ci[0]], [ci[1] - val]],
                         color=c, marker=mk, ms=4.4, mfc='white', mew=0.9,
                         capsize=2.2, lw=0.9, ls='none',
                         label=lab if i == 0 else None)
    axa.set_xticks(range(len(gens)))
    axa.set_xticklabels(gens, fontsize=7)
    axa.set_xlim(-0.5, len(gens) - 0.5)
    axa.set_ylabel('share of candidates valid')
    axa.set_ylim(0.12, 0.94)
    axa.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    axa.set_title('(a) deleting the fine-tuning, per generator', fontsize=8)
    axa.legend(frameon=False, loc='upper center', ncol=2, fontsize=ANN,
               columnspacing=1.0, handletextpad=0.4)
    axa.grid(axis='y', alpha=0.2, lw=0.4)

    # (b) every recorded outcome's contrast, with the interval a reader of s4
    # would compute beside the interval the run clustering supports
    ys = list(range(len(cats)))[::-1]
    for y, c in zip(ys, cats):
        v = comp[c]
        axb.plot(v['ci_naive'], [y, y], color=GREY[2], lw=3.0,
                 solid_capstyle='butt',
                 label='candidates independent' if c == cats[0] else None)
        axb.plot(v['ci_cluster'], [y, y], color=GREY[0], lw=1.0,
                 label='clustered in runs' if c == cats[0] else None)
        axb.plot([v['risk_diff']], [y], marker='o', ms=3.6, color=GREY[0],
                 mfc='white', mew=0.8, ls='none')
        if v['significant_holm']:
            axb.annotate('*', xy=(v['ci_cluster'][1] + 0.012, y), fontsize=9,
                         va='center', ha='left')
    # the zero rule spans the data only, leaving the band below it for the key
    axb.plot([0.0, 0.0], [-0.45, len(cats) - 0.55], color='0.0', lw=0.6, ls=':')
    axb.set_yticks(ys)
    axb.set_yticklabels([SHORT[c] for c in cats], fontsize=7)
    axb.set_ylim(-1.35, len(cats) - 0.5)
    axb.set_xlim(-0.33, 0.40)
    axb.set_xlabel('share present $-$ share ablated')
    axb.set_title('(b) the contrast on every outcome ($*$: Holm)', fontsize=8)
    axb.legend(frameon=False, loc='lower left', fontsize=ANN, ncol=1,
               handletextpad=0.5, borderaxespad=0.15)
    axb.grid(axis='x', alpha=0.2, lw=0.4)

    # (c) what the component is worth channel by channel.  The sum is an
    # identity, so the bars add to the net and the signs are the finding.
    dec = s['decomposition']
    ch = dec['channels']
    chans = sorted(ch, key=lambda c: -ch[c]['contribution'])
    yy = list(range(len(chans)))[::-1]
    for y, c in zip(yy, chans):
        v = ch[c]
        col = GREY[0] if v['contribution'] > 0 else GREY[2]
        axc.barh([y], [v['contribution']], height=0.5, color=col,
                 edgecolor='0.0', lw=0.5)
        axc.plot(v['ci_cluster'], [y, y], color='0.0', lw=0.8)
        right = v['contribution'] > 0
        axc.annotate('%+.1f' % (100 * v['contribution']),
                     xy=((v['ci_cluster'][1] + 0.008) if right
                         else (v['ci_cluster'][0] - 0.008), y),
                     ha='left' if right else 'right', va='center', fontsize=ANN)
    axc.axvline(0.0, color='0.0', lw=0.6)
    axc.axvline(dec['net_validity_diff'], color='0.0', lw=0.9, ls='--')
    axc.annotate('net %+.1f' % (100 * dec['net_validity_diff']),
                 xy=(dec['net_validity_diff'] - 0.004, -1.05),
                 ha='right', va='bottom', fontsize=ANN)
    axc.set_yticks(yy)
    axc.set_yticklabels([SHORT[c] for c in chans], fontsize=7)
    axc.set_xlim(-0.21, 0.335)
    axc.set_ylim(-1.3, len(chans) - 0.45)
    axc.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    axc.set_xticklabels(['$-$10', '0', '10', '20', '30'])
    axc.set_xlabel('points of validity bought through this failure mode')
    axc.set_title('(c) one channel opens as four close', fontsize=8)
    axc.grid(axis='x', alpha=0.2, lw=0.4)

    # (d) the second leg: the same channels against the dose, at eleven degrees
    # of freedom instead of two.  A filled dot survives Holm.
    ys2 = list(range(len(cats)))[::-1]
    for y, c in zip(ys2, cats):
        r = dose[c]['meta_random']
        for x in dose[c]['ft_rhos']:
            axd.plot([x], [y], marker='|', ms=3.4, color=GREY[2], mew=0.6)
        axd.plot([r[1], r[2]], [y, y], color=GREY[0], lw=1.0)
        axd.plot([r[0]], [y], marker='o', ms=3.8, color=GREY[0],
                 mfc=('0.0' if dose[c]['significant_holm'] else 'white'),
                 mew=0.8, ls='none')
        axd.annotate('%d/12' % dose[c]['n_positive'], xy=(1.30, y), ha='right',
                     va='center', fontsize=ANN)
    axd.axvline(0.0, color='0.0', lw=0.6, ls=':')
    axd.set_yticks(ys2)
    axd.set_yticklabels([SHORT[c] for c in cats], fontsize=7)
    axd.set_ylim(-0.7, len(cats) - 0.4)
    axd.set_xlim(-0.95, 1.32)
    axd.set_xlabel("Spearman $\\rho$ of the share against the cycle")
    axd.set_title('(d) the same channels against the dose, 12 runs', fontsize=8)
    axd.grid(axis='x', alpha=0.2, lw=0.4)

    # Methods: fig_ablation.pdf
    # 1. The 2x3x7 table of outcomes (two arms, three generator families, the
    #    seven recorded outcomes of a non-duplicate candidate) is recovered
    #    exactly from the shipped s4 report. The frozen-generator arm is the
    #    ablation of the fine-tuning: the loop, the settings, the seeds, the
    #    scorer, the archive and the corpus are all held fixed.
    # 2. (a) each generator's valid share in both arms. The bars are Wilson
    #    intervals divided by that arm's own measured design effect, so they
    #    count runs and not candidates.
    # 3. (b) the difference of shares for every outcome. The thick grey bar is
    #    the interval that treats candidates as independent, the thin black one
    #    the interval the run clustering supports; * marks the contrasts that
    #    survive Holm inside the seven-outcome family.
    # 4. (c) the validity difference split into the six failure channels. The
    #    split is an identity (residual 8e-17), so the bars add to the net,
    #    drawn as the dashed line; a bar below zero is a failure mode the
    #    fine-tuning opens rather than closes.
    # 5. (d) the pooled random-effects Spearman correlation of each outcome's
    #    share against the cycle index over the twelve fine-tuned runs, with
    #    the per-run values as ticks; a filled dot survives Holm.
    out = fig_out or os.path.join(figdir, 'fig_ablation.pdf')
    fig.tight_layout(pad=0.5)
    fig.savefig(out, bbox_inches='tight')
    return fig


def fig_ablation_deff(results, figdir, fig_out=None):
    s = _s81(results)
    cats = s['design']['categories']
    comp = s['per_category']
    spec = importlib.util.spec_from_file_location(
        's81mod', os.path.join(HERE, 's81_component_ablation.py'))
    s81 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s81)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    dm = s['clustering']['deff_contrast']
    dmax = s['clustering']['deff_whole_arm_fz']
    grid = [1 + 0.25 * i for i in range(0, int((dmax - 1) / 0.25) + 1)]
    n_ft, n_fz = s['design']['n_ft'], s['design']['n_fz']
    K = {tuple(k.split('|')): v for k, v in s['design']['table'].items()}
    gens = s['design']['generators']

    # (a) the p of every contrast against the number of independent
    # observations the candidates are assumed to carry.  Plotted as -log10(p)
    # on a linear axis so that nothing is clipped at a log axis's floor.
    for i, c in enumerate(cats):
        a = sum(K[('ft', g, c)] for g in gens)
        b = sum(K[('fz', g, c)] for g in gens)
        y = []
        for d in grid:
            p = s81.two_prop_cluster(a, n_ft, b, n_fz, d)[2]
            y.append(-math.log10(max(p, 1e-12)))
        ax[0].plot(grid, y, color=GREY[i % 3], ls=['-', '--', ':'][i // 3],
                   lw=1.0, label=SHORT[c])
    ax[0].axhline(-math.log10(0.05), color='0.0', lw=0.7)
    ax[0].annotate('$\\alpha$ = 0.05', xy=(dmax - 11.0, -math.log10(0.05) + 0.32),
                   fontsize=ANN)
    ax[0].axvline(dm, color='0.0', lw=0.7, ls='-.')
    ax[0].annotate('measured %.1f' % dm, xy=(dm + 0.7, 10.4), fontsize=ANN)
    ax[0].set_xlim(0.0, dmax + 13.0)
    ax[0].set_ylim(-0.4, 12.6)
    ax[0].set_xlabel('design effect assumed')
    ax[0].set_ylabel('$-\\log_{10} p$ of the contrast')
    ax[0].set_title('(a) what each contrast rests on', fontsize=8)
    ax[0].legend(frameon=False, loc='upper right', ncol=2, fontsize=ANN,
                 columnspacing=0.9, handletextpad=0.5, handlelength=1.6,
                 labelspacing=0.3)
    ax[0].grid(alpha=0.2, lw=0.4)

    # (b) the difference in validity the design can detect at 80% power,
    # against the same axis, with the difference actually observed
    p_base = s['power']['frozen_baseline']
    obs = abs(s['power']['observed_risk_diff'])
    mde = [s81.two_prop_mde(n_ft, n_fz, p_base, d) for d in grid]
    ax[1].plot(grid, mde, color=GREY[0], lw=1.1)
    ax[1].axhline(obs, color=GREY[0], lw=0.8, ls='--')
    ax[1].annotate('observed %+.3f' % s['power']['observed_risk_diff'],
                   xy=(1.5, obs + 0.024), fontsize=ANN)
    ax[1].axvline(dm, color='0.0', lw=0.7, ls='-.')
    ax[1].annotate('measured %.1f' % dm, xy=(dm + 1.0, 0.014), fontsize=ANN,
                   ha='left')
    cross = next((d for d, m in zip(grid, mde) if m >= obs), None)
    if cross is not None:
        ax[1].plot([cross], [obs], marker='o', ms=4.2, color='0.0',
                   mfc='white', mew=0.9)
        ax[1].annotate('runs out at %.0f' % cross, xy=(cross + 1.2, obs - 0.055),
                       fontsize=ANN, ha='left')
    ax[1].set_xlim(0.0, dmax + 1.5)
    ax[1].set_ylim(0.0, 0.345)
    ax[1].set_xlabel('design effect assumed')
    ax[1].set_ylabel('detectable difference at 80% power')
    ax[1].set_title('(b) what the design can still detect', fontsize=8)
    ax[1].grid(alpha=0.2, lw=0.4)

    # Methods: fig_ablation_deff.pdf
    # 1. Both panels sweep the one quantity in the ablation that is an
    #    assumption rather than a measurement: how many independent
    #    observations 3,082 candidates arriving in 15 runs carry. A design
    #    effect of 1 treats every candidate as independent; the dash-dotted
    #    line is the value measured in s13 for the frozen arm; the right-hand
    #    end is the same Kish formula at the whole-arm cluster size.
    # 2. (a) the two-proportion contrast of each recorded outcome between the
    #    two arms, its p plotted as -log10(p) so that nothing is clipped, with
    #    the 0.05 line. Where a curve crosses the line is the design effect at
    #    which that contrast stops being significant on its own.
    # 3. (b) the difference in valid share the design could detect at 80% power
    #    against the same axis, computed with the pooled null and unpooled
    #    alternative standard error on both arm sizes divided by the design
    #    effect, against a frozen baseline of 0.347. The dashed line is the
    #    difference observed; the open dot is where the two meet.
    out = fig_out or os.path.join(figdir, 'fig_ablation_deff.pdf')
    fig.tight_layout(pad=0.5)
    fig.savefig(out, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--figures', default='figures')
    ap.add_argument('--results', default='analysis/results')
    a = ap.parse_args()
    fig_ablation(a.results, a.figures)
    fig_ablation_deff(a.results, a.figures)
    print('wrote fig_ablation.pdf and fig_ablation_deff.pdf to', a.figures)
