#!/usr/bin/env python3
"""Which number of the trajectory transfers, and which does not.

Section 6.3 reduces the six held-out trajectories to one shape and two
run-specific numbers, the cycle of the minimum and its depth, and Section 6.4
builds a stopping rule on a third quantity, the ratio of the held-out to the
training loss at the minimum.  Whether such a rule can be carried to a run it
was not read off depends on which of the three is a property of the generator
and which is not, and the six runs are a balanced three-generator, two-arm
layout, so that separates without new data.

For each quantity the script decomposes the sum of squares into a
between-generator and a within-generator (seeding arm) part, and reports the
coefficient of variation across the six runs.  A quantity whose variation is
between generators has to be measured for every new generator; a quantity whose
variation is not can be used as a fixed threshold, which is what a portable
stopping rule needs.  The difference H - P is included next to the ratio H / P
because the article's choice between them was argued from dimensionlessness
alone.

With three generators the between-generator share is estimated from two degrees
of freedom and the within-generator share from three, so these are descriptive
shares and not tests; they are reported with the raw sums of squares so that a
reader can see what they rest on.

Reads only data/htraj_min.dat and data/htraj50.dat (shipped with the article).
Writes analysis/results/s27_min_components.json.

Used in Sections 7.1 and 7.2 of the article; Section S15.1 of the supplement.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GEN = {'Qwen': ['Qwen_V', 'Qwen_L'], 'DeepSeek': ['DeepSeek_V', 'DeepSeek_L'],
       'Mistral': ['Mistral_V', 'Mistral_L']}
KEYS = [('probe_cycle_min', 'cycle of the minimum'),
        ('H_min', 'depth of the minimum'),
        ('hp_at_min', 'H/P at the minimum'),
        ('rise_pct', 'rise from the minimum to cycle 50 (%)')]


def _mean(v):
    return sum(v) / len(v)


def _sd(v):
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def _decompose(values):
    """values: {run_label: value}; returns between-generator / within-arm shares."""
    allv = list(values.values())
    gm = _mean(allv)
    ssb = 0.0
    ssw = 0.0
    for g, labs in GEN.items():
        v = [values[l] for l in labs]
        ssb += len(v) * (_mean(v) - gm) ** 2
        ssw += sum((x - _mean(v)) ** 2 for x in v)
    tot = ssb + ssw
    return dict(mean=gm, sd=_sd(allv), cv=_sd(allv) / abs(gm) if gm else float('nan'),
                ss_between_generator=ssb, ss_within_arm=ssw, ss_total=tot,
                share_between_generator=ssb / tot if tot > 0 else float('nan'),
                share_within_arm=ssw / tot if tot > 0 else float('nan'),
                per_generator={g: _mean([values[l] for l in labs]) for g, labs in GEN.items()},
                max_arm_difference=max(abs(values[labs[0]] - values[labs[1]])
                                       for labs in GEN.values()))


def run(results, data):
    with open(os.path.join(data, 'htraj_min.dat')) as fh:
        hdr = fh.readline().split()
        rows = [dict(zip(hdr, ln.split())) for ln in fh if ln.strip()]
    tab = {r['run']: r for r in rows}

    with open(os.path.join(data, 'htraj50.dat')) as fh:
        h2 = fh.readline().split()
        r2 = [ln.split() for ln in fh if ln.strip()]
    key_of = {'Qwen_V': 'qwen_vanilla', 'Qwen_L': 'qwen_llmatic',
              'DeepSeek_V': 'deepseek_vanilla', 'DeepSeek_L': 'deepseek_llmatic',
              'Mistral_V': 'mistral_vanilla', 'Mistral_L': 'mistral_llmatic'}
    # H - P at the probe cycle of each run's minimum, for comparison with H/P
    diff = {}
    for lab, k in key_of.items():
        c = int(tab[lab]['probe_cycle_min'])
        row = r2[c - 1]
        H = float(row[h2.index(k + '_H')])
        P = float(row[h2.index(k + '_P')])
        diff[lab] = H - P

    comp = {}
    for key, desc in KEYS:
        vals = {lab: float(tab[lab][key]) for lab in key_of}
        comp[key] = dict(description=desc, **_decompose(vals))
    comp['hp_minus'] = dict(description='H - P at the minimum', **_decompose(diff))

    ratio = comp['hp_at_min']
    out = dict(components=comp,
               generator_bound=[k for k, v in comp.items()
                                if v['share_between_generator'] > 0.5],
               threshold=dict(mean=ratio['mean'], sd=ratio['sd'], cv=ratio['cv'],
                              share_between_generator=ratio['share_between_generator']),
               ratio_vs_difference=dict(
                   cv_ratio=comp['hp_at_min']['cv'], cv_difference=comp['hp_minus']['cv'],
                   factor=comp['hp_minus']['cv'] / comp['hp_at_min']['cv']))

    with open(os.path.join(results, 's27_min_components.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    print('s27 which number of the trajectory is a property of the generator')
    print('  quantity                                mean       CV    between gen.  within arm  max arm diff')
    for k, v in comp.items():
        print('  %-38s %8.4f  %5.1f%%     %5.1f%%      %5.1f%%     %8.4f'
              % (v['description'], v['mean'], 100 * v['cv'],
                 100 * v['share_between_generator'], 100 * v['share_within_arm'],
                 v['max_arm_difference']))
    print('  bound to the generator (share above 50%%): %s' % ', '.join(out['generator_bound']))
    print('  the stopping statistic H/P at the minimum: mean %.4f, CV %.1f%%, '
          'only %.1f%% of its variation between generators'
          % (ratio['mean'], 100 * ratio['cv'], 100 * ratio['share_between_generator']))
    print('  CV of the ratio %.1f%% against %.1f%% for the difference H - P (a factor of %.1f)'
          % (100 * out['ratio_vs_difference']['cv_ratio'],
             100 * out['ratio_vs_difference']['cv_difference'],
             out['ratio_vs_difference']['factor']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
