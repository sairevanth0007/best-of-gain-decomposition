#!/usr/bin/env python3
"""Where does the variance of a cycle metric live, and what design resolves it?

Appendix D states what this design can detect, run by run and pooled.  It does
not say how a reader should size their own study, which is the question an
audit protocol has to answer if it is to be used.  The per-cycle best accuracy
of the six 50-cycle runs is a balanced three-generator, two-arm, fifty-cycle
layout, so its variance separates into a generator component, an arm component
and a cycle-to-cycle component without any new data.

From those three components the script tabulates the standard error of a
pooled mean, and the effect a two-sided test would detect with power 0.8, for
every combination of runs and cycles a reader might choose.  The comparison
that matters is between adding cycles to a run and adding runs: the cycle
component is the only one that a longer horizon averages down, and it is the
one that a single run cannot separate from a trend.

Reads only data/percycle50.dat (shipped with the article).
Writes analysis/results/s20_design_power.json and data/designpower.dat.

Used in Section 12 of the article; Sections S4 and S15.1 of the supplement.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GENS = [('Qwen', ['qwenvanilla', 'qwenllmatic']),
        ('DeepSeek', ['deepseekvanilla', 'deepseekllmatic']),
        ('Mistral', ['mistralvanilla', 'mistralllmatic'])]
NC = 50
NA = 2                       # arms per generator
Z_A, Z_B = 1.959963985, 0.8416212336    # two-sided 0.05 and power 0.80
DESIGNS = [(1, 10), (1, 25), (1, 50), (3, 25), (6, 25), (6, 50), (12, 25), (12, 50)]
METRICS = [('best', 'best one-epoch accuracy'), ('P', 'training loss'),
           ('H', 'held-out loss')]


def run(results, data):
    rows = [l.split() for l in open(os.path.join(data, 'percycle50.dat'))
            if l.strip()]
    hdr, rows = rows[0], rows[1:]
    out = {'metrics': {}, 'designs': {}}
    for key, label in METRICS:
        S = {r: [float(x[hdr.index(r + key)]) for x in rows]
             for _, rs in GENS for r in rs}
        runs = [r for _, rs in GENS for r in rs]
        nr = len(runs)
        grand = sum(sum(S[r]) for r in runs) / (nr * NC)
        SSg = sum(NA * NC * (sum(sum(S[r]) for r in rs) / (NA * NC) - grand) ** 2
                  for _, rs in GENS)
        SSa = 0.0
        for _, rs in GENS:
            mg = sum(sum(S[r]) for r in rs) / (NA * NC)
            SSa += sum(NC * (sum(S[r]) / NC - mg) ** 2 for r in rs)
        SSe = sum((v - sum(S[r]) / NC) ** 2 for r in runs for v in S[r])
        MSg, MSa, MSe = SSg / (len(GENS) - 1), SSa / len(GENS), SSe / (nr * (NC - 1))
        ve = MSe
        va = max(0.0, (MSa - MSe) / NC)
        vg = max(0.0, (MSg - MSa) / (NA * NC))
        tot = ve + va + vg
        out['metrics'][key] = {
            'label': label, 'grand_mean': grand,
            'var_generator': vg, 'var_arm': va, 'var_cycle': ve, 'var_total': tot,
            'share_generator': vg / tot, 'share_arm': va / tot,
            'share_cycle': ve / tot,
            'sd_generator': math.sqrt(vg), 'sd_arm': math.sqrt(va),
            'sd_cycle': math.sqrt(ve),
            'icc_generator': vg / tot, 'icc_run': (vg + va) / tot,
            'ss_share': {'generator': SSg / (SSg + SSa + SSe),
                         'arm': SSa / (SSg + SSa + SSe),
                         'cycle': SSe / (SSg + SSa + SSe)},
            'per_run_sd': {r: math.sqrt(sum((v - sum(S[r]) / NC) ** 2
                                            for v in S[r]) / (NC - 1))
                           for r in runs}}
    m = out['metrics']['best']
    for nr, nc in DESIGNS:
        se = math.sqrt((m['var_generator'] + m['var_arm']) / nr
                       + m['var_cycle'] / (nr * nc))
        out['designs']['%dx%d' % (nr, nc)] = {
            'runs': nr, 'cycles': nc, 'se': se, 'mde': (Z_A + Z_B) * se,
            'gpu_cycles': nr * nc}
    d1 = out['designs']['1x25']
    out['comparison'] = {
        'one_run_25': d1['mde'],
        'gain_from_doubling_cycles': d1['mde'] - out['designs']['1x50']['mde'],
        'gain_from_six_runs': d1['mde'] - out['designs']['6x25']['mde'],
        'runs_vs_cycles_ratio':
            (d1['mde'] - out['designs']['6x25']['mde'])
            / max(1e-12, d1['mde'] - out['designs']['1x50']['mde']),
        'mde_12x25': out['designs']['12x25']['mde']}

    os.makedirs(results, exist_ok=True)
    json.dump(out, open(os.path.join(results, 's20_design_power.json'), 'w'),
              indent=1)
    with open(os.path.join(data, 'designpower.dat'), 'w') as fh:
        fh.write('runs cycles se mde cycles_total\n')
        for k, v in out['designs'].items():
            fh.write('%d %d %.6f %.6f %d\n'
                     % (v['runs'], v['cycles'], v['se'], v['mde'], v['gpu_cycles']))

    print('s20 variance components and the design they imply')
    for key, _ in METRICS:
        v = out['metrics'][key]
        print('  %s (grand mean %.4f):' % (v['label'], v['grand_mean']))
        print('    generator %.1f%% (sd %.4f), arm within generator %.1f%% '
              '(sd %.4f), cycle to cycle %.1f%% (sd %.4f)'
              % (100 * v['share_generator'], v['sd_generator'],
                 100 * v['share_arm'], v['sd_arm'],
                 100 * v['share_cycle'], v['sd_cycle']))
    print('  the best accuracy: what a design resolves (two-sided 0.05, power 0.8)')
    for k, v in out['designs'].items():
        print('    %2d run(s) x %2d cycles (%4d cycles of compute): '
              'SE %.5f, detectable difference %.4f'
              % (v['runs'], v['cycles'], v['gpu_cycles'], v['se'], v['mde']))
    c = out['comparison']
    print('  one run of 25 cycles resolves %.4f; doubling the horizon buys '
          '%.4f, six replicates buy %.4f, a factor of %.1f for the same kind '
          'of extra compute'
          % (c['one_run_25'], c['gain_from_doubling_cycles'],
             c['gain_from_six_runs'], c['runs_vs_cycles_ratio']))
    return out


if __name__ == '__main__':
    r = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'results')
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data')
    run(r, d)
