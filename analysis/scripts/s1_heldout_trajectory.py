#!/usr/bin/env python3
"""s1: the start-of-cycle held-out loss over all 50 cycles, and its minimum.

The loop records at the start of every cycle the loss of the model that
generates in that cycle on 64 base training examples (probe_P) and on the 56
held-out development examples (probe_H), both over all tokens. The start of
cycle c carries the adapter trained in cycle c-1, which is the definition of
theta in Eq. (1) of the article, so probe_H at cycle c is the held-out loss of
the adapter after cycle c-1; the script reports both indices. The article
evaluated the target-token held-out loss on the four kept adapters only and
therefore could not locate the minimum; these 50 recorded values can.
"""
import csv, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, spearman_p

RUNS = [('qwen','vanilla','Qwen V'), ('qwen','llmatic','Qwen L'),
        ('deepseek','vanilla','DeepSeek V'), ('deepseek','llmatic','DeepSeek L'),
        ('mistral','vanilla','Mistral V'), ('mistral','llmatic','Mistral L')]

def load(supp):
    return list(csv.DictReader(open(os.path.join(supp,'results','per_cycle_all.csv'))))

def run(supp, outdir, datadir):
    rows = load(supp)
    res = {}
    for gen, arm, label in RUNS:
        d = {}
        for r in rows:
            if r['run'] in (f'p4-{gen}-{arm}-r1', f'p5-{gen}-{arm}-r1'):
                d[int(r['cycle'])] = (float(r['probe_P']), float(r['probe_H']))
        cyc = sorted(d)
        P = [d[c][0] for c in cyc]; H = [d[c][1] for c in cyc]
        i = min(range(len(H)), key=lambda k: H[k])
        cmin = cyc[i]
        pre = [(c, h) for c, h in zip(cyc, H) if c <= cmin]
        post = [(c, h) for c, h in zip(cyc, H) if c >= cmin]
        i25 = cyc.index(26) if 26 in cyc else cyc.index(25)
        res[label] = dict(
            generator=gen, arm=arm,
            probe_cycle_min=cmin, adapter_min=cmin-1, H_min=H[i],
            H_after25=d[26][1] if 26 in d else None, H_last=H[-1],
            adapter_last=cyc[-1]-1,
            rise_min_to_last_pct=(H[-1]-H[i])/H[i]*100.0,
            rise_25_to_last_pct=(H[-1]-d[26][1])/d[26][1]*100.0 if 26 in d else None,
            rho_pre=spearman([c for c,_ in pre],[h for _,h in pre]),
            p_pre=spearman_p(spearman([c for c,_ in pre],[h for _,h in pre]), len(pre)),
            rho_post=spearman([c for c,_ in post],[h for _,h in post]),
            p_post=spearman_p(spearman([c for c,_ in post],[h for _,h in post]), len(post)),
            rho_P=spearman(cyc, P), P_last=P[-1],
            hp_at_min=H[i]/P[i], hp_at_25=d[26][1]/d[26][0] if 26 in d else None,
            hp_at_last=H[-1]/P[-1],
            rho_hp=spearman(cyc, [h/p for p, h in zip(P, H)]),
            flat2=[min(c for c in cyc if d[c][1] <= H[i]*1.02),
                   max(c for c in cyc if d[c][1] <= H[i]*1.02)],
            H={str(c): d[c][1] for c in cyc}, P={str(c): d[c][0] for c in cyc})
    mins = [v['probe_cycle_min'] for v in res.values()]
    summary = dict(probe_cycle_min_range=[min(mins), max(mins)],
                   adapter_min_range=[min(mins)-1, max(mins)-1],
                   rise_min_to_last_range=[min(v['rise_min_to_last_pct'] for v in res.values()),
                                           max(v['rise_min_to_last_pct'] for v in res.values())],
                   rho_pre_range=[min(v['rho_pre'] for v in res.values()),
                                  max(v['rho_pre'] for v in res.values())],
                   rho_post_range=[min(v['rho_post'] for v in res.values()),
                                   max(v['rho_post'] for v in res.values())],
                   hp_at_min_range=[min(v['hp_at_min'] for v in res.values()),
                                    max(v['hp_at_min'] for v in res.values())],
                   flat2_widths=[v['flat2'][1]-v['flat2'][0]+1 for v in res.values()],
                   flat2={k: v['flat2'] for k, v in res.items()})
    json.dump(dict(per_run=res, summary=summary),
              open(os.path.join(outdir,'s1_heldout_trajectory.json'),'w'), indent=1)
    # plot data: one column per run
    with open(os.path.join(datadir,'htraj50.dat'),'w') as f:
        cols = [f'{g}_{a}' for g,a,_ in RUNS]
        f.write('cycle ' + ' '.join(f'{c}_H {c}_P' for c in cols) + '\n')
        for c in range(1,51):
            vals=[]
            for g,a,l in RUNS:
                vals += [f"{res[l]['H'][str(c)]:.6f}", f"{res[l]['P'][str(c)]:.6f}"]
            f.write(f'{c} ' + ' '.join(vals) + '\n')
    with open(os.path.join(datadir,'htraj_min.dat'),'w') as f:
        f.write('run probe_cycle_min adapter_min H_min H_after25 H_last rise_pct hp_at_min\n')
        for l, v in res.items():
            f.write(f"{l.replace(' ','_')} {v['probe_cycle_min']} {v['adapter_min']} "
                    f"{v['H_min']:.6f} {v['H_after25']:.6f} {v['H_last']:.6f} "
                    f"{v['rise_min_to_last_pct']:.2f} {v['hp_at_min']:.3f}\n")
    print('=== s1: start-of-cycle held-out loss H over 50 cycles (all tokens, dev split) ===')
    print(f"{'run':12s} {'min at':>14s} {'H_min':>8s} {'H(a25)':>8s} {'H(a49)':>8s} "
          f"{'+% min->end':>12s} {'rho before':>11s} {'rho after':>10s} {'rho P':>7s} {'H/P at min':>11s}")
    for l, v in res.items():
        print(f"{l:12s} {('c%d (a%d)'%(v['probe_cycle_min'],v['adapter_min'])):>14s} "
              f"{v['H_min']:8.5f} {v['H_after25']:8.5f} {v['H_last']:8.5f} "
              f"{v['rise_min_to_last_pct']:12.1f} {v['rho_pre']:11.3f} {v['rho_post']:10.3f} "
              f"{v['rho_P']:7.3f} {v['hp_at_min']:11.2f}")
    print(f"  minimum in probe cycles {summary['probe_cycle_min_range']}, i.e. the adapter after "
          f"cycle {summary['adapter_min_range'][0]} to {summary['adapter_min_range'][1]}")
    print(f"  rho before the minimum {summary['rho_pre_range'][0]:.3f} to {summary['rho_pre_range'][1]:.3f}; "
          f"after it {summary['rho_post_range'][0]:+.3f} to {summary['rho_post_range'][1]:+.3f}")
    print(f"  rise from the minimum to the last probe: "
          f"{summary['rise_min_to_last_range'][0]:.1f}% to {summary['rise_min_to_last_range'][1]:.1f}%")
    print(f"  H/P at the minimum: {summary['hp_at_min_range'][0]:.2f} to {summary['hp_at_min_range'][1]:.2f}")
    print('  cycles within 2% of the minimum (the minimum is a region, not a point): ' +
          ', '.join(f"{k} {v['flat2'][0]}-{v['flat2'][1]}" for k, v in res.items()))
    print(f"  widths {min(summary['flat2_widths'])} to {max(summary['flat2_widths'])} cycles")
    return res

if __name__ == '__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
