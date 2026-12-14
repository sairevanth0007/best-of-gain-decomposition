#!/usr/bin/env python3
"""s3: the same turning point in the monitored-loop extension.

Those nine runs are on the current pipeline with completion-only fine-tuning, a
different generator configuration and a stricter held-out split (14 test models
with Jaccard < 0.8 to every training target), so the three plain-arm runs are an
independent check of the turning point of the audited runs, and the three
monitored runs show what early stopping and adapter resets do to it.
"""
import csv, json, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, spearman_p, mean_sd, perm_test_2sample
ARM={'old':'plain','monitored':'monitored'}

def run(supp,outdir,datadir):
    rows=list(csv.DictReader(open(os.path.join(
        supp,'results','monitored_loop','per_cycle_extension_c1-50.csv'))))
    out={}
    print('=== s3: held-out test loss over 50 cycles, monitored-loop extension ===')
    print(f"{'arm':10s} {'seed':>5s} {'min cycle':>9s} {'H_min':>8s} {'H_50':>8s} "
          f"{'+% min->50':>10s} {'rho before':>11s} {'rho after':>10s}")
    for arm in ['old','monitored']:
        for seed in sorted(set(r['seed'] for r in rows if r['arm']==arm)):
            s=sorted((int(r['cycle']),float(r['h_test'])) for r in rows
                     if r['arm']==arm and r['seed']==seed and r['h_test'])
            if len(s)<10: continue
            cyc=[a for a,_ in s]; H=[b for _,b in s]
            i=min(range(len(H)),key=lambda k:H[k]); cmin=cyc[i]
            pre=[(c,h) for c,h in s if c<=cmin]; post=[(c,h) for c,h in s if c>=cmin]
            rp=spearman([c for c,_ in pre],[h for _,h in pre])
            rq=spearman([c for c,_ in post],[h for _,h in post])
            out[f'{ARM[arm]}-{seed}']=dict(arm=ARM[arm],seed=seed,cycle_min=cmin,H_min=H[i],
                                           H_50=H[-1],rise=(H[-1]-H[i])/H[i]*100,
                                           rho_pre=rp,rho_post=rq,n=len(s))
            print(f"{ARM[arm]:10s} {seed:>5s} {cmin:9d} {H[i]:8.4f} {H[-1]:8.4f} "
                  f"{(H[-1]-H[i])/H[i]*100:10.1f} {rp:11.3f} {rq:10.3f}")
    pl=[v['cycle_min'] for v in out.values() if v['arm']=='plain']
    mo=[v['cycle_min'] for v in out.values() if v['arm']=='monitored']
    rp=[v['rise'] for v in out.values() if v['arm']=='plain']
    rm=[v['rise'] for v in out.values() if v['arm']=='monitored']
    obs,p,ns,exact=perm_test_2sample(mo,pl,'greater')
    print()
    print(f'  plain-loop minima at cycles {sorted(pl)} (mean {sum(pl)/3:.1f}); '
          f'monitored-loop minima at cycles {sorted(mo)} (mean {sum(mo)/3:.1f})')
    print(f'  the monitored loop moves the minimum {obs:+.1f} cycles later '
          f'(one-sided exact p = {p:.2f} over {ns} assignments; the smallest attainable with '
          f'3 vs 3 runs is 0.05, which needs complete separation, and one plain run lies above '
          f'the lowest monitored run)')
    print(f'  rise from the minimum to cycle 50: plain {min(rp):.1f}% to {max(rp):.1f}%, '
          f'monitored {min(rm):.1f}% to {max(rm):.1f}%')
    json.dump(dict(per_run=out,plain_min=pl,monitored_min=mo,shift=obs,shift_p=p,
                   plain_rise=rp,monitored_rise=rm),
              open(os.path.join(outdir,'s3_monitored_turning.json'),'w'),indent=1)
    with open(os.path.join(datadir,'htraj_monitored.dat'),'w') as fh:
        fh.write('arm seed cycle_min H_min H_50 rise_pct\n')
        for k,v in out.items():
            fh.write(f"{v['arm']} {v['seed']} {v['cycle_min']} {v['H_min']:.5f} "
                     f"{v['H_50']:.5f} {v['rise']:.2f}\n")
    return out

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
