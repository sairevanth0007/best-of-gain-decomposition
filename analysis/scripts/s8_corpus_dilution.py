#!/usr/bin/env python3
"""s8: why the loop cannot learn from its own output, and what sampling buys.

(a) The corpus is read from disk in every cycle, so the fixed base corpus is
    retrained every cycle while the loop's own output enters late and grows
    slowly. Counting presentations instead of corpus rows gives the ratio of
    static to self-generated training signal the trainer actually received.
(b) The best-so-far accuracy against the number of valid candidates evaluated is
    the curve a practitioner needs for a loop that behaves as a sampler, and a
    logarithmic fit is what sampling from a fixed distribution predicts.
"""
import csv, json, math, os, sys, collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import mean_sd
BASE=444

def run(supp,outdir,datadir):
    pc=list(csv.DictReader(open(os.path.join(supp,'results','per_cycle_all.csv'))))
    cand=list(csv.DictReader(open(os.path.join(supp,'results','per_candidate_all.csv'))))
    AUD=[r for r in cand if r['run'].startswith('p4-')]
    runs=sorted(set(r['run'] for r in pc if r['run'].startswith('p4-')))
    print('=== s8a: corpus dilution ===')
    print(f"  {'run':24s} {'corpus c25':>10s} {'added':>6s} {'own share':>10s} "
          f"{'base pres.':>11s} {'own pres.':>10s} {'ratio':>6s} {'mean pres./own pair':>20s}")
    dil={}
    for runv in runs:
        s=sorted((int(r['cycle']),int(float(r['corpus'])) if r['corpus'] else None,
                  int(float(r['new_examples_added'])) if r['new_examples_added'] else 0)
                 for r in pc if r['run']==runv)
        c25=s[-1][1]; added=sum(x[2] for x in s)
        bp=len(s)*BASE
        op=sum((x[1]-BASE) for x in s if x[1])
        mp=sum(n*(len(s)+1-c) for c,_,n in s)/added if added else float('nan')
        dil[runv]=dict(corpus_last=c25,added=added,own_share=(c25-BASE)/c25,
                       base_presentations=bp,own_presentations=op,ratio=bp/op,
                       mean_presentations_per_own_pair=mp)
        print(f"  {runv:24s} {c25:10d} {added:6d} {100*(c25-BASE)/c25:9.1f}% {bp:11d} "
              f"{op:10d} {bp/op:6.1f} {mp:20.1f}")
    sh=[v['own_share'] for v in dil.values()]
    tb=sum(v['base_presentations'] for v in dil.values()); to=sum(v['own_presentations'] for v in dil.values())
    mp=[v['mean_presentations_per_own_pair'] for v in dil.values()]
    print(f'  own share of the corpus after cycle 25: {100*min(sh):.1f}% to {100*max(sh):.1f}% '
          f'(mean {100*sum(sh)/len(sh):.1f}%)')
    print(f'  over the 12 audited runs the trainer received {tb:,} presentations of base pairs '
          f'and {to:,} of generated pairs, a ratio of {tb/to:.1f} : 1')
    print(f'  every base pair is presented 25 times in a 25-cycle run; an admitted generated pair '
          f'{min(mp):.1f} to {max(mp):.1f} times (mean {sum(mp)/len(mp):.1f})')
    print()
    print('=== s8b: sampling-budget curve ===')
    curves={}
    for runv in sorted(set(r['run'] for r in AUD)):
        s=sorted((int(r['cycle']),int(r['B'][1:]),float(r['accuracy'])) for r in AUD
                 if r['run']==runv and r['valid']=='1' and r['accuracy'])
        bs=[];m=-1
        for _,_,a in s:
            m=max(m,a); bs.append(m)
        curves[runv]=bs
    N=min(len(v) for v in curves.values())
    ys=[sum(c[i] for c in curves.values())/len(curves) for i in range(N)]
    lx=[math.log(i+1) for i in range(N)]
    mx=sum(lx)/N; my=sum(ys)/N
    b=sum((a-mx)*(c-my) for a,c in zip(lx,ys))/sum((a-mx)**2 for a in lx)
    a0=my-b*mx
    ss=sum((c-my)**2 for c in ys); sr=sum((c-(a0+b*l))**2 for c,l in zip(ys,lx))
    print(f'  mean best-so-far over the 12 audited runs, 1 to {N} valid candidates')
    print(f'  log fit best(n) = {a0:.4f} + {b:.4f} ln(n), R^2 = {1-sr/ss:.3f}; '
          f'every doubling of the budget buys {b*math.log(2):+.4f}')
    for bud in [1,25,50,100,200,N]:
        v=[c[bud-1] for c in curves.values() if len(c)>=bud]
        m,s=mean_sd(v) if len(v)>1 else (v[0],0.0)
        print(f'    budget {bud:4d}: mean best-so-far {m:.4f} (SD over runs {s:.4f}, {len(v)} runs)')
    ref=0.6339
    first=next((i+1 for i,v in enumerate(ys) if v>=ref),None)
    print(f'  the common-protocol reference ga-mut-305 (0.6339) is passed on average at a budget of '
          f'{first} valid candidates, about one cycle')
    json.dump(dict(dilution=dil,own_share=sh,base_to_own=tb/to,
                   base_presentations=tb,own_presentations=to,
                   mean_presentations_own=mp,
                   fit=dict(a=a0,b=b,r2=1-sr/ss,N=N,per_doubling=b*math.log(2),
                            budget_to_reference=first,mean_curve=ys)),
              open(os.path.join(outdir,'s8_corpus_dilution.json'),'w'),indent=1)
    with open(os.path.join(datadir,'budget.dat'),'w') as fh:
        fh.write('n mean_best fit\n')
        for i in range(N):
            fh.write(f'{i+1} {ys[i]:.6f} {a0+b*math.log(i+1):.6f}\n')
    return dil

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
