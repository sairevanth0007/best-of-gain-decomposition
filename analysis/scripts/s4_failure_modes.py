#!/usr/bin/env python3
"""s4: what the fine-tuning changes in the generated code.

The per-candidate table records, for all 14,464 candidates, the category of the
first failure of a candidate that is not valid. Decomposing the yield by
category separates two opposite effects that cancel in the scalar yield, and the
frozen-generator control, which runs the same loop with the same settings and
seed but no fine-tuning, says which of them the fine-tuning causes.
"""
import csv, json, os, sys, collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, spearman_p, meta_spearman, sign_test, wilson
CATS=['valid','shape','interface','no code','syntax/import','other','floor']
GENPREF={'Qwen':'qwen','DeepSeek':'deepseek','Mistral':'mistral'}

def run(supp,outdir,datadir):
    cand=list(csv.DictReader(open(os.path.join(supp,'results','per_candidate_all.csv'))))
    frz=list(csv.DictReader(open(os.path.join(
        supp,'results','frozen_control','per_candidate_frozen.csv'))))
    for r in frz:
        for k,v in GENPREF.items():
            if r['run'].startswith(k): r['gen']=v
    AUD=[r for r in cand if r['run'].startswith('p4-')]
    print('=== s4: failure-mode composition of the generated candidates ===')
    print(f'  {len(cand)} candidates in the per-candidate table, {len(AUD)} in the 12 audited runs')
    tot=collections.Counter(r['category'] for r in AUD); n=len(AUD)
    print('  audited runs, all categories: ' +
          ', '.join(f'{k} {100*tot[k]/n:.1f}%' for k in ['valid','duplicate']+
                    [c for c in CATS if c not in ('valid',)]))
    print()
    print('--- share of each category among the non-duplicate candidates, by cycle block ---')
    blocks=[(1,5),(6,10),(11,15),(16,20),(21,25)]
    bt={}
    print(f"{'block':>8s}"+''.join(f'{c:>15s}' for c in CATS))
    for lo,hi in blocks:
        s=[r for r in AUD if lo<=int(r['cycle'])<=hi and r['category']!='duplicate']
        c=collections.Counter(r['category'] for r in s); m=len(s)
        bt[f'{lo}-{hi}']={k:c[k]/m for k in CATS}; bt[f'{lo}-{hi}']['_n']=m
        print(f"{lo:3d}-{hi:<4d}"+''.join(f"{100*c[k]/m:14.1f}%" for k in CATS))
    print()
    print('--- fine-tuned (LLMatic R1) against the frozen-generator control, pooled ---')
    aft=collections.Counter(); afz=collections.Counter()
    per={}
    for g in ['qwen','deepseek','mistral']:
        ft=[r for r in cand if r['run']==f'p4-{g}-llmatic-r1' and r['category']!='duplicate']
        fz=[r for r in frz if r.get('gen')==g and r['category']!='duplicate']
        cf=collections.Counter(r['category'] for r in ft); cz=collections.Counter(r['category'] for r in fz)
        aft+=cf; afz+=cz
        per[g]=dict(finetuned={k:cf[k]/len(ft) for k in CATS},n_ft=len(ft),
                    frozen={k:cz[k]/len(fz) for k in CATS},n_fz=len(fz))
    nft=sum(aft[c] for c in CATS); nfz=sum(afz[c] for c in CATS)
    pooled={}
    print(f"{'category':15s} {'fine-tuned':>22s} {'frozen':>22s} {'ratio':>7s}")
    for c in CATS:
        la,ha=wilson(aft[c],nft); lb,hb=wilson(afz[c],nfz)
        pooled[c]=dict(ft=aft[c]/nft,fz=afz[c]/nfz,k_ft=aft[c],k_fz=afz[c],
                       n_ft=nft,n_fz=nfz,ft_ci=[la,ha],fz_ci=[lb,hb])
        print(f"{c:15s} {100*aft[c]/nft:8.1f}% [{100*la:4.1f},{100*ha:4.1f}] "
              f"{100*afz[c]/nfz:8.1f}% [{100*lb:4.1f},{100*hb:4.1f}] "
              f"{aft[c]/afz[c] if afz[c] else float('inf'):7.2f}")
    print(f'  n = {nft} fine-tuned and {nfz} frozen non-duplicate candidates')
    print()
    print('--- trend of the share over the cycles ---')
    def trends(rows,key,nr):
        res={}
        for runv in sorted(set(r[key] for r in rows)):
            sub=[r for r in rows if r[key]==runv and r['category']!='duplicate']
            byc=collections.defaultdict(collections.Counter)
            for r in sub: byc[int(r['cycle'])][r['category']]+=1
            cyc=sorted(byc)
            res[runv]={c:spearman(cyc,[byc[k][c]/sum(byc[k].values()) for k in cyc]) for c in CATS}
            res[runv]['_n']=len(cyc)
        return res
    tft=trends(AUD,'run',12); tfz=trends(frz,'run',3)
    tr={}
    for c in CATS:
        rh=[tft[r][c] for r in tft]; ns=[tft[r]['_n'] for r in tft]
        npos=sum(1 for x in rh if x>0); m=meta_spearman(rh,ns)
        rf=[tfz[r][c] for r in tfz]
        tr[c]=dict(ft_rhos=rh,n_pos=npos,sign_p=sign_test(npos,len(rh)),meta=m,fz_rhos=rf)
        print(f"  {c:14s} fine-tuned pooled rho {m['random'][0]:+.3f} "
              f"[{m['random'][1]:+.3f},{m['random'][2]:+.3f}] p={m['random'][3]:.4f}, "
              f"I2={m['I2']:.0f}%, positive in {npos}/{len(rh)} (sign p={sign_test(npos,len(rh)):.3f}); "
              f"frozen " + ' '.join(f'{x:+.2f}' for x in rf))
    json.dump(dict(blocks=bt,pooled=pooled,per_generator=per,trends=tr),
              open(os.path.join(outdir,'s4_failure_modes.json'),'w'),indent=1)
    with open(os.path.join(datadir,'errorblocks.dat'),'w') as fh:
        fh.write('block n '+' '.join(c.replace(' ','_').replace('/','_') for c in CATS)+'\n')
        for b,v in bt.items():
            fh.write(f"{b} {v['_n']} "+' '.join(f"{v[c]:.5f}" for c in CATS)+'\n')
    with open(os.path.join(datadir,'errorpooled.dat'),'w') as fh:
        fh.write('category ft ft_lo ft_hi fz fz_lo fz_hi\n')
        for c in CATS:
            v=pooled[c]
            fh.write(f"{c.replace(' ','_').replace('/','_')} {v['ft']:.5f} {v['ft_ci'][0]:.5f} "
                     f"{v['ft_ci'][1]:.5f} {v['fz']:.5f} {v['fz_ci'][0]:.5f} {v['fz_ci'][1]:.5f}\n")
    return pooled,tr

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
