#!/usr/bin/env python3
"""s7: the one-epoch score against full training, pooled over four funnels.

The article's proxy estimate rests on the six configurations of one table, where
no |rho| below 0.81 reaches p < 0.05. Four funnels in the supplementary material
trained further models under the same augmented 50-epoch protocol, each batch
with ga-mut-305 as an in-batch reference, so expressing every model as a
difference to its own in-batch reference makes the batches comparable and raises
the sample to 19 distinct generated models. The script also reports the
leave-one-out sensitivity of the six-configuration estimate.
"""
import csv, json, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, spearman_p, fisher_ci_spearman
ALIAS={'mon-s1001_c17_B1':'ga-0274fee4','mon-s1003_c06_B10':'ga-a565e145'}

def crit_rho(n,alpha=0.05):
    lo,hi=0.0,0.9999
    for _ in range(300):
        mid=(lo+hi)/2
        if spearman_p(mid,n)>alpha: lo=mid
        else: hi=mid
    return (lo+hi)/2

def kendall(x,y):
    n=len(x);c=d=0
    for i in range(n):
        for j in range(i+1,n):
            s=(x[i]-x[j])*(y[i]-y[j])
            if s>0: c+=1
            elif s<0: d+=1
    return (c-d)/(c+d) if c+d else float('nan')

def run(supp,outdir,datadir):
    J=lambda *p: os.path.join(supp,'results',*p)
    recs=[]
    t5=list(csv.DictReader(open(J('full_training','full_training_summary.csv'))))
    for r in t5:
        if r['proxy_1ep_3seed'] and r['config']!='mut305-fixed':
            recs.append(dict(id=r['label'],proxy=float(r['proxy_1ep_3seed']),
                             full=float(r['aug_final_mean']),ref=0.9102666666666667,
                             params=int(r['params']),batch='one-epoch funnel'))
    s1={}
    for r in csv.DictReader(open(J('confirmatory_full_training','stage1_one_epoch.csv'))):
        s1.setdefault(r['model'],[]).append(float(r['accuracy_1_epoch']))
    cref=None; c2=[]
    for r in csv.DictReader(open(J('confirmatory_full_training','summary.csv'))):
        if r['stage']!='2': continue
        if r['role']=='reference': cref=float(r['mean'])
        else: c2.append(r)
    for r in c2:
        if r['model'] in s1:
            recs.append(dict(id=r['model'],proxy=sum(s1[r['model']])/len(s1[r['model']]),
                             full=float(r['mean']),ref=cref,
                             params=int(r['parameters']) if r['parameters'] else None,
                             batch='confirmatory funnel'))
    for which,label in [('frozen','frozen-generator funnel'),('monitored','monitored-loop funnel')]:
        st1=json.load(open(J('frozen_generator_funnel',which,'stage1','result.json')))
        prox={m['id']:m['mean'] for m in st1['models'] if m.get('mean') is not None}
        an=json.load(open(J('frozen_generator_funnel',which,'stage2','analysis.json')))
        rf=an['reference']['mean']
        for m in an['models']:
            if m['id'] in prox:
                recs.append(dict(id=m['id'],proxy=prox[m['id']],full=m['mean'],ref=rf,
                                 params=None,batch=label))
        for mm in st1['models']:
            if mm['id']=='ref-gen-ec2d4dcf' and mm.get('mean') is not None:
                recs.append(dict(id='ga-ec2d4dcf',proxy=mm['mean'],full=0.9125,ref=cref,
                                 params=6587914,batch='two-epoch pick'))
    seen=set(); uniq=[]
    for r in recs:
        k=ALIAS.get(r['id'],r['id'])
        if k in seen: continue
        seen.add(k); r['key']=k; uniq.append(r)
    px=[r['proxy'] for r in uniq]; fl=[r['full'] for r in uniq]
    dl=[r['full']-r['ref'] for r in uniq]; n=len(uniq)
    print('=== s7: pooled one-epoch proxy against the 50-epoch result ===')
    print(f"  {'model':24s} {'proxy':>7s} {'full':>7s} {'ref':>7s} {'delta':>8s}  batch")
    for r in sorted(uniq,key=lambda x:-x['proxy']):
        print(f"  {r['key']:24s} {r['proxy']:7.4f} {r['full']:7.4f} {r['ref']:7.4f} "
              f"{r['full']-r['ref']:+8.4f}  {r['batch']}")
    rr=spearman(px,dl); lo,hi=fisher_ci_spearman(rr,n)
    rraw=spearman(px,fl)
    print(f'  n = {n} distinct generated models from four funnels')
    print(f'  proxy against the raw 50-epoch accuracy : rho = {rraw:+.3f}, p = {spearman_p(rraw,n):.3f}')
    print(f'  proxy against the difference to the in-batch reference: rho = {rr:+.3f} '
          f'[{lo:+.3f}, {hi:+.3f}], p = {spearman_p(rr,n):.3f}, Kendall tau-b = {kendall(px,dl):+.3f}')
    print(f'  a two-sided test at 0.05 needs |rho| >= {crit_rho(n):.3f} at n = {n}, '
          f'against {crit_rho(6):.3f} at n = 6')
    bp=max(uniq,key=lambda r:r['proxy']); bf=max(uniq,key=lambda r:r['full']-r['ref'])
    sd=sorted(dl,reverse=True); sp=sorted(px,reverse=True)
    print(f"  the proxy's first choice, {bp['key']}, is {sd.index(bp['full']-bp['ref'])+1} of {n} "
          f"after full training; the best after full training, {bf['key']}, is "
          f"{sp.index(bf['proxy'])+1} of {n} by the proxy")
    print(f"  {sum(1 for v in dl if v>0)} of {n} pooled models end above their in-batch reference")
    print()
    print('--- sensitivity of the six-configuration estimate ---')
    pxl=[float(r['proxy_1ep_3seed']) for r in t5 if r['proxy_1ep_3seed']]
    nal=[float(r['noaug_final_mean']) for r in t5 if r['proxy_1ep_3seed']]
    aul=[float(r['aug_final_mean']) for r in t5 if r['proxy_1ep_3seed']]
    lab=[r['label'] for r in t5 if r['proxy_1ep_3seed']]
    gi=[i for i,l in enumerate(lab) if 'mut-305' not in l]
    loo={}
    for nm,y in [('no augmentation',nal),('augmentation',aul)]:
        r6=spearman(pxl,y); r5=spearman([pxl[i] for i in gi],[y[i] for i in gi])
        print(f'  {nm:16s}: six configurations rho = {r6:+.3f} (p = {spearman_p(r6,6):.3f}); '
              f'the five generated only rho = {r5:+.3f} (p = {spearman_p(r5,5):.3f})')
    print('  leave-one-out over the six, augmented protocol:')
    for k in range(6):
        idx=[i for i in range(6) if i!=k]
        v=spearman([pxl[i] for i in idx],[aul[i] for i in idx]); loo[lab[k]]=v
        print(f'    without {lab[k]:22s} rho = {v:+.3f}')
    json.dump(dict(models=uniq,n=n,rho_raw=rraw,p_raw=spearman_p(rraw,n),
                   rho_delta=rr,p_delta=spearman_p(rr,n),ci_delta=[lo,hi],
                   kendall=kendall(px,dl),crit_n=crit_rho(n),crit_6=crit_rho(6),
                   n_above_ref=sum(1 for v in dl if v>0),
                   table5=dict(labels=lab,proxy=pxl,noaug=nal,aug=aul,
                               rho6_noaug=spearman(pxl,nal),rho6_aug=spearman(pxl,aul),
                               rho5_noaug=spearman([pxl[i] for i in gi],[nal[i] for i in gi]),
                               rho5_aug=spearman([pxl[i] for i in gi],[aul[i] for i in gi]),
                               loo_aug=loo)),
              open(os.path.join(outdir,'s7_proxy_pooled.json'),'w'),indent=1)
    with open(os.path.join(datadir,'proxy_pooled.dat'),'w') as fh:
        fh.write('model proxy full ref delta batch\n')
        for r in sorted(uniq,key=lambda x:-x['proxy']):
            fh.write(f"{r['key']} {r['proxy']:.4f} {r['full']:.4f} {r['ref']:.4f} "
                     f"{r['full']-r['ref']:+.4f} {r['batch'].replace(' ','_')}\n")
    return uniq

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
