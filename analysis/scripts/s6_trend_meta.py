#!/usr/bin/env python3
"""s6: pooled trend estimates instead of counting significant single-run tests.

Twenty-four Bonferroni-corrected single-run tests have little power and give no
pooled estimate, so an absence of significant tests is weak evidence of no
trend. A random-effects (DerSimonian-Laird) meta-analysis of the per-run
Spearman rho in Fisher z space, with the Bonett-Wright variance 1.06/(n-3),
gives one estimate per metric with a confidence interval, which is what a null
claim needs. The mean and median accuracy of the valid candidates are added to
the yield, best accuracy and duplicate rate of the article.
"""
import csv, json, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, spearman_p, meta_spearman, sign_test
R1=[('qwen','vanilla'),('qwen','llmatic'),('deepseek','vanilla'),
    ('deepseek','llmatic'),('mistral','vanilla'),('mistral','llmatic')]
RUNS25=[(g,a,i) for g in ['qwen','deepseek','mistral']
        for a,i in [('vanilla',1),('llmatic',1),('llmatic',2),('llmatic',3)]]
METRICS=[('yield','yield'),('best accuracy','best'),('mean accuracy','mean'),
         ('median accuracy','median'),('duplicates','duplicates'),('selected','selected')]

def run(supp,outdir,datadir):
    pc=list(csv.DictReader(open(os.path.join(supp,'results','per_cycle_all.csv'))))
    def ser(runv,col):
        return {int(r['cycle']):float(r[col]) for r in pc
                if r['run']==runv and r[col] not in ('',None)}
    res={}
    print('=== s6: random-effects pooled trend estimates ===')
    for horizon in (25,50):
        print(f'--- {horizon} cycles ---')
        print(f"  {'metric':16s} {'k':>2s} {'pooled rho':>11s} {'95% CI':>18s} {'p':>8s} "
              f"{'I2':>5s} {'sign':>7s} {'sign p':>7s}")
        for name,col in METRICS:
            sers=[]
            if horizon==25:
                sers=[ser(f'p4-{g}-{a}-r{i}',col) for g,a,i in RUNS25]
            else:
                for g,a in R1:
                    s=ser(f'p4-{g}-{a}-r1',col); s.update(ser(f'p5-{g}-{a}-r1',col)); sers.append(s)
            rhos=[];ns=[]
            for s in sers:
                if len(s)<5: continue
                cyc=sorted(s); rhos.append(spearman(cyc,[s[c] for c in cyc])); ns.append(len(cyc))
            if len(rhos)<3: continue
            m=meta_spearman(rhos,ns); npos=sum(1 for x in rhos if x>0)
            res[f'{horizon}_{col}']=dict(metric=name,rhos=rhos,ns=ns,meta=m,n_pos=npos,
                                         n_runs=len(rhos),sign_p=sign_test(npos,len(rhos)))
            r0,lo,hi,p=m['random']
            print(f"  {name:16s} {len(rhos):2d} {r0:+11.3f} [{lo:+.3f}, {hi:+.3f}] {p:8.4f} "
                  f"{m['I2']:4.0f}% {npos:2d}/{len(rhos):<4d} {sign_test(npos,len(rhos)):7.3f}")
        print()
    json.dump(res,open(os.path.join(outdir,'s6_trend_meta.json'),'w'),indent=1)
    with open(os.path.join(datadir,'trend_meta.dat'),'w') as fh:
        fh.write('horizon metric k rho lo hi p I2 n_pos sign_p\n')
        for k,v in res.items():
            h,c=k.split('_',1); r0,lo,hi,p=v['meta']['random']
            fh.write(f"{h} {c} {v['n_runs']} {r0:+.4f} {lo:+.4f} {hi:+.4f} {p:.5f} "
                     f"{v['meta']['I2']:.1f} {v['n_pos']} {v['sign_p']:.4f}\n")
    return res

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
