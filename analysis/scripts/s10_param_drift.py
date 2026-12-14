#!/usr/bin/env python3
"""s10: does the size distribution of the generated candidates move toward the corpus?

If the loop learned the properties of its fine-tuning corpus rather than its
token sequences, the parameter count of the candidates should drift toward the
corpus. It is a bounded null: the median stays about 1.8 decades below the
corpus median throughout, and the pooled trend interval nearly includes zero.
"""
import csv, json, math, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, spearman_p, meta_spearman, sign_test
GENPREF={'Qwen':'qwen','DeepSeek':'deepseek','Mistral':'mistral'}

def med(v):
    s=sorted(v); n=len(s)
    return (s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2.0) if n else float('nan')

def run(supp,outdir,datadir,figdata):
    cand=list(csv.DictReader(open(os.path.join(supp,'results','per_candidate_all.csv'))))
    frz=list(csv.DictReader(open(os.path.join(
        supp,'results','frozen_control','per_candidate_frozen.csv'))))
    for r in frz:
        for k,v in GENPREF.items():
            if r['run'].startswith(k): r['gen']=v
    rows=[l.split() for l in open(os.path.join(figdata,'params_onepoch.dat')).read().splitlines()[1:]]
    corp=[float(p[1]) for p in rows if p[0]!='generated']
    genall=[float(p[1]) for p in rows if p[0]=='generated']
    AUD=[r for r in cand if r['run'].startswith('p4-') and r['valid']=='1' and r['params']]
    print('=== s10: architecture size of the generated candidates ===')
    print(f'  corpus models n = {len(corp)}, median {med(corp)/1e6:.2f} M; '
          f'generated n = {len(genall)}, median {med(genall)/1e6:.3f} M '
          f'({math.log10(med(corp)/med(genall)):.2f} decades apart)')
    mc=math.log10(med(corp)); blocks=[(1,5),(6,10),(11,15),(16,20),(21,25)]
    bt={}
    for lo,hi in blocks:
        s=[math.log10(float(r['params'])) for r in AUD if lo<=int(r['cycle'])<=hi]
        bt[f'{lo}-{hi}']=dict(n=len(s),median_log10=med(s),gap=abs(med(s)-mc))
        print(f'    cycles {lo:2d}-{hi:<2d} n = {len(s):4d}, median {10**med(s)/1e6:.3f} M, '
              f'gap to the corpus {abs(med(s)-mc):.3f} decades')
    rh=[];ns=[];per={}
    for runv in sorted(set(r['run'] for r in AUD)):
        s=[(int(r['cycle']),math.log10(float(r['params']))) for r in AUD if r['run']==runv]
        rho=spearman([a for a,_ in s],[b for _,b in s])
        per[runv]=dict(rho=rho,p=spearman_p(rho,len(s)),n=len(s)); rh.append(rho); ns.append(len(s))
    m=meta_spearman(rh,ns); npos=sum(1 for x in rh if x>0)
    print(f'  pooled rho = {m["random"][0]:+.3f} [{m["random"][1]:+.3f}, {m["random"][2]:+.3f}], '
          f'p = {m["random"][3]:.4f}; positive in {npos}/{len(rh)} runs, '
          f'sign-test p = {sign_test(npos,len(rh)):.3f}')
    fz={}
    for g in ['qwen','deepseek','mistral']:
        s=[(int(r['cycle']),math.log10(float(r['params']))) for r in frz
           if r.get('gen')==g and r['valid']=='1' and r['params']]
        rho=spearman([a for a,_ in s],[b for _,b in s])
        fz[g]=dict(rho=rho,p=spearman_p(rho,len(s)),n=len(s))
    print('  frozen-generator control: ' + ', '.join(f'{g} {v["rho"]:+.3f}' for g,v in fz.items()))
    json.dump(dict(corpus_median=med(corp),generated_median=med(genall),blocks=bt,
                   per_run=per,meta=m,sign_p=sign_test(npos,len(rh)),frozen=fz),
              open(os.path.join(outdir,'s10_param_drift.json'),'w'),indent=1)
    return per

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data,a.data)
