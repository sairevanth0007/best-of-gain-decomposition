#!/usr/bin/env python3
"""s5: a distribution-free test of the sampling hypothesis.

Under the hypothesis that every cycle draws its candidates from one fixed
distribution, the number of cycles that set a new running best is a record
count, with E[R_n] = H_n = sum_{i<=n} 1/i and Var[R_n] = H_n - H^(2)_n whatever
that distribution is, and the cycle holding the overall best candidate is
uniform on 1..n. A generator that improved over the cycles would set records
later and more often than this. The test needs nothing but the per-candidate
accuracies the loop already recorded, and it tests the article's central claim
directly rather than through a monotone-trend statistic.

A simulation then states which per-cycle drift the pooled record count would
have rejected the hypothesis for, so that the null is bounded.
"""
import csv, json, math, os, random, statistics, sys, collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib_stats import norm_cdf, mean_sd

RUNS25=[f'p4-{g}-{a}-r{i}' for g in ['qwen','deepseek','mistral']
        for a,i in [('vanilla',1),('llmatic',1),('llmatic',2),('llmatic',3)]]
R1=[('qwen','vanilla'),('qwen','llmatic'),('deepseek','vanilla'),
    ('deepseek','llmatic'),('mistral','vanilla'),('mistral','llmatic')]

def harmonic(n,p=1): return sum(1.0/i**p for i in range(1,n+1))

def best_per_cycle(rr):
    d=collections.defaultdict(list)
    for r in rr:
        if r['valid']=='1' and r['accuracy']: d[int(r['cycle'])].append(float(r['accuracy']))
    return {c:max(v) for c,v in d.items()}

def records(seq):
    out=[];m=-1e9
    for i,v in enumerate(seq,1):
        if v>m: out.append(i); m=v
    return out

def run(supp,outdir,datadir):
    rows=list(csv.DictReader(open(os.path.join(supp,'results','per_candidate_all.csv'))))
    print('=== s5: record-count test of the sampling hypothesis ===')
    print()
    tabs={}
    for horizon,label in [(25,'25 cycles, 12 audited runs'),(50,'50 cycles, the six R1 runs')]:
        E=harmonic(horizon); V=harmonic(horizon)-harmonic(horizon,2)
        print(f'--- {label} ---')
        print(f'  E[records] = H_{horizon} = {E:.3f}, SD = {math.sqrt(V):.3f}')
        print(f"  {'run':24s} {'records':>8s} {'argmax':>7s} {'last record':>12s}  record cycles")
        tab=[]
        srcs=[(r,[r]) for r in RUNS25] if horizon==25 else \
             [(f'{g}-{a}',[f'p4-{g}-{a}-r1',f'p5-{g}-{a}-r1']) for g,a in R1]
        for name,runs in srcs:
            bp=best_per_cycle([r for r in rows if r['run'] in runs])
            cyc=sorted(bp); seq=[bp[c] for c in cyc]
            rec=records(seq); rc=[cyc[i-1] for i in rec]
            am=cyc[max(range(len(seq)),key=lambda i:seq[i])]
            tab.append(dict(run=name,n=len(seq),records=len(rec),argmax=am,
                            last_record=rc[-1],record_cycles=rc))
            print(f"  {name:24s} {len(rec):8d} {am:7d} {rc[-1]:12d}  {rc}")
        obs=[t['records'] for t in tab]; k=len(obs)
        tot=sum(obs); Et=k*E; SDt=math.sqrt(k*V); z=(tot-Et)/SDt
        am=[t['argmax'] for t in tab]; m,_=mean_sd(am)
        Ea=(horizon+1)/2; Va=(horizon*horizon-1)/12
        za=(m-Ea)/math.sqrt(Va/k)
        half=horizon//2
        late=sum(1 for t in tab for c in t['record_cycles'] if c>half)
        Elate=sum(1.0/i for i in range(half+1,horizon+1))*k
        print(f'  pooled: {tot} records, {Et:.1f} expected (SD {SDt:.2f}), '
              f'z = {z:+.2f}, two-sided p = {2*(1-norm_cdf(abs(z))):.3f}')
        print(f'  argmax cycle: mean {m:.1f} against {Ea:.1f} if uniform, z = {za:+.2f}, '
              f'two-sided p = {2*(1-norm_cdf(abs(za))):.3f}, range {min(am)} to {max(am)}')
        print(f'  records after cycle {half}: {late} observed, {Elate:.1f} expected')
        print()
        tabs[horizon]=dict(E=E,V=V,runs=tab,total=tot,expected=Et,z=z,
                           p=2*(1-norm_cdf(abs(z))),argmax_mean=m,argmax_expected=Ea,
                           argmax_z=za,argmax_p=2*(1-norm_cdf(abs(za))),
                           late_observed=late,late_expected=Elate,half=half)
    # power
    acc=[float(r['accuracy']) for r in rows
         if r['run'].startswith('p4-') and r['valid']=='1' and r['accuracy']]
    sd=statistics.pstdev(acc)
    pcy=collections.Counter()
    for r in rows:
        if r['run'].startswith('p4-') and r['valid']=='1' and r['accuracy']:
            pcy[(r['run'],r['cycle'])]+=1
    kk=round(statistics.mean(pcy.values()))
    print('--- which per-cycle drift the pooled record count would have detected ---')
    print(f'  resampling the {len(acc)} observed valid accuracies (SD {sd:.4f}), '
          f'{kk} valid candidates per cycle')
    def sim(nruns,ncyc,delta,reps,seed=7):
        rnd=random.Random(seed)
        E=nruns*harmonic(ncyc); SD=math.sqrt(nruns*(harmonic(ncyc)-harmonic(ncyc,2)))
        crit=E+1.959963985*SD; hits=0
        for _ in range(reps):
            tot=0
            for _r in range(nruns):
                m=-9e9;rec=0
                for c in range(1,ncyc+1):
                    v=max(rnd.choice(acc)+delta*(c-1) for _ in range(kk))
                    if v>m: rec+=1;m=v
                tot+=rec
            hits+=(tot>crit)
        return hits/reps
    pw={}
    for nruns,ncyc,lab in [(12,25,'12 runs x 25 cycles'),(6,50,'6 runs x 50 cycles')]:
        row={}
        for d in [0.0,0.0005,0.0010,0.0015,0.0020,0.0030]:
            row[d]=sim(nruns,ncyc,d,1500)
        pw[lab]=row
        ok=[d for d in sorted(row) if row[d]>=0.8]
        print(f'  {lab}: ' + ', '.join(f'{d:.4f}/cycle -> power {row[d]:.2f}' for d in sorted(row)))
        if ok: print(f'    power 0.8 at {ok[0]:.4f} per cycle, i.e. {ok[0]*ncyc:+.3f} over the run')
    json.dump(dict(h25=tabs[25],h50=tabs[50],power=dict(sd=sd,k=kk,n=len(acc),
              curves={k:{str(a):b for a,b in v.items()} for k,v in pw.items()})),
              open(os.path.join(outdir,'s5_record_test.json'),'w'),indent=1)
    with open(os.path.join(datadir,'records.dat'),'w') as fh:
        fh.write('horizon run records expected argmax last_record\n')
        for h in (25,50):
            for t in tabs[h]['runs']:
                fh.write(f"{h} {t['run']} {t['records']} {tabs[h]['E']:.4f} "
                         f"{t['argmax']} {t['last_record']}\n")
    return tabs

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
