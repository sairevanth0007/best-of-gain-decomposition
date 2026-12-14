#!/usr/bin/env python3
"""s2: a stopping rule built only from what the loop already logs.

probe_P and probe_H are recorded at the start of every cycle, so their ratio
costs nothing to monitor. Two rules are evaluated on the six R1 runs: a rise of
the held-out loss above its running minimum, and a threshold on H/P. For each,
the script reports the cycle it fires at, the run's actual held-out minimum, and
what stopping there would have cost in best one-epoch accuracy and saved in
evaluated candidates. The threshold is read off these six runs, so this is a
descriptive rule, not a validated one.
"""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_stats import spearman, mean_sd
RUNS=[('qwen','vanilla','Qwen V'),('qwen','llmatic','Qwen L'),
      ('deepseek','vanilla','DeepSeek V'),('deepseek','llmatic','DeepSeek L'),
      ('mistral','vanilla','Mistral V'),('mistral','llmatic','Mistral L')]
RISE=0.02; HPTHR=2.0

def run(supp,outdir,datadir):
    pc=list(csv.DictReader(open(os.path.join(supp,'results','per_cycle_all.csv'))))
    out={}
    print('=== s2: stopping rules on the recorded loop diagnostics ===')
    print(f'  rule A: first cycle whose H exceeds its running minimum by more than {100*RISE:.0f}%')
    print(f'  rule B: first cycle whose H/P exceeds {HPTHR}')
    print(f"{'run':12s} {'H-min':>6s} {'rule A':>7s} {'rule B':>7s} {'|A-min|':>8s} {'|B-min|':>8s} "
          f"{'best<=min':>10s} {'best all':>9s} {'forgone':>8s} {'cand. saved':>12s}")
    for g,a,label in RUNS:
        d={}
        for r in pc:
            if r['run'] in (f'p4-{g}-{a}-r1',f'p5-{g}-{a}-r1'):
                d[int(r['cycle'])]=dict(P=float(r['probe_P']),H=float(r['probe_H']),
                                        best=float(r['best']) if r['best'] else None)
        cyc=sorted(d); H=[d[c]['H'] for c in cyc]; P=[d[c]['P'] for c in cyc]
        i=min(range(len(H)),key=lambda k:H[k]); cmin=cyc[i]
        ra=None; m=H[0]
        for k,c in enumerate(cyc):
            if H[k]<m: m=H[k]
            elif H[k]>m*(1+RISE): ra=c; break
        rb=next((c for k,c in enumerate(cyc) if H[k]/P[k]>HPTHR),None)
        bests={c:d[c]['best'] for c in cyc if d[c]['best'] is not None}
        bpre=max(v for c,v in bests.items() if c<=cmin); ball=max(bests.values())
        saved=25*(cyc[-1]-cmin)
        out[label]=dict(cycle_min=cmin,ruleA=ra,ruleB=rb,
                        errA=abs(ra-cmin) if ra else None,errB=abs(rb-cmin) if rb else None,
                        best_upto_min=bpre,best_all=ball,forgone=ball-bpre,candidates_saved=saved,
                        hp_at_min=H[i]/P[i],rho_hp=spearman(cyc,[h/p for p,h in zip(P,H)]),
                        hp_c1=H[0]/P[0],hp_c26=d[26]['H']/d[26]['P'] if 26 in d else None,
                        hp_last=H[-1]/P[-1])
        print(f"{label:12s} {cmin:6d} {str(ra):>7s} {str(rb):>7s} "
              f"{str(abs(ra-cmin) if ra else '-'):>8s} {str(abs(rb-cmin) if rb else '-'):>8s} "
              f"{bpre:10.4f} {ball:9.4f} {ball-bpre:8.4f} {saved:12d}")
    f=[v['forgone'] for v in out.values()]; m,s=mean_sd(f)
    sv=[v['candidates_saved'] for v in out.values()]
    eb=[v['errB'] for v in out.values()]; ea=[v['errA'] for v in out.values()]
    print(f"  rule B fires {min(eb)} to {max(eb)} cycles from the minimum, rule A {min(ea)} to {max(ea)}")
    print(f"  best one-epoch accuracy forgone by stopping at the minimum: "
          f"{min(f):.4f} to {max(f):.4f}, mean {m:.4f} (0.0000 in {sum(1 for x in f if x==0)} of 6 runs)")
    print(f"  candidates not evaluated: {min(sv)} to {max(sv)} of 1,250 per run "
          f"({100*min(sv)/1250:.0f}% to {100*max(sv)/1250:.0f}%)")
    print(f"  H/P rises monotonically in every run: rho = "
          f"{min(v['rho_hp'] for v in out.values()):+.3f} to {max(v['rho_hp'] for v in out.values()):+.3f}; "
          f"H/P at cycle 1 about 1.00, at the start of cycle 26 "
          f"{min(v['hp_c26'] for v in out.values()):.2f} to {max(v['hp_c26'] for v in out.values()):.2f}, "
          f"at the end {min(v['hp_last'] for v in out.values()):.2f} to "
          f"{max(v['hp_last'] for v in out.values()):.2f}")
    json.dump(out,open(os.path.join(outdir,'s2_stopping_rule.json'),'w'),indent=1)
    with open(os.path.join(datadir,'stoprule.dat'),'w') as fh:
        fh.write('run cycle_min ruleA ruleB forgone saved hp_at_min\n')
        for l,v in out.items():
            fh.write(f"{l.replace(' ','_')} {v['cycle_min']} {v['ruleA']} {v['ruleB']} "
                     f"{v['forgone']:.4f} {v['candidates_saved']} {v['hp_at_min']:.3f}\n")
    return out

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
