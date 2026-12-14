#!/usr/bin/env python3
"""s9: an exponential fit of the MAP-Elites archive occupancy.

The article states that the archive saturates after about 25 cycles. Fitting
cells(c) = Cmax (1 - exp(-c/tau)) to the recorded occupancy turns that into a
time constant, a ceiling and the cycle at which 95% of the ceiling is reached,
which is what another group needs in order to size a quality-diversity archive.
"""
import csv, json, math, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))

def run(supp,outdir,datadir):
    pc=list(csv.DictReader(open(os.path.join(supp,'results','per_cycle_all.csv'))))
    fits={}
    print('=== s9: archive saturation, cells(c) = Cmax (1 - exp(-c/tau)) ===')
    print(f"  {'run':24s} {'n':>3s} {'tau':>6s} {'Cmax':>6s} {'95% at cycle':>13s} {'observed last':>14s}")
    for runv in sorted(set(r['run'] for r in pc if 'llmatic' in r['run'] and r['archive_cells'])):
        s=sorted((int(r['cycle']),float(r['archive_cells'])) for r in pc
                 if r['run']==runv and r['archive_cells'])
        if len(s)<10: continue
        x=[a for a,_ in s]; y=[b for _,b in s]
        best=None
        for ti in range(4,321):
            tau=ti/4
            for ci in range(80,281):
                cm=ci/4
                e=sum((cm*(1-math.exp(-xi/tau))-yi)**2 for xi,yi in zip(x,y))
                if best is None or e<best[0]: best=(e,tau,cm)
        e,tau,cm=best; c95=-tau*math.log(0.05)
        fits[runv]=dict(tau=tau,Cmax=cm,sse=e,cycle95=c95,n=len(s),
                        last_cycle=x[-1],last_cells=y[-1])
        print(f"  {runv:24s} {len(s):3d} {tau:6.1f} {cm:6.1f} {c95:13.1f} "
              f"{int(y[-1]):8d} at c{x[-1]:<3d}")
    t=[v['tau'] for v in fits.values()]; c=[v['cycle95'] for v in fits.values()]
    cm=[v['Cmax'] for v in fits.values()]
    print(f'  tau {min(t):.1f} to {max(t):.1f} cycles; 95% of the ceiling by cycle '
          f'{min(c):.0f} to {max(c):.0f}; ceiling {min(cm):.0f} to {max(cm):.0f} of the 100 cells')
    json.dump(fits,open(os.path.join(outdir,'s9_archive_saturation.json'),'w'),indent=1)
    with open(os.path.join(datadir,'archive_fit.dat'),'w') as fh:
        fh.write('run n tau Cmax cycle95 last_cycle last_cells\n')
        for k,v in fits.items():
            fh.write(f"{k} {v['n']} {v['tau']:.2f} {v['Cmax']:.2f} {v['cycle95']:.2f} "
                     f"{v['last_cycle']} {int(v['last_cells'])}\n")
    return fits

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--supp',default='../supplementary_min')
    ap.add_argument('--out',default='analysis/results'); ap.add_argument('--data',default='data')
    a=ap.parse_args(); run(a.supp,a.out,a.data)
