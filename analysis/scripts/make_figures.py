#!/usr/bin/env python3
"""Build the new figures from the .dat files in data/. Greyscale only, so that
they read in monochrome (JAIR rule)."""
import csv, json, math, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size':8,'axes.linewidth':0.6,'xtick.labelsize':7,
                     'ytick.labelsize':7,'legend.fontsize':6.5,'axes.labelsize':8,
                     'lines.linewidth':1.0,'figure.dpi':200,
                     'font.family':'serif','pdf.fonttype':42})
GREY=['0.0','0.35','0.6']
MK=['o','s','^','v','D','*']

def readdat(p):
    with open(p) as f:
        hdr=f.readline().split()
        rows=[l.split() for l in f if l.strip()]
    return hdr,rows

def fig_htraj(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'htraj50.dat'))
    cyc=[int(r[0]) for r in rows]
    runs=[('qwen_vanilla','Qwen V'),('qwen_llmatic','Qwen L'),
          ('deepseek_vanilla','DeepSeek V'),('deepseek_llmatic','DeepSeek L'),
          ('mistral_vanilla','Mistral V'),('mistral_llmatic','Mistral L')]
    s1=json.load(open(os.path.join(results,'s1_heldout_trajectory.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    for i,(key,lab) in enumerate(runs):
        iH=hdr.index(f'{key}_H'); iP=hdr.index(f'{key}_P')
        H=[float(r[iH]) for r in rows]; P=[float(r[iP]) for r in rows]
        c=GREY[i//2]; ls='-' if i%2==0 else '--'
        ax[0].plot(cyc,H,color=c,ls=ls,label=lab)
        ax[0].plot(cyc,P,color=c,ls=ls,lw=0.5,alpha=0.55)
        cm=s1['per_run'][lab]['probe_cycle_min']
        ax[0].plot([cm],[H[cm-1]],marker=MK[i],color=c,ms=4,mfc='white',mew=0.8,ls='none')
        ax[1].plot(cyc,[h/p for h,p in zip(H,P)],color=c,ls=ls,label=lab)
    ax[0].set_yscale('log'); ax[0].set_xlabel('start of cycle')
    ax[0].set_ylabel('loss (log scale)')
    ax[0].set_title('(a) held-out $H$ (bold) and training $P$ (faint)',fontsize=8)
    ax[0].legend(ncol=2,frameon=False,loc='upper right')
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[1].axhline(2.0,color='0.0',lw=0.6,ls=':')
    ax[1].set_xlabel('start of cycle'); ax[1].set_ylabel('$H/P$')
    ax[1].set_title('(b) generalisation ratio $H/P$',fontsize=8)
    ax[1].annotate('$H/P=2$',xy=(3,2.08),fontsize=6.5)
    ax[1].legend(ncol=2,frameon=False,loc='upper left')
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_htraj.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_errors(data,figdir):
    hdr,rows=readdat(os.path.join(data,'errorblocks.dat'))
    cats=['valid','shape','interface','no_code','syntax_import','other']
    nice={'valid':'valid','shape':'shape error','interface':'interface error',
          'no_code':'no code emitted','syntax_import':'syntax / import','other':'other'}
    blocks=[r[0] for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.4))
    for i,c in enumerate(cats):
        j=hdr.index(c)
        y=[100*float(r[j]) for r in rows]
        ax[0].plot(range(len(blocks)),y,marker=MK[i%len(MK)],ms=3.2,
                   color=['0.0','0.25','0.55','0.0','0.25','0.55'][i],
                   ls=['-','-','-','--','--','--'][i],label=nice[c])
    ax[0].set_xticks(range(len(blocks))); ax[0].set_xticklabels(blocks)
    ax[0].set_xlabel('cycle block'); ax[0].set_ylabel('share of non-duplicate candidates (%)')
    ax[0].set_title('(a) over the cycles, 12 audited runs',fontsize=8)
    ax[0].set_ylim(0,96)
    ax[0].legend(frameon=False,ncol=3,loc='upper center',columnspacing=0.8,handlelength=1.6); ax[0].grid(alpha=0.2,lw=0.4)
    hdr2,rows2=readdat(os.path.join(data,'errorpooled.dat'))
    keep=['shape','no_code','interface','syntax_import','other','valid']
    labs=[nice[k] for k in keep]
    ft=[];fz=[];fte=[];fze=[]
    m={r[0]:r for r in rows2}
    for k in keep:
        r=m[k]
        ft.append(100*float(r[1])); fte.append((100*(float(r[1])-float(r[2])),
                                                100*(float(r[3])-float(r[1]))))
        fz.append(100*float(r[4])); fze.append((100*(float(r[4])-float(r[5])),
                                                100*(float(r[6])-float(r[4]))))
    y=range(len(keep)); h=0.36
    ax[1].barh([v+h/2 for v in y],ft,height=h,color='0.25',
               xerr=list(zip(*fte)),error_kw=dict(lw=0.6,capsize=1.5),label='fine-tuned')
    ax[1].barh([v-h/2 for v in y],fz,height=h,color='0.75',edgecolor='0.2',lw=0.4,
               xerr=list(zip(*fze)),error_kw=dict(lw=0.6,capsize=1.5),label='frozen generator')
    ax[1].set_yticks(list(y)); ax[1].set_yticklabels(labs)
    ax[1].invert_yaxis(); ax[1].set_xlabel('share of non-duplicate candidates (%)')
    ax[1].set_title('(b) fine-tuned against frozen, LLMatic R1',fontsize=8)
    ax[1].set_xlim(0,66)
    ax[1].legend(frameon=False,loc='center right'); ax[1].grid(alpha=0.2,lw=0.4,axis='x')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_errors.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_records(data,figdir,results):
    s5=json.load(open(os.path.join(results,'s5_record_test.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.3))
    for k,(key,ttl,hz) in enumerate([('h25','(a) 25 cycles, 12 runs',25),
                                     ('h50','(b) 50 cycles, 6 runs',50)]):
        d=s5[key]; names=[t['run'].replace('p4-','').replace('-r','R') for t in d['runs']]
        vals=[t['records'] for t in d['runs']]
        ax[k].bar(range(len(vals)),vals,color='0.55',edgecolor='0.1',lw=0.4)
        ax[k].axhline(d['E'],color='0.0',lw=0.9,ls='--',
                      label=f"$H_{{{hz}}}$ = {d['E']:.2f} expected")
        ax[k].axhline(d['E']+math.sqrt(d['V']),color='0.0',lw=0.5,ls=':')
        ax[k].axhline(max(0,d['E']-math.sqrt(d['V'])),color='0.0',lw=0.5,ls=':',
                      label='$\\pm$ 1 SD')
        ax[k].set_xticks(range(len(vals)))
        ax[k].set_xticklabels(names,rotation=70,ha='right',fontsize=5.5)
        ax[k].set_ylabel('cycles that set a new best')
        ax[k].set_title(ttl,fontsize=8)
        ax[k].set_ylim(0,max(vals)*1.55)
        ax[k].legend(frameon=False,loc='upper left')
        ax[k].grid(alpha=0.2,lw=0.4,axis='y')
        ax[k].annotate(f"pooled {d['total']} records vs {d['expected']:.1f} expected, "
                       f"$z$ = {d['z']:+.2f}",xy=(0.02,0.70),xycoords='axes fraction',fontsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_records.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_budget(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'budget.dat'))
    n=[int(r[0]) for r in rows]; y=[float(r[1]) for r in rows]; f=[float(r[2]) for r in rows]
    s8=json.load(open(os.path.join(results,'s8_corpus_dilution.json')))
    fig,ax=plt.subplots(figsize=(3.3,2.4))
    ax.plot(n,y,color='0.0',label='mean best-so-far, 12 runs')
    ax.plot(n,f,color='0.45',ls='--',
            label=f"$0.5354 + 0.0284\\,\\ln n$ ($R^2$ = {s8['fit']['r2']:.2f})")
    ax.axhline(0.6339,color='0.0',lw=0.6,ls=':')
    ax.annotate('reference ga-mut-305',xy=(60,0.6365),fontsize=6)
    ax.set_xscale('log'); ax.set_xlabel('valid candidates evaluated')
    ax.set_ylabel('best one-epoch accuracy')
    ax.legend(frameon=False,loc='lower right'); ax.grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(figdir,'fig_budget.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_arminv(data,figdir,results):
    """Within-generator (two seeding arms) against between-generator spread of
    the held-out trajectory."""
    hdr,rows=readdat(os.path.join(data,'arminv.dat'))
    c=[int(r[0]) for r in rows]
    s11=json.load(open(os.path.join(results,'s11_arm_invariance.json')))
    fig,ax=plt.subplots(figsize=(3.4,2.4))
    for i,(key,lab) in enumerate([('qwen_within','Qwen, V vs L'),
                                  ('deepseek_within','DeepSeek, V vs L'),
                                  ('mistral_within','Mistral, V vs L')]):
        j=hdr.index(key)
        ax.plot(c,[float(r[j]) for r in rows],color=GREY[i],ls='-',lw=0.9,label=lab)
    j=hdr.index('between_max')
    ax.plot(c,[float(r[j]) for r in rows],color='0.0',ls='--',lw=1.2,
            label='between generators')
    ax.axhline(s11['within_median'],color='0.0',lw=0.5,ls=':')
    ax.annotate('median within a generator: %.1f%%'%s11['within_median'],
                xy=(0.03,0.08),xycoords='axes fraction',fontsize=6)
    ax.set_yscale('log'); ax.set_xlabel('start of cycle')
    ax.set_ylabel('relative difference of $\\widetilde{H}$ (%)')
    ax.legend(frameon=False,loc='lower right',ncol=1)
    ax.grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(figdir,'fig_arminv.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_yieldhump(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'yieldhump.dat'))
    b=[r[0] for r in rows]
    g=[100*float(r[hdr.index('gross')]) for r in rows]
    lo=[100*float(r[hdr.index('lo')]) for r in rows]
    hi=[100*float(r[hdr.index('hi')]) for r in rows]
    nd=[100*float(r[hdr.index('nondup')]) for r in rows]
    du=[100*float(r[hdr.index('dup')]) for r in rows]
    wm=[float(r[hdr.index('weighted')]) for r in rows]
    x=list(range(len(b)))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.4))
    clo=[100*float(r[hdr.index('clo')]) for r in rows]
    chi=[100*float(r[hdr.index('chi')]) for r in rows]
    ax[0].errorbar(x,g,yerr=[[a-c for a,c in zip(g,clo)],[c-a for a,c in zip(g,chi)]],
                   color='0.0',marker='none',lw=0.8,capsize=3.5,ls='none',
                   label='95% on the effective sample size')
    ax[0].errorbar(x,g,yerr=[[a-c for a,c in zip(g,lo)],[c-a for a,c in zip(g,hi)]],
                   color='0.0',marker='o',ms=3.5,lw=2.2,capsize=1.6,
                   capthick=2.2,label='valid per candidate generated (binomial 95%)')
    ax[0].plot(x,nd,color='0.45',ls='--',marker='s',ms=3.0,
               label='valid per non-duplicate candidate')
    ax[0].plot(x,du,color='0.0',ls=':',marker='^',ms=3.0,label='refused duplicates')
    ax[0].set_xticks(x); ax[0].set_xticklabels(b)
    ax[0].set_xlabel('cycle block'); ax[0].set_ylabel('share of candidates (%)')
    ax[0].set_ylim(0,96)
    ax[0].legend(frameon=False,loc='upper left',ncol=1,fontsize=5.8,
                 handlelength=1.4,labelspacing=0.22)
    ax[0].set_title('(a) the yield is a hump, 12 audited runs',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    s13=json.load(open(os.path.join(results,'s13_yield_hump.json')))
    ax[1].plot(x,wm,color='0.0',marker='o',ms=3.5,
               label='mean over all 25 candidates')
    ax[1].axhline(s13['mean_valid_accuracy'],color='0.45',ls='--',lw=0.9,
                  label='mean over the valid candidates (%.3f)'%s13['mean_valid_accuracy'])
    ax[1].annotate('apparent gain %+.3f'%s13['apparent_gain'],
                   xy=(0.06,0.42),xycoords='axes fraction',fontsize=6.5)
    ax[1].set_xticks(x); ax[1].set_xticklabels(b)
    ax[1].set_xlabel('cycle block'); ax[1].set_ylabel('one-epoch accuracy')
    ax[1].set_ylim(0,0.60); ax[1].legend(frameon=False,loc='upper left')
    ax[1].set_title('(b) what the hump does to a mean over all candidates',fontsize=8)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_yieldhump.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_sizeproxy(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'sizeproxy.dat'))
    pr=[float(r[hdr.index('proxy')]) for r in rows]
    pa=[math.log10(float(r[hdr.index('params')])) for r in rows]
    de=[float(r[hdr.index('delta')]) for r in rows]
    s14=json.load(open(os.path.join(results,'s14_size_proxy.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.4))
    for k,(xs,xl,ttl,key) in enumerate([
            (pa,'$\\log_{10}$ parameters','(a) parameter count','size'),
            (pr,'three-seed one-epoch score','(b) the loop\'s selection score','proxy')]):
        ax[k].axhline(0.0,color='0.0',lw=0.6,ls=':')
        ax[k].plot(xs,de,marker='o',ms=4,mfc='white',mew=0.9,color='0.0',ls='none')
        ax[k].set_xlabel(xl)
        if k==0: ax[k].set_ylabel('50-epoch accuracy $-$ in-batch reference')
        ax[k].set_title('%s: $\\rho$ = %+.3f [%+.2f, %+.2f]'
                        %(ttl,s14[key]['rho'],s14[key]['ci'][0],s14[key]['ci'][1]),
                        fontsize=8)
        ax[k].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_sizeproxy.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_sizeacc(data,figdir,results):
    """The one-epoch score against the parameter count: the relation over the
    generated candidates and the corpus, and the size bands the generator
    samples against the band the score rewards."""
    hdr,rows=readdat(os.path.join(data,'sizeacc.dat'))
    s17=json.load(open(os.path.join(results,'s17_size_score.json')))
    lo=[float(r[hdr.index('lo')]) for r in rows]
    ctr=[v+0.25 for v in lo]
    gmed=[float(r[hdr.index('gen_median')]) for r in rows]
    gp90=[float(r[hdr.index('gen_p90')]) for r in rows]
    cmed=[float(r[hdr.index('cor_median')]) for r in rows]
    share=[float(r[hdr.index('gen_share')]) for r in rows]
    ng=[int(r[hdr.index('n_gen')]) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    a=ax[0]
    gx=[c for c,n in zip(ctr,ng) if n>=10]; gy=[m for m,n in zip(gmed,ng) if n>=10]
    gy9=[m for m,n in zip(gp90,ng) if n>=10]
    a.plot(gx,gy,color='0.0',marker='o',ms=3.5,mfc='white',mew=0.9,lw=1.0,
           label='generated, median')
    a.plot(gx,gy9,color='0.45',marker='^',ms=3.2,mfc='white',mew=0.8,lw=0.8,ls='--',
           label='generated, 90th percentile')
    cx=[c for c,m in zip(ctr,cmed) if m==m]; cy=[m for m in cmed if m==m]
    a.plot(cx,cy,color='0.0',marker='s',ms=4.5,mfc='0.0',lw=0.0,ls='none',
           label='corpus, median')
    pb=s17['peak_band']
    a.axvspan(pb['peak_bin'][0],pb['peak_bin'][1],color='0.85',zorder=0)
    a.axvline(math.log10(pb['gen_median_params']),color='0.0',lw=0.6,ls=':')
    a.annotate('median generated size',
               xy=(math.log10(pb['gen_median_params']),0.99),
               xycoords=('data','axes fraction'),xytext=(-2,-6),
               textcoords='offset points',fontsize=5.8,ha='right',va='top')
    a.annotate('band the score rewards',xy=(pb['peak_bin'][1],0.99),
               xycoords=('data','axes fraction'),xytext=(2,-6),
               textcoords='offset points',fontsize=5.8,ha='left',va='top')
    a.set_xlabel('$\\log_{10}$ parameters'); a.set_ylabel('one-epoch accuracy')
    a.set_title('(a) $\\rho$ = %+.3f over %d generated candidates'
                %(s17['generated']['rho'],s17['generated']['n']),fontsize=7.5)
    a.set_ylim(0.28,0.72)
    a.legend(frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.02),
             ncol=1,handlelength=1.8); a.grid(alpha=0.2,lw=0.4)
    b=ax[1]
    b.bar(ctr,[100*v for v in share],width=0.45,color='0.55',edgecolor='0.0',lw=0.5,
          label='generated candidates')
    nc=[int(r[hdr.index('n_cor')]) for r in rows]
    tc=sum(nc) or 1
    b.bar(ctr,[100*v/tc for v in nc],width=0.22,color='0.0',edgecolor='0.0',lw=0.5,
          label='corpus models')
    m=s17['matched']
    mb=[m['bins'][0][0],m['bins'][-1][1]]
    b.axvspan(mb[0],mb[1],color='0.88',zorder=0)
    b.annotate('shaded: the size range both\npools occupy, reached by %.1f%%\n'
               'of the generated candidates'%(100*m['overlap_share_of_generated']),
               xy=(0.03,0.62),xycoords='axes fraction',fontsize=5.8,ha='left')
    b.set_xlabel('$\\log_{10}$ parameters'); b.set_ylabel('share of the pool (%)')
    b.set_title('(b) where each pool lives',fontsize=7.5)
    b.set_ylim(0,88)
    b.legend(frameon=False,loc='upper left'); b.grid(alpha=0.2,lw=0.4,axis='y')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_sizeacc.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_collapse(data,figdir,results):
    """The six held-out trajectories rescaled by the cycle and the depth of
    their own minimum."""
    hdr,rows=readdat(os.path.join(data,'collapse.dat'))
    s19=json.load(open(os.path.join(results,'s19_trajectory_collapse.json')))
    t=[float(r[0]) for r in rows]
    labs=['Qwen_V','Qwen_L','DeepSeek_V','DeepSeek_L','Mistral_V','Mistral_L']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    a=ax[0]
    for i,lab in enumerate(labs):
        j=hdr.index(lab)
        a.plot(t,[float(r[j]) for r in rows],color=GREY[i%3],
               ls=['-','--'][i//3 if i//3<2 else 1] if False else ['-','--'][i%2],
               lw=0.9,label=lab.replace('_',' '))
    mean=[float(r[hdr.index('mean')]) for r in rows]
    a.plot(t,mean,color='0.0',lw=2.0,alpha=0.35)
    a.axvline(1.0,color='0.0',lw=0.5,ls=':')
    a.set_xlabel('$t$ = cycle / cycle of the minimum')
    a.set_ylabel('$\\widetilde{H}$ / $\\widetilde{H}$ at the minimum')
    co=s19['collapse']
    a.set_title('(a) six runs, rescaled: CV %.3f against %.3f raw'
                %(co['cv_normalised_mean'],co['cv_raw_mean']),fontsize=7.5)
    a.legend(frameon=False,loc='upper center',ncol=2)
    a.grid(alpha=0.2,lw=0.4)
    b=ax[1]
    lo=[float(r[hdr.index('lo')]) for r in rows]
    hi=[float(r[hdr.index('hi')]) for r in rows]
    b.fill_between(t,lo,hi,color='0.82',lw=0,label='range over the six runs')
    b.plot(t,mean,color='0.0',lw=1.3,label='mean of the six runs')
    ri=s19['rise']
    tt=[1.0+0.05*i for i in range(21)]
    b.plot(tt,[1+ri['k']*(v-1) for v in tt],color='0.0',ls='--',lw=1.0,
           label='$1 + %.2f\\,(t-1)$'%ri['k'])
    for o in s19['out_of_sample']['runs']:
        b.plot([o['t']],[o['observed']],marker='s' if o['arm']=='plain' else '^',
               ms=4.5,mfc='white' if o['arm']=='plain' else '0.0',mew=0.9,
               color='0.0',ls='none')
    b.plot([],[],marker='s',ms=4.5,mfc='white',mew=0.9,color='0.0',ls='none',
           label='monitored-loop, plain arm')
    b.plot([],[],marker='^',ms=4.5,mfc='0.0',mew=0.9,color='0.0',ls='none',
           label='monitored-loop, monitored arm')
    b.axvline(1.0,color='0.0',lw=0.5,ls=':')
    b.set_xlim(0.7,2.0); b.set_ylim(0.95,1.42); b.set_xlabel('$t$ = cycle / cycle of the minimum')
    b.set_title('(b) the same curve against six runs it was not fitted on',
                fontsize=7.5)
    b.legend(frameon=False,loc='upper left',ncol=1,handlelength=1.8)
    b.grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_collapse.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_scoreres(data,figdir,results):
    """How often full training orders two candidates as the one-epoch score
    does, against the size of the score difference."""
    hdr,rows=readdat(os.path.join(data,'scoreres.dat'))
    s18=json.load(open(os.path.join(results,'s18_score_resolution.json')))
    ctr,rate,el,eh,ns=[],[],[],[],[]
    for r in rows:
        lo=float(r[hdr.index('lo')]); hi=float(r[hdr.index('hi')])
        hi=min(hi,lo+0.01) if hi>0.5 else hi
        ctr.append((lo+hi)/2); rate.append(float(r[hdr.index('rate')]))
        el.append(float(r[hdr.index('rate')])-float(r[hdr.index('lo_ci')]))
        eh.append(float(r[hdr.index('hi_ci')])-float(r[hdr.index('rate')]))
        ns.append(int(r[hdr.index('n')]))
    fig,ax=plt.subplots(figsize=(3.6,2.5))
    ax.axhline(0.5,color='0.0',lw=0.7,ls='--')
    ax.annotate('chance',xy=(0.9,0.505),xycoords=('axes fraction','data'),
                fontsize=6,ha='right')
    ax.errorbar(ctr,rate,yerr=[el,eh],fmt='o',ms=4.5,mfc='white',mew=0.9,
                color='0.0',ecolor='0.35',elinewidth=0.8,capsize=2.0)
    for x,y,n in zip(ctr,rate,ns):
        ax.annotate('n=%d'%n,xy=(x,y),xytext=(0,7),textcoords='offset points',
                    fontsize=5.8,ha='center')
    ax.set_ylim(0.2,1.03)
    ax.set_xlabel('difference in the one-epoch score')
    ax.set_ylabel('full training agrees with the score')
    ax.set_title('%d pairs of %d fully trained models; the pipeline\nselects over a '
                 'score span of %.3f'%(s18['n_pairs'],s18['n_models'],
                                       s18['score_span']),fontsize=7.5)
    ax.grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(figdir,'fig_scoreres.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_singlerun(data,figdir,results):
    """Every per-run trend interval of Table 25, ordered by rho: what one run
    reporting one metric would have been entitled to claim."""
    hdr,rows=readdat(os.path.join(data,'singlerun.dat'))
    s22=json.load(open(os.path.join(results,'s22_single_run_risk.json')))
    rho=[float(r[hdr.index('rho')]) for r in rows]
    lo=[float(r[hdr.index('lo')]) for r in rows]
    hi=[float(r[hdr.index('hi')]) for r in rows]
    sig=[int(r[hdr.index('sig')]) for r in rows]
    met=[r[hdr.index('metric')] for r in rows]
    y=list(range(1,len(rho)+1))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.9),gridspec_kw={'width_ratios':[2.1,1.0]})
    a=ax[0]
    a.axvline(0.0,color='0.0',lw=0.7,ls='--')
    mk={'best':'o','yield':'s','dupl':'^'}
    for i,(r_,l_,h_,s_,m_) in enumerate(zip(rho,lo,hi,sig,met),1):
        a.plot([l_,h_],[i,i],color='0.0' if s_ else '0.62',lw=0.9 if s_ else 0.7)
        a.plot([r_],[i],marker=mk.get(m_,'o'),ms=3.4,color='0.0' if s_ else '0.62',
               mfc='0.0' if s_ else 'white',mew=0.7,ls='none')
    for m_,lab in (('best','best accuracy'),('yield','yield'),('dupl','duplicates')):
        a.plot([],[],marker=mk[m_],ms=3.4,color='0.0',mfc='0.0',mew=0.7,ls='none',label=lab)
    a.set_ylim(0,len(rho)+1); a.set_xlim(-1.0,1.0)
    a.set_yticks([]); a.set_xlabel('per-run Spearman $\\rho$ with the cycle index')
    a.set_ylabel('the %d (run, horizon, metric) cells'%len(rho))
    a.set_title('(a) %d of %d intervals exclude zero (%.0f%%), %d of them upwards'
                %(s22['significant'],s22['cells'],100*s22['rate'],
                  s22['significant_positive']),fontsize=7.5)
    a.legend(frameon=False,loc='lower right',handlelength=1.2)
    a.grid(alpha=0.2,lw=0.4,axis='x')
    b=ax[1]
    labs=['any\nmetric','yield','best\naccuracy','nominal\nlevel']
    vals=[s22['family_rate_positive'],s22['per_metric']['yield']['rate_pos'],
          s22['per_metric']['best']['rate_pos'],s22['nominal']]
    b.bar(range(4),vals,color=['0.25','0.5','0.65','0.85'],width=0.62,
          edgecolor='0.0',linewidth=0.6)
    for i,v in enumerate(vals):
        b.annotate('%.0f%%'%(100*v),xy=(i,v),xytext=(0,2),textcoords='offset points',
                   ha='center',fontsize=6.5)
    b.set_xticks(range(4)); b.set_xticklabels(labs,fontsize=6.2)
    b.set_ylim(0,0.5); b.set_ylabel('one run reports a rise')
    b.set_title('(b) chance that a single run\nallows an improvement to be claimed',
                fontsize=7.5)
    b.grid(alpha=0.2,lw=0.4,axis='y')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_singlerun.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_noisepred(data,figdir,results):
    """The measured resolution of the one-epoch score against the curve its own
    replicate spread predicts, with no fitted parameter."""
    hdr,rows=readdat(os.path.join(data,'noisepred.dat'))
    s23=json.load(open(os.path.join(results,'s23_score_noise.json')))
    import math as _m
    ctr,obs,el,eh,pred,ns=[],[],[],[],[],[]
    for r in rows:
        lo=float(r[hdr.index('lo')]); hi=float(r[hdr.index('hi')])
        if hi>0.5: hi=s23['proxy_range']
        ctr.append((lo+hi)/2); obs.append(float(r[hdr.index('observed')]))
        el.append(float(r[hdr.index('observed')])-float(r[hdr.index('obs_lo')]))
        eh.append(float(r[hdr.index('obs_hi')])-float(r[hdr.index('observed')]))
        pred.append(float(r[hdr.index('predicted')])); ns.append(int(r[hdr.index('n')]))
    sd=s23['sd_of_difference']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    a=ax[0]
    xs=[0.002*i for i in range(1,41)]
    a.plot(xs,[0.5*(1+_m.erf(x/sd/_m.sqrt(2))) for x in xs],color='0.0',lw=1.1,
           label='$\\Phi(d/\\sigma_w\\sqrt{2})$, $\\sigma_w=%.4f$'%s23['sigma_within'])
    a.errorbar(ctr,obs,yerr=[el,eh],fmt='o',ms=4.5,mfc='white',mew=0.9,color='0.0',
               ecolor='0.35',elinewidth=0.8,capsize=2.0,label='measured, 169 pairs')
    a.axhline(0.5,color='0.0',lw=0.6,ls=':')
    a.axvline(s23['proxy_range'],color='0.0',lw=0.6,ls='--')
    a.annotate('the span the pipeline\nselects over',xy=(s23['proxy_range'],1.045),
               xytext=(-4,0),textcoords='offset points',fontsize=5.8,ha='right',va='top')
    a.set_xlim(0,0.08); a.set_ylim(0.3,1.06)
    a.set_xlabel('difference $d$ in the one-epoch score')
    a.set_ylabel('full training agrees')
    a.set_title('(a) %d of %d bands inside the measured interval'
                %(s23['bands_inside_interval'],s23['bands_total']),fontsize=7.5)
    a.legend(frameon=False,loc='lower right',fontsize=6,handlelength=1.4,
             borderpad=0.1,labelspacing=0.25)
    a.grid(alpha=0.2,lw=0.4)
    b=ax[1]
    bd=s23['bands']; keys=sorted(bd)
    x=range(len(keys))
    b.bar([i-0.19 for i in x],[bd[k]['sigma_within'] for k in keys],width=0.36,
          color='0.3',edgecolor='0.0',linewidth=0.5,label='$\\sigma_w$ inside the band')
    b.bar([i+0.19 for i in x],[bd[k]['sigma_between'] for k in keys],width=0.36,
          color='0.75',edgecolor='0.0',linewidth=0.5,label='$\\sigma_b$ inside the band')
    b.axhline(s23['proxy_range'],color='0.0',lw=0.8,ls='--')
    b.set_ylim(0,0.105)
    b.annotate('the span the pipeline selects over',xy=(-0.45,s23['proxy_range']),
               xytext=(0,3),textcoords='offset points',fontsize=5.8,ha='left')
    b.set_xticks(list(x))
    b.set_xticklabels(['$10^{%s}$'%k.split('-')[0] for k in keys],fontsize=6)
    b.set_xlabel('half-decade of the parameter count')
    b.set_ylabel('SD of the one-epoch score')
    b.set_title('(b) at a fixed size the score still spreads\nas wide as the range it selects on',
                fontsize=7.5)
    b.legend(frameon=False,loc='upper right',fontsize=6,handlelength=1.2,
             borderpad=0.1,labelspacing=0.25)
    b.grid(alpha=0.2,lw=0.4,axis='y')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_noisepred.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_errbudget(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'errbudget.dat'))
    s30=json.load(open(os.path.join(results,'s30_proxy_error_budget.json')))
    s33=json.load(open(os.path.join(results,'s33_selection_value.json')))
    lo=[float(r[0]) for r in rows]; hi=[min(float(r[1]),s30['bands'][-1]['lo']+0.02) for r in rows]
    mid=[(a+min(b,0.05))/2 for a,b in zip(lo,[float(r[1]) for r in rows])]
    obs=[float(r[3]) for r in rows]; ol=[float(r[4]) for r in rows]; oh=[float(r[5]) for r in rows]
    orc=[float(r[6]) for r in rows]; pe=[float(r[7]) for r in rows]; pw=[float(r[8]) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    ax[0].errorbar(mid,obs,yerr=[[o-l for o,l in zip(obs,ol)],[h-o for o,h in zip(obs,oh)]],
                   fmt='o',color='0.0',ms=4,capsize=2,lw=0.8,label='measured')
    ax[0].plot(mid,orc,marker='s',ms=3.5,color='0.0',ls=':',mfc='white',
               label='oracle proxy (criterion noise only)')
    ax[0].plot(mid,pw,marker='^',ms=3.5,color='0.35',ls='--',
               label=r'predicted, $\sigma_w=%.3f$'%s30['sigma_w'])
    ax[0].plot(mid,pe,marker='v',ms=3.5,color='0.6',ls='-',
               label=r'calibrated, $\sigma_e=%.3f$'%s30['sigma_e'])
    ax[0].axhline(0.5,color='0.0',lw=0.5,ls=':')
    ax[0].set_xlabel('difference of one-epoch score $d$')
    ax[0].set_ylabel('agreement with full training')
    ax[0].set_ylim(0.33,1.06); ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].set_title('(a) where the disagreement comes from',fontsize=8)
    ax[0].legend(frameon=False,loc='lower center',ncol=2,columnspacing=0.8,
                 handlelength=1.6,fontsize=5.8)
    hdr2,rows2=readdat(os.path.join(data,'selvalue.dat'))
    m=[int(r[0]) for r in rows2]
    ew=[float(r[1]) for r in rows2]; ee=[float(r[2]) for r in rows2]
    aw=[float(r[7]) for r in rows2]; ae=[float(r[8]) for r in rows2]
    ax[1].plot(m,ew,marker='o',ms=3.5,color='0.0',ls='-',label=r'budget converted, $\sigma_w$')
    ax[1].plot(m,ee,marker='s',ms=3.5,color='0.0',ls='--',mfc='white',
               label=r'budget converted, $\sigma_e$')
    ax[1].plot(m,aw,marker='^',ms=3.5,color='0.6',ls='-',label=r'random loss avoided, $\sigma_w$')
    ax[1].plot(m,ae,marker='v',ms=3.5,color='0.6',ls='--',mfc='white',
               label=r'random loss avoided, $\sigma_e$')
    ax[1].axvline(25,color='0.0',lw=0.5,ls=':')
    ax[1].annotate('one cycle',xy=(27,0.965),fontsize=6.5)
    ax[1].set_xscale('log'); ax[1].set_xlabel('candidates the score chooses among, $m$')
    ax[1].set_ylabel('share'); ax[1].set_ylim(0,1.06); ax[1].grid(alpha=0.2,lw=0.4)
    ax[1].set_title('(b) what the score converts',fontsize=8)
    ax[1].legend(frameon=False,loc='lower left',fontsize=5.8,handlelength=1.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_errbudget.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_funnel(data,figdir,results):
    s31=json.load(open(os.path.join(results,'s31_funnel_decomposition.json')))
    s32=json.load(open(os.path.join(results,'s32_tie_band.json')))
    hdr,rows=readdat(os.path.join(data,'proxy_pooled.dat'))
    ip,idl,ib=hdr.index('proxy'),hdr.index('delta'),hdr.index('batch')
    order=[f['funnel'] for f in s31['funnels']]
    fig,ax=plt.subplots(1,3,figsize=(6.6,2.3))
    for i,b in enumerate(order):
        xs=[float(r[ip]) for r in rows if r[ib]==b]
        ys=[float(r[idl].replace('+','')) for r in rows if r[ib]==b]
        lab=[f['label'] for f in s31['funnels'] if f['funnel']==b][0]
        ax[0].plot(xs,ys,MK[i],color=GREY[i%3],ms=4.5,mfc='white' if i%2 else GREY[i%3],
                   mew=0.9,ls='none',label=lab)
    for f in s31['funnels']:
        ax[0].plot([f['mean_proxy']],[f['mean_delta']],marker='_',color='0.0',ms=11,mew=1.4,ls='none')
    ax[0].axhline(0.0,color='0.0',lw=0.5,ls=':')
    ax[0].set_xlabel('one-epoch score'); ax[0].set_ylabel(r'$\Delta$ to in-batch reference')
    ax[0].set_ylim(-0.066,0.030); ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='lower right',fontsize=5.6,handlelength=1.0)
    ax[0].set_title('(a) the four funnels',fontsize=8)
    sp=s31['split']
    labs=['inside one\nfunnel','across two\nfunnels','all\npairs']
    keys=['within','between','all']
    for i,k in enumerate(keys):
        ax[1].bar([i],[sp[k]['rate']],color=['0.78','0.5','0.2'][i],edgecolor='0.0',lw=0.6,width=0.62)
        l,h=sp[k]['wilson']
        ax[1].plot([i,i],[l,h],color='0.0',lw=0.9)
        ax[1].plot([i-0.09,i+0.09],[l,l],color='0.0',lw=0.9)
        ax[1].plot([i-0.09,i+0.09],[h,h],color='0.0',lw=0.9)
        ax[1].annotate('%d/%d'%(sp[k]['agree'],sp[k]['n']),xy=(i,h+0.02),ha='center',fontsize=6.3)
    ax[1].axhline(0.5,color='0.0',lw=0.6,ls=':')
    ax[1].set_xticks([0,1,2]); ax[1].set_xticklabels(labs,fontsize=6.3)
    ax[1].set_ylim(0,1.0); ax[1].set_ylabel('agreement with full training')
    ax[1].set_title('(b) which comparison it gets right',fontsize=8)
    g=s32['pools']['generated']['depths']; c=s32['pools']['corpus']['depths']
    x=range(len(g))
    ax[2].plot(x,[r['share'] for r in g],marker='o',ms=4,color='0.0',ls='-',label='generated')
    ax[2].plot(x,[r['share'] for r in c],marker='s',ms=4,color='0.55',ls='--',mfc='white',
               label='corpus')
    ax[2].set_xticks(list(x))
    ax[2].set_xticklabels(['pool','top\n25%','top\n10%','top\n5%','top\n2%'],fontsize=6.3)
    ax[2].set_ylim(0,0.9); ax[2].grid(alpha=0.2,lw=0.4)
    ax[2].set_ylabel('pairs the score cannot separate')
    ax[2].legend(frameon=False,loc='upper left',fontsize=6.3)
    ax[2].set_title('(c) where the loop decides',fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_funnel.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_sizebudget(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'sizebudget.dat'))
    rows=[r for r in rows if not r[0].startswith('#')]
    s34=json.load(open(os.path.join(results,'s34_size_budget.json')))
    G=s34['pools']['generated']['by_quantile']['%.2f'%s34['headline_quantile']]
    bands=[float(r[0]) for r in rows]; n=[int(r[1]) for r in rows]
    share=[float(r[3]) for r in rows]; rate=[float(r[5]) for r in rows]
    # the architecture bootstrap, not the Wilson interval: the generator writes
    # several candidates per architecture, so a band's candidates are not
    # independent trials
    lo=[float(r[8]) for r in rows]; hi=[float(r[9]) for r in rows]
    hits=[int(round(float(r[5])*int(r[1]))) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    ax[0].bar(bands,share,width=0.42,color='0.8',edgecolor='0.0',lw=0.6,
              label='share of the generated pool')
    ax[0].set_xlabel(r'$\log_{10}$ parameters (half-decade)')
    ax[0].set_ylabel('share of the pool'); ax[0].set_ylim(0,0.40)
    axb=ax[0].twinx()
    big=[i for i in range(len(bands)) if n[i]>=s34['min_band_n']]
    axb.errorbar([bands[i] for i in big],[rate[i] for i in big],
                 yerr=[[rate[i]-lo[i] for i in big],[hi[i]-rate[i] for i in big]],
                 fmt='o',color='0.0',ms=4,capsize=2,lw=0.8,
                 label='reaches the top 5%% (bands with $n\\geq%d$;\narchitecture bootstrap)'
                       %s34['min_band_n'])
    axb.plot([bands[i] for i in range(len(bands)) if i not in big],
             [rate[i] for i in range(len(bands)) if i not in big],
             'o',color='0.55',ms=3,mfc='none',mew=0.7)
    axb.axhline(G['pooled_rate'],color='0.0',lw=0.6,ls=':')
    axb.annotate('pooled %.1f%%'%(100*G['pooled_rate']),xy=(3.0,G['pooled_rate']+0.006),fontsize=6.5)
    axb.set_ylabel('share reaching the top 5%'); axb.set_ylim(0,0.23)
    h0,l0=ax[0].get_legend_handles_labels(); h1,l1=axb.get_legend_handles_labels()
    ax[0].legend(h0+h1,l0+l1,frameon=False,loc='upper left',fontsize=6.0)
    ax[0].set_title('(a) where the good candidates are',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    qs=[];f1=[];p1=[];f2=[];p2=[];p2lo=[];p2hi=[]
    for line in open(os.path.join(data,'sizebudget.dat')):
        f=line.split()
        if f and f[0]=='#' and f[1][0].isdigit():
            qs.append(float(f[1])); f1.append(float(f[4])); p1.append(float(f[5]))
            f2.append(float(f[6])); p2.append(float(f[7]))
            p2lo.append(float(f[10])); p2hi.append(float(f[11]))
    ft=s34['headline']['fine_tuning_equivalent']
    fin=[i for i in range(len(qs)) if p2lo[i]==p2lo[i] and p2hi[i]==p2hi[i]]
    if fin:
        ax[1].fill_between([100*qs[i] for i in fin],[p2lo[i] for i in fin],
                           [p2hi[i] for i in fin],color='0.85',lw=0,
                           label='95% resampling architectures')
    ax[1].plot([100*q for q in qs],p2,marker='s',ms=4,color='0.0',ls='-',
               label=r'restrict to $10^{6.5}$--$10^{7}$')
    ax[1].plot([100*q for q in qs],p1,marker='o',ms=4,color='0.35',ls='--',
               label=r'restrict to $10^{6}$--$10^{7}$')
    ax[1].axhline(ft,color='0.0',lw=0.7,ls=':')
    ax[1].annotate('the fine-tuning (%+.4f)'%ft,xy=(96.1,ft-0.0032),fontsize=6.3)
    ax[1].set_xlabel('percentile of the pool that counts as a hit')
    ax[1].set_ylabel('best accuracy bought')
    ax[1].set_ylim(0,0.052); ax[1].grid(alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='upper left',fontsize=6.3)
    ax[1].set_title('(b) what the size prior is worth',fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_sizebudget.pdf'),bbox_inches='tight')
    plt.close(fig)

def fig_synchrony(data,figdir,results):
    s35=json.load(open(os.path.join(results,'s35_cycle_synchrony.json')))
    Q=s35['quantities']
    nice={'best':'best acc.\nper cycle','bestma':'best acc.\n5-cyc. avg',
          'H':'held-out\n$\\log H$','P':'training\n$\\log P$','HP':'$\\log H/P$'}
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
    xs=range(len(Q))
    bot=[0.0]*len(Q)
    for key,col,lab in (('share_cycle','0.15','cycle index (shared by the runs)'),
                        ('share_run','0.55','run'),('share_resid','0.85','residual')):
        ax[0].bar(xs,[q[key] for q in Q],bottom=bot,color=col,edgecolor='0.0',lw=0.5,
                  width=0.66,label=lab)
        bot=[b+q[key] for b,q in zip(bot,Q)]
    for i,q in enumerate(Q):
        ax[0].annotate('%.0f%%'%(100*q['share_cycle']),xy=(i,1.02),
                       ha='center',va='bottom',fontsize=6.5)
    ax[0].set_xticks(list(xs)); ax[0].set_xticklabels([nice[q['key']] for q in Q],fontsize=6.0)
    ax[0].set_ylabel('share of the total sum of squares'); ax[0].set_ylim(0,1.30)
    ax[0].set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax[0].legend(frameon=False,loc='upper center',ncol=1,fontsize=6.0,
                 handlelength=1.3,borderpad=0.1,labelspacing=0.25)
    ax[0].set_title('(a) 50 cycles $\\times$ 6 runs, variance split',fontsize=8)
    for i,q in enumerate(Q):
        ax[1].plot([i]*len(q['pairwise']),q['pairwise'],'o',color='0.45',ms=3,
                   mfc='none',mew=0.7)
        jk=q['pairwise_ci_jackknife']
        ax[1].plot([i,i],jk,color='0.0',lw=0.8,
                   solid_capstyle='butt')
        for yv in jk:
            ax[1].plot([i-0.09,i+0.09],[yv]*2,color='0.0',lw=0.8)
        ax[1].plot([i-0.2,i+0.2],[q['pairwise_mean']]*2,color='0.0',lw=1.4)
    ax[1].axhline(0.0,color='0.0',lw=0.5,ls=':')
    ax[1].set_xticks(list(xs)); ax[1].set_xticklabels([nice[q['key']] for q in Q],fontsize=6.0)
    ax[1].set_ylabel('rank correlation between two runs'); ax[1].set_ylim(-0.72,1.12)
    ax[1].grid(alpha=0.2,lw=0.4)
    ax[1].set_title('(b) the 15 pairs of runs, same cycles',fontsize=8)
    ax[1].annotate('bars: delete-one-run jackknife',xy=(0.03,0.04),
                   xycoords='axes fraction',fontsize=5.8)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_synchrony.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_ceiling(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'ordstat.dat'))
    n=[int(r[0]) for r in rows]
    meas=[float(r[1]) for r in rows]; lf=[float(r[2]) for r in rows]
    os_=[float(r[3]) for r in rows]
    s39=json.load(open(os.path.join(results,'s39_sampling_ceiling.json')))
    ep=s39['pool']['endpoint_moment']
    # the interval that resamples architectures, not candidates: the 200 largest
    # scores come from far fewer than 200 distinct architectures
    elo=s39['cluster_bootstrap']['endpoint_lo']; ehi=s39['cluster_bootstrap']['endpoint_hi']
    eobs=s39['endpoint_sensitivity']['e_at_1250']
    off=s39['budget_model']['anchor_offset']
    hdr2,rows2=readdat(os.path.join(data,'ceiling.dat'))
    cn=[int(r[0]) for r in rows2]; ce=[float(r[1]) for r in rows2]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    ax[0].plot(n,meas,color='0.0',lw=0.0,marker='.',ms=2.2,label='measured')
    ax[0].plot(n,lf,color='0.6',ls='--',label='log fit $a+b\\ln n$')
    ax[0].plot(n,[v+off for v in os_],color='0.0',ls='-',
               label='order statistics of the pool')
    ax[0].axhline(ep,color='0.35',lw=0.7,ls=':')
    ax[0].annotate('ceiling %.3f'%ep,xy=(6,ep-0.013),fontsize=6.5,color='0.35')
    ax[0].set_xscale('log'); ax[0].set_xlabel('evaluation budget $n$ (candidates)')
    ax[0].set_ylabel('best one-epoch accuracy')
    ax[0].set_title('(a) the measured budget curve and two models',fontsize=8)
    ax[0].legend(frameon=False,loc='lower right')
    ax[0].grid(alpha=0.2,lw=0.4)
    xr=max(cn)*1.9
    ax[1].plot(cn,ce,color='0.0',marker='o',ms=2.6,label='$E[\\mathrm{best}]$ of $n$ draws')
    ax[1].axhline(ep,color='0.35',lw=0.8,ls=':',label='fitted endpoint %.3f'%ep)
    ax[1].errorbar([xr],[ep],yerr=[[ep-elo],[ehi-ep]],color='0.35',lw=0.8,
                   capsize=2.2,marker='_',ms=5)
    ax[1].annotate('95% resampling\narchitectures',xy=(xr*0.33,ehi-0.012),fontsize=6.0,
                   color='0.35')
    # the measured best of a 50-cycle run rules out the bottom of that interval
    ax[1].axhspan(elo,eobs,color='0.90',lw=0,zorder=0)
    ax[1].annotate('excluded by the measured curve',xy=(26,elo+0.0015),fontsize=5.8,
                   color='0.45')
    for nn,lab in [(625,'25 cycles'),(1250,'50 cycles')]:
        v=ce[cn.index(nn)]
        ax[1].plot([nn],[v],marker='s',ms=4,color='0.0',mfc='white',mew=0.9,ls='none')
        ax[1].annotate(lab,xy=(nn*0.60,v-0.011),fontsize=6.3)
    ax[1].annotate('', xy=(1250,ep), xytext=(1250,ce[cn.index(1250)]),
                   arrowprops=dict(arrowstyle='<->',lw=0.7,color='0.0'))
    ax[1].annotate('%.3f left'%(ep-ce[cn.index(1250)]),
                   xy=(1420,0.5*(ep+ce[cn.index(1250)])),fontsize=6.3)
    ax[1].set_xscale('log'); ax[1].set_xlabel('evaluation budget $n$ (candidates)')
    ax[1].set_ylabel('best one-epoch accuracy')
    ax[1].set_xlim(20,xr*1.7); ax[1].set_ylim(0.645,ehi+0.012)
    ax[1].set_title('(b) where the audited budgets sit against the ceiling',fontsize=8)
    ax[1].legend(frameon=False,loc='lower right')
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_ceiling.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_stoproc(data,figdir,results):
    s40=json.load(open(os.path.join(results,'s40_stop_operating.json')))
    hdr,rows=readdat(os.path.join(data,'stoproc.dat'))
    thr=[float(r[0]) for r in rows]; sens=[float(r[1]) for r in rows]
    spec=[float(r[2]) for r in rows]; you=[float(r[3]) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    # (a) the six numbers the threshold rests on: H/P at each run's own minimum.
    # A receiver operating characteristic computed within a run would be forced
    # by the monotonicity of H/P in the cycle index, so it is not plotted.
    am=s40['at_minimum']; sep=s40['separation']
    cm=[a['cycle_min'] for a in am['per_run']]
    rv=[a['ratio_at_min'] for a in am['per_run']]
    names=[a['run'] for a in am['per_run']]
    ax[0].axhspan(sep['global_gap_hi'],sep['global_gap_lo'],color='0.88',lw=0,
                  label='band 2.0 sits in')
    ax[0].axhline(s40['rule'],color='0.0',lw=0.8,ls='--',label='threshold 2.0')
    # labels are nudged apart where two runs of one generator nearly coincide
    nudge={'Mistral V':(0.7,0.009),'Mistral L':(0.7,-0.014)}
    for x,y,nm in zip(cm,rv,names):
        mk='s' if nm.endswith('V') else 'D'
        ax[0].plot([x],[y],marker=mk,ms=4.2,color='0.0',
                   mfc='0.0' if mk=='s' else 'white',mew=0.9,ls='none')
        dx,dy=nudge.get(nm,(0.7,-0.004))
        ax[0].annotate(nm,xy=(x+dx,y+dy),fontsize=6.2,color='0.25')
    ax[0].set_xlabel("cycle of the run's own held-out minimum")
    ax[0].set_ylabel('$H/P$ at that cycle')
    ax[0].set_xlim(14,42); ax[0].set_ylim(1.78,2.12)
    ax[0].set_title('(a) the six values behind the threshold',fontsize=8)
    ax[0].legend(frameon=False,loc='lower right',fontsize=6.4)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[1].plot(thr,you,color='0.72',ls='-',lw=2.6,solid_capstyle='round',
               label="Youden's $J$")
    ax[1].plot(thr,spec,color='0.0',ls='--',lw=0.9,marker='s',ms=2.2,markevery=(1,3),
               label='specificity')
    ax[1].plot(thr,sens,color='0.0',ls='-',lw=0.9,marker='o',ms=2.2,markevery=3,
               label='sensitivity')
    ax[1].axvline(s40['rule'],color='0.35',lw=0.7,ls=':')
    ax[1].annotate('$H/P=2$\n$J=%.3f$'%s40['best_youden']['youden'],
                   xy=(s40['rule']+0.05,0.12),fontsize=6.8,color='0.0')
    ax[1].set_xlabel('threshold on $H/P$'); ax[1].set_ylabel('rate')
    ax[1].set_xlim(1.0,3.0); ax[1].set_ylim(-0.03,1.06)
    ax[1].set_title('(b) the threshold sweep',fontsize=8)
    hh,ll=ax[1].get_legend_handles_labels()
    ax[1].legend([hh[2],hh[1],hh[0]],[ll[2],ll[1],ll[0]],frameon=False,loc='upper left',bbox_to_anchor=(0.0,0.90))
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_stoproc.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_throughput(data,figdir,results):
    s42=json.load(open(os.path.join(results,'s42_throughput_bestofn.json')))
    hdr,rows=readdat(os.path.join(data,'bestofn.dat'))
    n=[int(r[0]) for r in rows]; em=[float(r[1]) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    ax[0].plot(n,em,color='0.0',lw=1.0,label='E[max] of $n$ draws from the pool')
    blk=s42['per_block']; peak=s42['peak_block']
    offs={'1-5':(-16,-9),'6-10':(-20,4),'11-15':(4,-9),'16-20':(6,0),'21-25':(-22,-10)}
    for e in blk:
        top=e['block']==peak
        ax[0].plot([e['valid_draws']],[e['exp_max']],marker='D' if top else 'o',
                   color='0.0',ms=4.5,mfc='0.0' if top else 'white',
                   mew=0.9,ls='none')
        ax[0].annotate('c%s'%e['block'],xy=(e['valid_draws'],e['exp_max']),
                       xytext=offs.get(e['block'],(4,-9)),
                       textcoords='offset points',fontsize=6)
    fz=s42['frozen_pooled']
    ax[0].plot([fz['draws_frozen']],[fz['exp_max_frozen']],marker='s',
               color='0.35',ms=5,mfc='0.35',ls='none',
               label='frozen-generator control')
    ax[0].annotate('',xy=(fz['draws_finetuned'],fz['exp_max_frozen']),
                   xytext=(fz['draws_frozen'],fz['exp_max_frozen']),
                   arrowprops=dict(arrowstyle='->',lw=0.7,color='0.35'))
    ax[0].annotate('',xy=(fz['draws_finetuned'],fz['exp_max_finetuned']),
                   xytext=(fz['draws_finetuned'],fz['exp_max_frozen']),
                   arrowprops=dict(arrowstyle='->',lw=0.7,color='0.35'))
    ax[0].annotate('fine-tuning: $%.1f\\%%\\to%.1f\\%%$ valid'
                   %(100*fz['valid_frozen'],100*fz['valid_finetuned']),
                   xy=(10.1,0.6196),fontsize=6.5,color='0.0')
    ax[0].annotate('$+%.4f$'%fz['gain_os'],
                   xy=(fz['draws_finetuned']+0.3,
                       0.5*(fz['exp_max_frozen']+fz['exp_max_finetuned'])),
                   fontsize=7,color='0.0')
    ax[0].set_xlabel('valid candidates drawn in a cycle, $n$')
    ax[0].set_ylabel('expected best one-epoch accuracy')
    ax[0].set_title('(a) throughput as best-of-$n$',fontsize=8)
    ax[0].set_xlim(6.5,16.5); ax[0].set_ylim(0.6185,0.6425)
    ax[0].legend(frameon=False,loc='upper left')
    ax[0].grid(alpha=0.2,lw=0.4)

    hdr,rows=readdat(os.path.join(data,'ksweep.dat'))
    K=[int(r[0]) for r in rows]; rho=[float(r[1]) for r in rows]
    lo=[float(r[2]) for r in rows]; hi=[float(r[3]) for r in rows]
    ax[1].fill_between(K,lo,hi,color='0.85',lw=0)
    ax[1].plot(K,rho,color='0.0',lw=1.0)
    ax[1].axhline(0.0,color='0.0',lw=0.6,ls=':')
    sw=s42['competence_phase']['sweep']
    kls=sw['K_argmax']
    ax[1].axvline(kls,color='0.35',lw=0.6,ls='--')
    relo=[float(r[hdr.index('relo')]) for r in rows]
    rehi=[float(r[hdr.index('rehi')]) for r in rows]
    ax[1].fill_between(K,[max(-1.0,v) for v in relo],[min(1.0,v) for v in rehi],
                       color='0.80',lw=0,zorder=0,
                       label='random-effects 95% over the 6 runs')
    ax[1].annotate('strongest at $K=%d$\n(sweep-wide $p=%.3f$)'%(kls,sw['p_sweepwide']),
                   xy=(kls+1.5,0.42),fontsize=6.5)
    ax[1].legend(frameon=False,loc='lower right',fontsize=6.0)
    ax[1].set_xlabel('cycles included, $K$')
    ax[1].set_ylabel(r'pooled $\rho$ with the cycle index')
    ax[1].set_title('(b) where the rise lives',fontsize=8)
    ax[1].set_xlim(4,50)
    ax[1].grid(alpha=0.2,lw=0.4)

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_throughput.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_sigaudit(data,figdir,results):
    """What the appropriate statistic does to the stated p values, and where the
    multiplicity adjustment bites."""
    s44=json.load(open(os.path.join(results,'s44_significance_audit.json')))
    rep=s44['repaired']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.9))

    # (a) old p against new p, log-log, with the 0.05 lines
    y=list(range(len(rep)))[::-1]
    for yi,r in zip(y,rep):
        po=max(r['p_old'],1e-12); pn=max(r['p_new'],1e-12)
        ax[0].plot([po,pn],[yi,yi],color='0.55',lw=0.7,zorder=1)
        ax[0].plot([po],[yi],marker='o',ms=3.2,color='0.0',mfc='white',mew=0.8,
                   zorder=2)
        ax[0].plot([pn],[yi],marker='o',ms=3.4,color='0.0',zorder=3)
    ax[0].axvline(0.05,color='0.0',lw=0.6,ls=':')
    ax[0].set_xscale('log')
    ax[0].set_xlim(1e-12,3.0)
    ax[0].set_yticks(list(y))
    short=[r['claim'] for r in rep]
    ax[0].set_yticklabels([t if len(t)<=44 else t[:42]+'...' for t in short],
                          fontsize=5.2)
    ax[0].set_xlabel('two-sided $p$ (log scale)')
    ax[0].set_title('(a) pooled or approximate $p$ (open) against the\n'
                    'statistic the design supports (filled)',fontsize=7.5)
    ax[0].annotate('0.05',xy=(0.055,len(rep)-1.4),fontsize=6.0)
    ax[0].grid(alpha=0.2,lw=0.4,axis='x')

    # (b) families: raw against adjusted rejections
    fams=list(s44['families'].items())
    xs=list(range(len(fams)))
    w=0.36
    ax[1].bar([x-w/2 for x in xs],[v['n_reject_raw'] for _,v in fams],width=w,
              color='0.80',edgecolor='0.0',lw=0.5,label='reject at raw $p<0.05$')
    ax[1].bar([x+w/2 for x in xs],[v['n_reject_holm'] for _,v in fams],width=w,
              color='0.25',edgecolor='0.0',lw=0.5,
              label='reject after Holm in the family')
    for x,(_,v) in zip(xs,fams):
        ax[1].annotate('%d tests'%v['size'],xy=(x,-0.42),ha='center',
                       fontsize=5.8,annotation_clip=False)
    ax[1].set_xticks(xs); ax[1].set_xticklabels([k for k,_ in fams],fontsize=6.5)
    ax[1].set_ylabel('tests rejecting')
    ax[1].set_ylim(0,max(v['n_reject_raw'] for _,v in fams)+1.6)
    ax[1].legend(frameon=False,loc='upper right',fontsize=6.0)
    ax[1].set_title('(b) the declared families, before and after\n'
                    'the multiplicity adjustment',fontsize=7.5)
    ax[1].grid(alpha=0.2,lw=0.4,axis='y')

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_sigaudit.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_seqstop(data,figdir,results):
    """(a) the threshold sweep with the conformal bound, (b) the turn intervals
    scored on the six held-out runs."""
    s45=json.load(open(os.path.join(results,'s45_conformal_stop.json')))
    hdr,rows=readdat(os.path.join(data,'seqstop.dat'))
    bound=s45['conformal_threshold']['threshold']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    for i,m in enumerate((1,2,3)):
        sel=[r for r in rows if int(r[hdr.index('confirm')])==m]
        th=[float(r[hdr.index('threshold')]) for r in sel]
        off=[float(r[hdr.index('mean_offset')]) for r in sel]
        early=[int(r[hdr.index('early')]) for r in sel]
        ax[0].plot(th,off,color=GREY[i],ls=['-','--',':'][i],marker=MK[i],ms=3.0,
                   label='$m=%d$ cycles'%m)
        for x,y,e in zip(th,off,early):
            if e: ax[0].plot([x],[y],marker='x',color=GREY[i],ms=4.5,mew=1.0,ls='none')
    ax[0].axhspan(-2.7,0,color='0.90',lw=0,zorder=0)
    ax[0].axvline(bound,color='0.0',lw=0.7,ls='-.')
    ax[0].axvline(2.0,color='0.0',lw=0.6,ls=':')
    ax[0].axhline(0,color='0.0',lw=0.5)
    ax[0].annotate('conformal bound %.3f'%bound,xy=(bound-0.008,5.5),ha='right',fontsize=6.0)
    ax[0].annotate('rule 2.00',xy=(2.008,5.5),fontsize=6.0)
    ax[0].annotate('fires before the run\'s own minimum',xy=(1.807,-2.5),fontsize=5.8)
    ax[0].set_ylim(-2.7,6.3)
    ax[0].set_xlabel('threshold on $H/P$')
    ax[0].set_ylabel('cycles after the run\'s own minimum')
    ax[0].set_title('(a) where the rule fires, over six runs',fontsize=8)
    ax[0].legend(frameon=False,loc='center left',fontsize=6.2)
    ax[0].grid(alpha=0.2,lw=0.4)

    cal=s45['turn_calibration']
    meth=cal['methods']
    names=['t prediction\ninterval','conformal\n(range of six)','mean $\\pm$ 2 SD',
           'one-sided\nconformal']
    ys=list(range(len(meth)))[::-1]
    for y,m in zip(ys,meth):
        ax[1].plot([m['lo'],m['hi']],[y,y],color='0.0',lw=1.4,solid_capstyle='butt')
        ax[1].plot([m['lo'],m['hi']],[y,y],color='0.0',marker='|',ms=5,ls='none')
        ax[1].annotate('%d/%d'%(m['covered'],m['n_new']),xy=(51.2,y),fontsize=6.2,
                       va='center')
    for c in cal['original']['minima']:
        ax[1].plot([c],[len(meth)-0.45],marker='o',color='0.0',ms=3.0,mfc='white',
                   mew=0.7,ls='none')
    for c in cal['new_runs']['minima']:
        ax[1].plot([c],[len(meth)-0.75],marker='s',color='0.0',ms=3.0,ls='none')
    ax[1].annotate('six original runs',xy=(2,len(meth)-0.42),fontsize=5.8)
    ax[1].annotate('six held-out runs',xy=(2,len(meth)-0.98),fontsize=5.8)
    ax[1].set_yticks(ys); ax[1].set_yticklabels(names,fontsize=6.2)
    ax[1].set_ylim(-0.6,len(meth)-0.1)
    ax[1].set_xlim(0,58)
    ax[1].set_xlabel('cycle of the held-out minimum')
    ax[1].set_title('(b) the turn prediction, scored out of sample',fontsize=8)
    ax[1].grid(alpha=0.2,lw=0.4,axis='x')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_seqstop.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_corpuseff(data,figdir,results):
    """(a) where the corpus sits against where the generator writes, with the
    hit rate; (b) redundancy on five tokenisations, both sides of the split."""
    s46=json.load(open(os.path.join(results,'s46_corpus_determinants.json')))
    bands=s46['size_prior']['bands']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    xs=range(len(bands)); w=0.38
    ax[0].bar([x-w/2 for x in xs],[100*b['corpus_share'] for b in bands],width=w,
              color='0.80',edgecolor='0.0',lw=0.5,label='base corpus')
    ax[0].bar([x+w/2 for x in xs],[100*b['gen_share'] for b in bands],width=w,
              color='0.35',edgecolor='0.0',lw=0.5,label='generated candidates')
    ax[0].set_xticks(list(xs))
    ax[0].set_xticklabels(['%.1f'%b['band'] for b in bands],fontsize=6.2)
    ax[0].set_xlabel('$\\log_{10}$ parameters (half-decade)')
    ax[0].set_ylabel('share of the pool (%)')
    ax[0].legend(frameon=False,loc='upper left',fontsize=6.2)
    ax[0].grid(alpha=0.2,lw=0.4,axis='y')
    ax2=ax[0].twinx()
    ax2.plot(list(xs),[100*b['rate'] for b in bands],color='0.0',ls='-',marker='o',
             ms=3.0,lw=0.9)
    ax2.set_ylabel('candidates in the top 5% (%)',fontsize=7)
    ax2.set_ylim(0,19)
    ax2.tick_params(labelsize=6.5)
    ax2.annotate('top-5% rate (right axis)',xy=(-0.35,13.1),fontsize=6.0)
    ax[0].set_title('(a) where the corpus is, where the generator writes,\n'
                    'and where the good candidates are',fontsize=7.5)

    red=s46['redundancy']['rows']
    labs=['%s %d'%(r['tokenisation'],r['shingle']) for r in red]
    xs=range(len(red)); w=0.26
    ax[1].bar([x-w for x in xs],[r['within_median'] for r in red],width=w,
              color='0.0',edgecolor='0.0',lw=0.4,label='within training')
    ax[1].bar([x for x in xs],[r['dev']['median'] for r in red],width=w,
              color='0.55',edgecolor='0.0',lw=0.4,label='development vs training')
    ax[1].bar([x+w for x in xs],[r['test']['median'] for r in red],width=w,
              color='0.85',edgecolor='0.0',lw=0.4,label='test vs training')
    ax[1].axhline(0.8,color='0.0',lw=0.7,ls=':')
    ax[1].annotate('the screening\'s cap of 0.8',xy=(2.45,0.825),fontsize=6.0)
    ax[1].set_xticks(list(xs)); ax[1].set_xticklabels(labs,fontsize=6.0)
    ax[1].set_xlabel('tokenisation and shingle length')
    ax[1].set_ylabel('median closeness (Jaccard)')
    ax[1].set_ylim(0,1.06)
    ax[1].legend(frameon=False,loc='upper left',fontsize=6.0)
    ax[1].grid(alpha=0.2,lw=0.4,axis='y')
    ax[1].set_title('(b) redundancy, the same metric on both sides',fontsize=7.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_corpuseff.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_alloc(data,figdir,results):
    """(a) depth against breadth, (b) the levers on the bounded curve."""
    s47=json.load(open(os.path.join(results,'s47_allocation.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    be=[r for r in s47['depth_vs_breadth']['breakeven'] if r['scale']=='sigma_e']
    bw=[r for r in s47['depth_vs_breadth']['breakeven'] if r['scale']=='sigma_w']
    for i,(rows,lab) in enumerate(((be,'$\\sigma_e=0.0400$'),(bw,'$\\sigma_w=0.0490$'))):
        xs=[r['T'] for r in rows if r['lam_star'] is not None]
        ys=[r['lam_star'] for r in rows if r['lam_star'] is not None]
        ax[0].plot(xs,ys,color=GREY[i],ls=['-','--'][i],marker=MK[i],ms=3.4,label=lab)
        for r in rows:
            if r['lam_star'] is None:
                ax[0].plot([r['T']],[1.02+0.06*i],marker=MK[i],color=GREY[i],ms=4.0,
                           ls='none')
    ax[0].annotate('two epochs never pay',xy=(28,1.03),fontsize=6.0)
    ax[0].set_xscale('log'); ax[0].set_ylim(0,1.18)
    ax[0].set_xlabel('budget $T$ (one-epoch evaluations)')
    ax[0].set_ylabel('breakeven $\\lambda^{*}$ for two epochs')
    ax[0].set_title('(a) depth against breadth',fontsize=8)
    ax[0].legend(frameon=False,loc='lower left',fontsize=6.4)
    ax[0].grid(alpha=0.2,lw=0.4)

    keys=[('band657','only $10^{6.5}$-$10^{7}$'),('band67','only $10^{6}$-$10^{7}$'),
          ('yield','fine-tuning'),('corpus','corpus-matched sizes')]
    for i,(k,lab) in enumerate(keys):
        xs=[b['n'] for b in s47['per_budget']]
        ys=[b['values_tail'][k] for b in s47['per_budget']]
        ax[1].plot(xs,ys,color=GREY[i%3],ls=['-','--','-.',':'][i],marker=MK[i],
                   ms=3.2,label=lab)
    xs=[b['n'] for b in s47['per_budget']]
    ax[1].plot(xs,[b['stack']['sum'] for b in s47['per_budget']],color='0.0',
               ls=':',lw=0.8,marker='+',ms=4,label='strongest pair, rows added')
    ax[1].plot(xs,[b['stack']['joint'] for b in s47['per_budget']],color='0.0',
               ls='-',lw=1.3,marker='*',ms=5,label='strongest pair, together')
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    ax[1].set_ylim(5e-4, 0.16)
    ax[1].set_xlabel('candidates evaluated')
    ax[1].set_ylabel('best accuracy gained')
    ax[1].set_title('(b) what each lever is worth, and what two are worth\ntogether',
                    fontsize=7.5)
    ax[1].legend(frameon=False,loc='upper right',fontsize=5.6,ncol=1,
                 handlelength=2.0,borderaxespad=0.2)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_alloc.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_breakdown(data,figdir,results):
    """(a) the range of the throughput account, (b) what the shared candidates
    would have to do."""
    s48=json.load(open(os.path.join(results,'s48_yardstick_breakdown.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    lad=s48['account']['ladder']
    ax[0].plot([r['shift_extra'] for r in lad],[r['gain'] for r in lad],color='0.0',
               marker='o',ms=3.2,lw=1.1,label='the extra candidates degraded')
    ax[0].axhline(0,color='0.0',lw=0.6)
    ax[0].axhline(s48['account']['gain'],color='0.0',lw=0.6,ls='--')
    ax[0].axhline(s48['headline']['measured_deepseek'],color='0.35',lw=1.0,ls='-.')
    ax[0].fill_between([0,0.52],[0,0],[s48['account']['gain']]*2,color='0.88',zorder=0)
    ax[0].annotate('the account\'s whole range',xy=(0.16,0.0038),fontsize=6.0)
    ax[0].annotate('+%.4f'%s48['account']['gain'],xy=(0.33,s48['account']['gain']+0.0013),
                   fontsize=6.0)
    ax[0].annotate('DeepSeek, measured (%+.4f)'%s48['headline']['measured_deepseek'],
                   xy=(0.06,s48['headline']['measured_deepseek']+0.0015),fontsize=6.0)
    ax[0].set_xlim(0,0.52); ax[0].set_ylim(-0.031,0.017)
    ax[0].set_xlabel('the extra candidates displaced by')
    ax[0].set_ylabel('predicted gain in best accuracy')
    ax[0].set_title('(a) degrading only the extra candidates',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)

    cur=s48['curve']
    ax[1].plot([r['delta'] for r in cur],[r['gain'] for r in cur],color='0.0',lw=1.2)
    ax[1].axhline(0,color='0.0',lw=0.6)
    for i,r in enumerate(s48['reconciliation']):
        if r['delta'] is None: continue
        ax[1].plot([r['delta']],[r['diff']],marker=MK[i],color='0.0',ms=4.2,
                   mfc='white',mew=0.9,ls='none',
                   label='%s ($\\delta=%.4f$)'%(r['label'].split(',')[0],r['delta']))
        if r.get('delta_lo') is not None:
            ax[1].plot([r['delta_lo'],r['delta_hi']],[r['diff'],r['diff']],color='0.45',
                       lw=0.8)
    ax[1].set_xlabel('displacement $\\delta$ of the whole candidate distribution')
    ax[1].set_ylabel('difference in best accuracy')
    ax[1].set_title('(b) what the shared candidates would have to do',fontsize=8)
    ax[1].legend(frameon=False,loc='upper right',fontsize=5.8)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_breakdown.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_calib(data,figdir,results):
    """(a) coverage of the three intervals over 108 folds, (b) per cell."""
    s49=json.load(open(os.path.join(results,'s49_interval_calibration.json')))
    a=s49['loro_audit']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    keys=[('prediction_interval','95% prediction\ninterval'),
          ('confidence_interval','95% confidence\ninterval for the mean'),
          ('distribution_free','range of the\nother runs')]
    xs=range(len(keys))
    ax[0].bar(list(xs),[100*a[k]['empirical'] for k,_ in keys],width=0.5,
              color=['0.25','0.80','0.55'],edgecolor='0.0',lw=0.6)
    for x,(k,_) in zip(xs,keys):
        lo,hi=a[k]['ci']
        ax[0].plot([x,x],[100*lo,100*hi],color='0.0',lw=1.0)
        ax[0].plot([x-0.14,x+0.14],[100*a[k]['nominal']]*2,color='0.0',lw=1.2,ls='--')
        ax[0].annotate('%d/%d'%(a[k]['covered'],a[k]['n']),xy=(x,100*hi+2.2),
                       ha='center',fontsize=6.2)
    ax[0].set_xlim(-0.6,len(keys)-0.4)
    ax[0].annotate('dashes: the nominal level of each interval',xy=(0.62,5),fontsize=6.0)
    ax[0].set_xticks(list(xs)); ax[0].set_xticklabels([l for _,l in keys],fontsize=6.2)
    ax[0].set_ylabel('folds covered (%)'); ax[0].set_ylim(0,108)
    ax[0].set_title('(a) 108 leave-one-run-out folds',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4,axis='y')

    cells=a['cells']
    labs=['%s %d'%(c['metric'][:4],c['horizon']) for c in cells]
    xs=range(len(cells))
    ax[1].plot(list(xs),[100*c['pi']/c['k'] for c in cells],color='0.0',ls='-',
               marker='o',ms=3.0,label='prediction interval')
    ax[1].plot(list(xs),[100*c['ci']/c['k'] for c in cells],color='0.55',ls='--',
               marker='s',ms=3.0,label='confidence interval')
    ax[1].plot(list(xs),[100*c['df']/c['k'] for c in cells],color='0.35',ls='-.',
               marker='^',ms=3.0,label='range of the others')
    ax[1].axhline(95,color='0.0',lw=0.6,ls=':')
    ax[1].set_xticks(list(xs)); ax[1].set_xticklabels(labs,rotation=90,fontsize=5.6)
    ax[1].set_ylabel('folds covered in the cell (%)'); ax[1].set_ylim(0,112)
    ax[1].set_title('(b) cell by cell (metric, horizon)',fontsize=8)
    ax[1].legend(frameon=False,loc='lower center',fontsize=5.8,ncol=3,columnspacing=0.7)
    ax[1].grid(alpha=0.2,lw=0.4,axis='y')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_calib.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_ledger(data,figdir,results):
    """The four terms of the accounting identity at one operating point, and the
    decay of every term with the sampling budget."""
    s39=json.load(open(os.path.join(results,'s39_sampling_ceiling.json')))
    s47=json.load(open(os.path.join(results,'s47_allocation.json')))
    s51=json.load(open(os.path.join(results,'s51_accounting_ledger.json')))
    led = s51['ledger_run25']; H = led['headroom']
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))

    # ---- (a) the ledger at a 25-cycle run's budget
    labels = ["T2  score resolution",
              "T3  size band $10^{6.5}$-$10^{7}$",
              "T3  size band $10^{6}$-$10^{7}$",
              "T1  fine-tuning (throughput)",
              "T3  corpus size prior"]
    lo = [led['T2_resolution_lo'], led['T3_best_single'], 0.006001518372415582,
          led['T1_throughput'], led['T3_free_lever']]
    hi = [led['T2_resolution_hi'], None, None, None, None]
    y = list(range(len(labels)))[::-1]
    shade = ['0.25', '0.45', '0.6', '0.0', '0.78']
    CLIP = 0.034
    for i, (v, yy, c) in enumerate(zip(lo, y, shade)):
        w = min(v, CLIP)
        ax[0].barh(yy, w, height=0.6, color=c, edgecolor='0.1', lw=0.4)
        if v > CLIP:
            ax[0].annotate('', xy=(CLIP*1.055, yy), xytext=(CLIP*0.995, yy),
                           arrowprops=dict(arrowstyle='-|>', lw=0.8, color='0.1'))
            ax[0].text(CLIP*0.90, yy, '%.3f to %.3f' % (v, hi[i]), ha='right', va='center',
                       fontsize=6.5, color='white')
        else:
            ax[0].text(w + 0.0008, yy, '%+.4f' % v, va='center', fontsize=6.5)
    ax[0].axvline(H, color='0.0', lw=0.9, ls='--')
    ax[0].axvspan(H, CLIP*1.1, color='0.9', zorder=0)
    ax[0].text((H+CLIP*1.1)/2, 2.0, 'beyond the endpoint',
               fontsize=6.2, rotation=90, ha='center', va='center', color='0.3')
    ax[0].set_yticks(y); ax[0].set_yticklabels(labels, fontsize=6.8)
    ax[0].set_xlim(0, CLIP*1.1); ax[0].set_ylim(-0.75, len(labels)-0.4)
    ax[0].set_xlabel('best one-epoch accuracy bought, at 625 candidates')
    ax[0].set_title('(a) the ledger of one 25-cycle run', fontsize=8)
    ax[0].grid(axis='x', alpha=0.2, lw=0.4)

    # ---- (b) every term against the budget
    pb = s47['per_budget']
    n = [r['n'] for r in pb]
    keys = [('band657', 'T3 band $10^{6.5}$-$10^{7}$', '0.45', '-'),
            ('band67',  'T3 band $10^{6}$-$10^{7}$',    '0.6',  '-'),
            ('yield',   'T1 fine-tuning',               '0.0',  '-'),
            ('corpus',  'T3 corpus size prior',         '0.78', '-')]
    for k, lab, c, ls in keys:
        v = [r['values_tail'][k] for r in pb]
        ax[1].plot(n, v, color=c, ls=ls, marker='o', ms=2.6)
        ax[1].annotate(lab, xy=(n[-1]*1.15, v[-1]), fontsize=6.2, va='center', color='0.0')
    hr = s39['headroom']['curve']
    hn=[r['n'] for r in hr]; hv=[r['remaining'] for r in hr]
    ax[1].plot(hn, hv, color='0.0', lw=1.1, ls='--')
    ax[1].annotate('headroom', xy=(hn[-1]*1.15, hv[-1]), fontsize=6.2, va='center')
    ax[1].axhspan(led['T2_resolution_lo'], led['T2_resolution_hi'], color='0.85', zorder=0)
    ax[1].text(22, led['T2_resolution_hi']*1.12, 'T2  score resolution over a run (0.072 to 0.084)', fontsize=6.3)
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    ax[1].set_xlabel('candidates evaluated'); ax[1].set_ylabel('accuracy')
    ax[1].set_xlim(18, 7e4); ax[1].set_ylim(5e-4, 0.3)
    ax[1].set_title('(b) every term decays with the budget; the order does not', fontsize=8)
    ax[1].grid(alpha=0.2, lw=0.4)

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir, 'fig_ledger.pdf'), bbox_inches='tight')
    plt.close(fig)


def fig_scope(data,figdir,results):
    """What the design replicates, and what a testbed must admit.

    (a) the independent unit of every stated test, with the number of units the
    design supplies for it; (b) the axes the design varies along, on a log
    scale, against the one axis it does not."""
    s52=json.load(open(os.path.join(results,'s52_identifiability.json')))
    s53=json.load(open(os.path.join(results,'s53_replication_units.json')))
    inv=s53['inventory']; lad=s53['ladder']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))

    y=range(len(inv))
    ax[0].barh(list(y),[i['n_tests'] for i in inv],color='0.45',edgecolor='0.0',
               height=0.62,lw=0.6)
    for k,i in enumerate(inv):
        ax[0].annotate('%d test%s of %s unit%s'%(i['n_tests'],'' if i['n_tests']==1 else 's',
                       str(i['n_units']),'' if i['n_units']==1 else 's'),
                       xy=(i['n_tests']+0.5,k),va='center',fontsize=6.2)
    ax[0].set_yticks(list(y)); ax[0].set_yticklabels([i['unit'] for i in inv],fontsize=6.8)
    ax[0].invert_yaxis(); ax[0].set_xlim(0,max(i['n_tests'] for i in inv)*1.75)
    ax[0].set_xlabel('stated tests with this unit of independence')
    ax[0].set_title('(a) the unit of every stated test (%d tests, %d take the task)'
                    %(s53['headline']['n_tests'],
                      s53['headline']['n_tests_with_task_unit']),fontsize=7.4)
    ax[0].grid(axis='x',alpha=0.2,lw=0.4)

    axes=[a['axis'] for a in lad]+['tasks']
    vals=[a['n'] for a in lad]+[1]
    cols=['0.45']*len(lad)+['1.0']
    yy=range(len(axes))
    ax[1].barh(list(yy),vals,color=cols,edgecolor='0.0',height=0.62,lw=0.6)
    for k,v in enumerate(vals):
        ax[1].annotate(str(v),xy=(v*1.25,k),va='center',fontsize=6.2)
    ax[1].set_xscale('log'); ax[1].set_xlim(0.8,1.2e4)
    ax[1].set_yticks(list(yy))
    ax[1].set_yticklabels([a if len(a)<38 else a[:36]+'.' for a in axes],fontsize=6.3)
    ax[1].invert_yaxis()
    ax[1].set_xlabel('units on this axis (log scale)')
    ax[1].set_title('(b) the axes the design varies along, and the one it does not',
                    fontsize=7.4)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    ar=s52['at_risk']
    ax[1].annotate('%d of %d conditions for identifiability met (s52);\nthe row a convenient '
                   'testbed would lose is worth\n%.0f%% to %.0f%% of the headroom'
                   %(s52['summary']['n_met'],s52['summary']['n_conditions'],
                     100*ar['share_of_headroom_lo'],100*ar['share_of_headroom_hi']),
                   xy=(9.0,-0.30),fontsize=6.0,va='top',ha='left')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_scope.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_currency(data,figdir,results):
    """The shortfall against the score's error scale, and the two accounts."""
    s59=json.load(open(os.path.join(results,'s59_ledger_currency.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    cur=s59['sigma_curve']
    ident=s59['identified_range']
    head=s59['comparison']['headroom_run25']
    sig=[r['sigma'] for r in cur]; lam=[r['lambda_625'] for r in cur]
    smax=ident['sigma_max_identified'] or max(sig)
    ax[0].axvspan(0,smax,color='0.90',zorder=0)
    ax[0].plot(sig,lam,color='0.0',lw=1.0,marker='.',ms=3)
    ax[0].axhline(head,color='0.0',lw=0.7,ls='--')
    ax[0].annotate('headroom %.4f'%head,xy=(0.001,head*1.06),fontsize=6.0)
    ax[0].annotate('the fit still\ndescribes the pool',xy=(smax*0.46,max(lam)*1.14),
                   fontsize=6.0,ha='center',va='top')
    sh={r['sigma_name']:r for r in s59['shortfall'] if r['m']==625}
    for nm,lab,mk in (('sigma_e','$\\sigma_e$','o'),('sigma_w','$\\sigma_w$','s')):
        r=sh[nm]
        ax[0].plot([r['sigma']],[r['lambda']],marker=mk,ms=5.5,mfc='0.0',mec='0.0',
                   ls='none',zorder=5)
        ax[0].plot([r['sigma']],[r['lambda_nonparametric']],marker=mk,ms=6.5,
                   mfc='white',mec='0.0',mew=1.0,ls='none',zorder=6)
        ax[0].annotate(lab,xy=(r['sigma'],min(r['lambda'],r['lambda_nonparametric'])-0.0016),
                       fontsize=7.0,ha='center',va='top')
    ax[0].plot([],[],marker='o',ms=4,color='0.0',ls='none',label='mixture route')
    ax[0].plot([],[],marker='o',ms=4,mfc='white',mec='0.0',ls='none',label='non-parametric')
    ax[0].legend(loc='upper right',frameon=False,handletextpad=0.4)
    ax[0].set_xlim(0,max(sig)*1.02); ax[0].set_ylim(0,max(max(lam),head)*1.28)
    ax[0].set_xlabel("the score's error scale $\\sigma$")
    ax[0].set_ylabel('$\\Lambda$ at 625 candidates')
    ax[0].set_title('(a) the shortfall against the noise it comes from',fontsize=7.4)
    ax[0].grid(alpha=0.2,lw=0.4)

    ms=[13,25,625,1250]
    rows={(r['sigma_name'],r['m']):r for r in s59['shortfall']}
    xx=list(range(len(ms)))
    orac=[rows[('sigma_e',m)]['oracle_merit'] for m in ms]
    deliv=[rows[('sigma_e',m)]['delivered_merit'] for m in ms]
    rep=[rows[('sigma_e',m)]['oracle_merit']+rows[('sigma_e',m)]['dispersion_term'] for m in ms]
    ax[1].plot(xx,rep,marker='^',ms=4.5,color='0.0',ls='-',label='the maximum it reports')
    ax[1].plot(xx,orac,marker='o',ms=4.5,color='0.35',ls='--',label='an oracle selector')
    ax[1].plot(xx,deliv,marker='s',ms=4.5,color='0.0',ls=':',label='the merit it delivers')
    for k,m in enumerate(ms):
        ax[1].annotate('',xy=(k,orac[k]),xytext=(k,deliv[k]),
                       arrowprops=dict(arrowstyle='<->',lw=0.6,color='0.0'))
    ax[1].annotate('$\\Lambda$',xy=(len(ms)-1+0.07,0.5*(orac[-1]+deliv[-1])),fontsize=8.5)
    ax[1].set_xticks(xx); ax[1].set_xticklabels([str(m) for m in ms])
    ax[1].set_xlim(-0.35,len(ms)-0.4)
    ax[1].set_xlabel('candidates scored (not to scale)')
    ax[1].set_ylabel('one-epoch accuracy')
    ax[1].set_title('(b) the two accounts a single number conflates',fontsize=7.4)
    ax[1].legend(loc='upper left',frameon=False,handletextpad=0.4)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_currency.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_recovery(data,figdir,results):
    """The instruments against a truth known by construction."""
    s60=json.load(open(os.path.join(results,'s60_instrument_recovery.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    items=[]
    be=min((r for r in s60['endpoint'] if r['moment_rel_bias'] is not None),
           key=lambda r:abs(r['moment_rel_bias']))
    items.append(('upper endpoint\n(s39, GPD moment)',be['moment_rel_bias']))
    items.append(('best-of-$n$ conversion\n(s42)',s60['throughput']['rel_error']))
    items.append(('record count\n(s5)',s60['records']['rel_error']))
    for r in s60['shortfall']:
        items.append(('shortfall, $\\sigma=%.02f$\n(s59)'%r['sigma'],r['rel_error']))
    yy=list(range(len(items)))
    vals=[100*v for _,v in items]
    ax[0].barh(yy,vals,color='0.55',edgecolor='0.0',height=0.6,lw=0.6)
    ax[0].axvline(0,color='0.0',lw=0.8)
    for k,v in enumerate(vals):
        ax[0].annotate('%+.1f%%'%v,xy=(v+(1.2 if v>=0 else -1.2),k),va='center',
                       ha='left' if v>=0 else 'right',fontsize=6.2)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([n for n,_ in items],fontsize=5.8)
    ax[0].invert_yaxis()
    lim=max(12.0,1.5*max(abs(v) for v in vals))
    ax[0].set_xlim(-lim,lim)
    ax[0].set_xlabel('error against the known truth (%)')
    ax[0].set_title('(a) recovery under (A1)--(A3)',fontsize=7.4)
    ax[0].grid(axis='x',alpha=0.2,lw=0.4)

    rk=s60['repeat_key']
    t=[r['tau_over_sigma'] for r in rk]
    obs=[r['ratio'] for r in rk]
    pred=[r['predicted_ratio'] for r in rk]
    ax[1].plot(t,pred,color='0.0',lw=1.0,ls='--',
               label='$\\sqrt{1+(\\tau/\\sigma)^2}$')
    ax[1].plot(t,obs,marker='o',ms=4.5,color='0.0',ls='none',label='measured')
    ax[1].axhline(1.0,color='0.0',lw=0.6,ls=':')
    ax[1].set_xlabel('$\\tau/\\sigma$: merit spread within a repeat key')
    ax[1].set_ylabel('$\\hat\\sigma/\\sigma$')
    ax[1].set_title('(b) what a repeat key that is not a replicate key costs',fontsize=7.4)
    ax[1].legend(loc='upper left',frameon=False)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_recovery.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_novelty(data,figdir,results):
    s54=json.load(open(os.path.join(results,'s54_novelty_ledger.json')))
    fig,ax=plt.subplots(1,1,figsize=(4.2,2.5))
    ax=[ax]

    pr=s54['predictions']
    ids=[p['id'] for p in pr]; disc=[p['discrepancy'] for p in pr]
    yy=list(range(len(pr)))
    ax[0].barh(yy,disc,color='0.55',edgecolor='0.0',height=0.56,lw=0.6)
    for k,p in enumerate(pr):
        ax[0].annotate('%.3f'%p['discrepancy'],xy=(p['discrepancy']*1.35,k),va='center',fontsize=6.2)
        if p['alternative'] is not None:
            ax[0].plot([p['alternative']],[k],marker='o',ms=4.5,mfc='white',mec='0.0',mew=0.8,ls='none')
            ax[0].annotate('log fit %.2f'%p['alternative'],xy=(p['alternative']*1.18,k+0.33),fontsize=6.0)
    ax[0].axvline(1.0,color='0.0',lw=0.6,ls=':')
    ax[0].annotate('one unit of the\npredicted quantity',xy=(1.15,len(pr)-1.02),fontsize=6.0,va='center')
    ax[0].set_xscale('log'); ax[0].set_xlim(5e-4,14.0)
    ax[0].set_yticks(yy); ax[0].set_yticklabels(ids,fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlabel('discrepancy, on the scale of the quantity predicted (log)')
    ax[0].set_title('the five predictions, tested before any price is used',fontsize=7.4)
    ax[0].grid(axis='x',alpha=0.2,lw=0.4)

    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_novelty.pdf'),bbox_inches='tight')
    plt.close(fig)


def run(data,figdir,results):
    fig_htraj(data,figdir,results); fig_errors(data,figdir)
    fig_records(data,figdir,results); fig_budget(data,figdir,results)
    fig_arminv(data,figdir,results); fig_yieldhump(data,figdir,results)
    fig_sizeproxy(data,figdir,results)
    fig_sizeacc(data,figdir,results); fig_collapse(data,figdir,results)
    fig_scoreres(data,figdir,results)
    fig_singlerun(data,figdir,results); fig_noisepred(data,figdir,results)
    fig_errbudget(data,figdir,results); fig_funnel(data,figdir,results)
    fig_sizebudget(data,figdir,results); fig_synchrony(data,figdir,results)
    fig_ceiling(data,figdir,results); fig_stoproc(data,figdir,results)
    fig_throughput(data,figdir,results); fig_sigaudit(data,figdir,results)
    fig_seqstop(data,figdir,results); fig_corpuseff(data,figdir,results)
    fig_alloc(data,figdir,results); fig_breakdown(data,figdir,results)
    fig_calib(data,figdir,results); fig_ledger(data,figdir,results)
    fig_scope(data,figdir,results); fig_novelty(data,figdir,results)
    fig_currency(data,figdir,results); fig_recovery(data,figdir,results)
    run_new(data,figdir,results)
    run_newer(data,figdir,results)
    run_newest(data,figdir,results)
    print('wrote fig_htraj.pdf, fig_errors.pdf, fig_records.pdf, fig_budget.pdf,',
          'fig_arminv.pdf, fig_yieldhump.pdf, fig_sizeproxy.pdf, fig_sizeacc.pdf,',
          'fig_collapse.pdf, fig_scoreres.pdf, fig_singlerun.pdf, fig_noisepred.pdf,',
          'fig_errbudget.pdf, fig_funnel.pdf, fig_sizebudget.pdf, fig_synchrony.pdf,',
          'fig_ceiling.pdf, fig_stoproc.pdf, fig_throughput.pdf,',
          'fig_sigaudit.pdf, fig_seqstop.pdf, fig_corpuseff.pdf, fig_alloc.pdf,',
          'fig_breakdown.pdf, fig_calib.pdf, fig_ledger.pdf, fig_scope.pdf,',
          'fig_novelty.pdf, fig_currency.pdf, fig_recovery.pdf to',figdir)



# =========================================================================== #
# Figures of the architecture-count route to Term 4, the effective budget,    #
# the turn's covariate, the ordering-noise curve and the out-of-sample size   #
# band.  Same greyscale discipline as above.                                  #
# =========================================================================== #
def fig_richness(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'richness.dat'))
    iC=hdr.index('candidates'); iD=hdr.index('distinct')
    iG=hdr.index('e_max_generous'); iS=hdr.index('e_max_strict')
    iN=hdr.index('e_max_nominal')
    cand=[float(r[iC]) for r in rows]; dist=[float(r[iD]) for r in rows]
    gen_=[float(r[iG]) for r in rows]; str_=[float(r[iS]) for r in rows]
    nom=[float(r[iN]) for r in rows]
    s62=json.load(open(os.path.join(results,'s62_pool_richness.json')))
    R=s62['richness']; H=s62['headline']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    ax[0].plot(cand,dist,color='0.0',marker='o',ms=3.2,label='distinct architectures')
    ax[0].axhline(R['chao1'],color='0.0',lw=0.7,ls='--')
    ax[0].fill_between([cand[0]*0.5,cand[-1]*2],[R['chao1_lo']]*2,[R['chao1_hi']]*2,
                       color='0.85',zorder=0)
    ax[0].annotate('all the generator reaches\n(%.0f, 95%% %.0f-%.0f)'
                   %(R['chao1'],R['chao1_lo'],R['chao1_hi']),
                   xy=(cand[-1]*0.055,R['chao1']*1.055),fontsize=6.2)
    for b,lab in ((625,'25-cycle run'),(1250,'50-cycle run')):
        ax[0].axvline(b,color='0.55',lw=0.5,ls=':')
        ax[0].annotate(lab,xy=(b*1.06,620),rotation=90,fontsize=6.0,color='0.3',
                       va='bottom')
    ax[0].set_xscale('log'); ax[0].set_xlim(cand[0]*0.8,cand[-1]*1.3)
    ax[0].set_xlabel('candidates generated (log)')
    ax[0].set_ylabel('distinct parameter counts')
    ax[0].set_title('(a) the generator runs out of architectures',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='lower right')

    ax[1].plot(cand,gen_,color='0.0',marker='o',ms=3.2,
               label='reachable set, generous')
    ax[1].plot(cand,str_,color='0.6',marker='s',ms=3.0,ls='--',
               label='reachable set, strict')
    ax[1].plot(cand,nom,color='0.0',lw=0.8,ls='-.',label='nominal curve')
    ax[1].axhline(H['gpd_endpoint'],color='0.0',lw=0.9,ls=':')
    ax[1].annotate('tail fit endpoint %.4f'%H['gpd_endpoint'],
                   xy=(cand[0]*1.12,H['gpd_endpoint']-0.0036),fontsize=6.2)
    ax[1].axhline(H['reachable_ceiling_generous'],color='0.0',lw=0.6)
    ax[1].annotate('reachable ceiling %.4f'%H['reachable_ceiling_generous'],
                   xy=(cand[0]*1.12,H['reachable_ceiling_generous']+0.0012),fontsize=6.2)
    # the operating point every headroom in the article is measured above,
    # which is the tail-extended curve's value at 625 and not this pool's own
    # order statistic there, so the arrow and its label are the same quantity
    e25=H.get('operating_point_at_run25',s62['nominal_curve']['625'])
    ax[1].plot([625],[e25],marker='*',ms=8,color='0.0',ls='none')
    ax[1].annotate('25-cycle run\n%.4f'%e25,xy=(640,e25-0.0062),fontsize=6.2)
    ax[1].annotate('',xy=(3.1e4,H['reachable_ceiling_generous']),
                   xytext=(3.1e4,e25),
                   arrowprops=dict(arrowstyle='<->',lw=0.7,color='0.0'))
    ax[1].annotate('%+.4f left\nto sampling'%H['headroom_to_reachable_at_run25'],
                   xy=(3.5e4,0.5*(e25+H['reachable_ceiling_generous'])),
                   fontsize=6.2,va='center')
    ax[1].set_xscale('log'); ax[1].set_xlim(500,6e5)
    ax[1].set_ylim(H['reachable_ceiling_strict']-0.003,H['gpd_endpoint']+0.004)
    ax[1].set_xlabel('candidates generated (log)')
    ax[1].set_ylabel('expected best one-epoch accuracy')
    ax[1].set_title('(b) two ceilings, counted and extrapolated',fontsize=8)
    ax[1].grid(alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='lower right',fontsize=6.0)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_richness.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_effbudget(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'effbudget.dat'))
    iN=hdr.index('nominal'); iE=hdr.index('effective'); iR=hdr.index('ratio')
    iC=hdr.index('cost')
    nom=[float(r[iN]) for r in rows]; eff=[float(r[iE]) for r in rows]
    rat=[float(r[iR]) for r in rows]; cost=[float(r[iC]) for r in rows]
    h2,rows2=readdat(os.path.join(data,'ledger5.dat'))
    s63=json.load(open(os.path.join(results,'s63_effective_budget.json')))
    H=s63['headline']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    ax[0].plot(nom,rat,color='0.0',marker='o',ms=3.2)
    ax[0].set_xscale('log'); ax[0].set_ylim(0,1.0)
    for b,lab in ((25,'a cycle'),(625,'25-cycle run'),(1250,'50-cycle run')):
        ax[0].axvline(b,color='0.55',lw=0.5,ls=':')
        ax[0].annotate(lab,xy=(b*1.07,0.52),rotation=90,fontsize=6.0,color='0.3',
                       va='bottom')
    ax[0].set_xlabel('candidates generated (log)')
    ax[0].set_ylabel('distinct architectures per candidate')
    ax[0].set_title('(a) what a nominal budget buys',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    axb=ax[0].twinx()
    axb.plot(nom,[-c for c in cost],color='0.55',marker='s',ms=3.0,ls='--')
    axb.set_ylabel('accuracy lost to repeats',fontsize=7,color='0.35')
    axb.tick_params(axis='y',labelsize=6.5,colors='0.35')

    labs,nomv,effv=[],[],[]
    nice={'T0_dedup':'removing the repeats','T1_throughput':'T1 fine-tuning',
          'T3_corpus':'T3 corpus size match','T3_band67':'T3 band $10^{6}$-$10^{7}$',
          'T3_band657':'T3 band $10^{6.5}$-$10^{7}$'}
    for r in rows2:
        labs.append(nice.get(r[0],r[0])); nomv.append(float(r[1])); effv.append(float(r[2]))
    order=sorted(range(len(labs)),key=lambda i:effv[i])
    yy=list(range(len(order)))
    ax[1].barh([y+0.18 for y in yy],[nomv[i] for i in order],height=0.34,
               color='0.78',edgecolor='0.0',lw=0.5,label='nominal budget')
    ax[1].barh([y-0.18 for y in yy],[effv[i] for i in order],height=0.34,
               color='0.25',edgecolor='0.0',lw=0.5,label='effective budget')
    ax[1].set_yticks(yy); ax[1].set_yticklabels([labs[i] for i in order],fontsize=6.6)
    ax[1].set_xlabel('accuracy at a 25-cycle run')
    ax[1].set_title('(b) the ledger with a row for the repeats',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='lower right',fontsize=6.2)
    ax[1].set_xlim(0,max(nomv)*1.32)
    ax[1].annotate('every row keeps %.2f-%.2f\nof its nominal worth'
                   %(H['retained_min'],H['retained_max']),
                   xy=(0.56,0.46),xycoords='axes fraction',fontsize=6.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_effbudget.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_turncov(data,figdir,results):
    s64=json.load(open(os.path.join(results,'s64_turn_covariate.json')))
    O=s64['original']; M=s64['monitored']; P=s64['prospective']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    gens=O['generators']; tb=O['turns_by_generator']
    for i,g in enumerate(gens):
        vs=tb[g]
        ax[0].plot(vs,[i]*len(vs),marker=MK[i],ms=5,mfc='white',mew=0.9,
                   color=GREY[i],ls='none')
        m=sum(vs)/len(vs)
        ax[0].plot([m],[i],marker='|',ms=12,color=GREY[i])
    arms=M['arms']; ta=M['turns_by_arm']
    for j,a in enumerate(arms):
        vs=ta[a]
        ax[0].plot(vs,[len(gens)+j]*len(vs),marker='x',ms=4.6,color='0.35',ls='none')
        m=sum(vs)/len(vs)
        ax[0].plot([m],[len(gens)+j],marker='|',ms=12,color='0.35')
    ax[0].set_yticks(list(range(len(gens)+len(arms))))
    ax[0].set_yticklabels(gens+['%s arm'%a for a in arms],fontsize=7)
    ax[0].set_ylim(len(gens)+len(arms)-0.4,-1.15)
    ax[0].set_xlabel('cycle of the held-out minimum')
    ax[0].set_title('(a) the turn, grouped by generator and by arm',fontsize=8)
    ax[0].grid(axis='x',alpha=0.2,lw=0.4)
    ax[0].annotate('generator takes %.1f%% of the spread\n(within-group SD %.1f cycle, '
                   'marginal %.1f)'%(100*O['variance_components']['eta2'],
                                     O['variance_components']['sd_within'],
                                     O['variance_components']['sd_marginal']),
                   xy=(0.02,0.86),xycoords='axes fraction',fontsize=6.0)

    pi=O['prediction_interval']
    names=['within a known\ngenerator','marginal, generator\nunknown']
    widths=[pi['within_width'],pi['marginal_width']]
    ax[1].barh([0,1],widths,height=0.42,color=['0.25','0.78'],edgecolor='0.0',lw=0.5)
    ax[1].axvline(pi['target_width'],color='0.0',lw=0.8,ls=':')
    ax[1].annotate('target of Appendix C\n(%.0f cycles)'%pi['target_width'],
                   xy=(pi['target_width']+1.2,1.38),fontsize=6.2)
    for y,w in zip([0,1],widths):
        ax[1].annotate('%.1f'%w,xy=(w+0.8,y),va='center',fontsize=7)
    ax[1].set_yticks([0,1]); ax[1].set_yticklabels(names,fontsize=6.8)
    ax[1].set_xlim(0,max(widths)*1.22)
    ax[1].set_xlabel('width of the 95% prediction interval (cycles)')
    ax[1].set_title('(b) the interval Appendix C could not buy with runs',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    gl=P['generator_level']
    ax[1].annotate('exact permutation $p$ = %.4f,\nthe design\'s floor; the cycle-%d '
                   'log-slope\norders all three ($\\rho$ = %+.2f)'
                   %(O['permutation']['p'],s64['early_cycles'],gl['rho']),
                   xy=(0.27,0.12),xycoords='axes fraction',fontsize=6.0)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_turncov.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_ordnoise(data,figdir,results):
    s67=json.load(open(os.path.join(results,'s67_ordering_noise.json')))
    F=s67['fit']; T=s67['triangulation']; R=s67['resolution']
    bins=s67['binned_against_curve']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    xs=[i*0.001 for i in range(1,131)]
    import math as _m
    phi=lambda z:0.5*(1+_m.erf(z/_m.sqrt(2)))
    ax[0].plot(xs,[phi(x/F['s']) for x in xs],color='0.0',lw=1.0,
               label='$\\Phi(d/s)$, $s$ = %.4f'%F['s'])
    ax[0].fill_between(xs,[phi(x/F['ci_hi']) for x in xs],
                       [phi(x/F['ci_lo']) for x in xs],color='0.86',zorder=0,
                       label='profile 95%%: %.4f-%.4f'%(F['ci_lo'],F['ci_hi']))
    for b in bins:
        mid=b['mean_gap']
        ax[0].plot([mid],[b['rate']],marker='o',ms=3.6,color='0.0',ls='none')
        ax[0].plot([mid,mid],[b['rate_lo'],b['rate_hi']],color='0.0',lw=0.7)
    ax[0].axhline(0.5,color='0.6',lw=0.5,ls=':')
    for t,st in ((0.75,'--'),(0.90,'-.')):
        g=R['gap'][str(t)]
        ax[0].plot([g,g],[0.45,t],color='0.45',lw=0.6,ls=st)
        ax[0].annotate('%.0f%% at %.3f'%(100*t,g),xy=(g+0.002,0.435),fontsize=6.0,
                       rotation=90,va='bottom')
    ax[0].set_xlabel('one-epoch score gap $d$')
    ax[0].set_ylabel('share of pairs full training orders alike')
    ax[0].set_ylim(0.42,1.02)
    ax[0].set_title('(a) the resolution of the selection score',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='upper left',fontsize=6.0)

    nice={'pair_magnitudes_s30':'sizes of the 169\npairs\' disagreements',
          'within_repeat_key_s23':'spread within a\nrepeat key, 2,418',
          'pair_orderings_s67':'directions of the\npairs\' disagreements'}
    keys=[k for k in ('pair_magnitudes_s30','within_repeat_key_s23','pair_orderings_s67')
          if T['routes'].get(k)==T['routes'].get(k)]
    yy=list(range(len(keys)))
    ax[1].barh(yy,[T['routes'][k] for k in keys],height=0.42,color='0.35',
               edgecolor='0.0',lw=0.5)
    k=keys.index('pair_orderings_s67')
    ax[1].plot([F['ci_lo'],F['ci_hi']],[k,k],color='0.0',lw=0.9)
    ax[1].plot([F['ci_lo'],F['ci_hi']],[k,k],marker='|',ms=6,color='0.0',ls='none')
    for i,kk in enumerate(keys):
        ax[1].annotate('%.4f'%T['routes'][kk],xy=(T['routes'][kk]+0.0016,i),
                       va='center',fontsize=6.6)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([nice[k] for k in keys],fontsize=6.4)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0,max(F['ci_hi'],max(T['routes'][k] for k in keys))*1.18)
    ax[1].set_xlabel('fitted error scale of the score')
    ax[1].set_title('(b) three routes, no fitted quantity in common',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    ax[1].set_ylim(len(keys)-0.35,-0.95)
    ax[1].annotate('spanned by a factor of %.2f; the ordering route\'s\ninterval holds '
                   'both of the others'%T['span_factor'],
                   xy=(0.26,0.86),xycoords='axes fraction',fontsize=6.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_ordnoise.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_oosband(data,figdir,results):
    s66=json.load(open(os.path.join(results,'s66_band_crossfit.json')))
    s68=json.load(open(os.path.join(results,'s68_pool_alignment.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    rows=[r for r in s66['bands'] if r['quantile']==0.95]
    labs={'1e6-1e7':'$10^{6}$-$10^{7}$','1e6.5-1e7':'$10^{6.5}$-$10^{7}$',
          '1e6-1e6.5':'$10^{6}$-$10^{6.5}$','1e5.5-1e6':'$10^{5.5}$-$10^{6}$'}
    rows=sorted(rows,key=lambda r:r['out_of_sample_median'])
    yy=list(range(len(rows)))
    for y,r in zip(yy,rows):
        ax[0].plot([r['out_of_sample_lo'],r['out_of_sample_hi']],[y,y],color='0.0',lw=0.9)
        ax[0].plot([r['out_of_sample_lo'],r['out_of_sample_hi']],[y,y],marker='|',
                   ms=6,color='0.0',ls='none')
        ax[0].plot([r['out_of_sample_median']],[y],marker='o',ms=4.2,color='0.0',ls='none')
        ax[0].plot([r['in_sample_multiplier']],[y],marker='D',ms=3.6,color='0.0',
                   mfc='white',mew=0.8,ls='none')
    ax[0].axvline(1.0,color='0.0',lw=0.7,ls=':')
    ax[0].annotate('no lever',xy=(1.04,len(rows)-0.45),fontsize=6.2,rotation=90)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([labs[r['band']] for r in rows],fontsize=7)
    ax[0].set_xlabel('sampling multiplier (open: in sample; filled: held out)')
    ax[0].set_title('(a) the size band, priced out of sample',fontsize=8)
    ax[0].grid(axis='x',alpha=0.2,lw=0.4)

    cells=s68['stratified']['cells']
    xs=[0.5*(c['lo']+c['hi']) for c in cells]
    ds=[c['diff'] for c in cells]
    ns=[c['n_gen'] for c in cells]
    ax[1].axhline(0.0,color='0.0',lw=0.7,ls=':')
    for x,d,n in zip(xs,ds,ns):
        ax[1].plot([x],[d],marker='o',ms=2.4+0.5*math.sqrt(n),color='0.0',
                   mfc='0.6' if d<0 else 'white',mew=0.8,ls='none')
    H=s68['headline']; sp=s68['stratified']['halves']['split_at']
    ax[1].axvline(sp,color='0.55',lw=0.6,ls='--')
    ax[1].plot([min(xs)-0.02,sp],[H['lower_half_pooled']]*2,color='0.0',lw=1.1)
    ax[1].plot([sp,max(xs)+0.02],[H['upper_half_pooled']]*2,color='0.0',lw=1.1)
    ax[1].annotate('below $10^{%.1f}$: %+.4f\n[%+.4f, %+.4f]'
                   %(sp,H['lower_half_pooled'],H['lower_half_lo'],H['lower_half_hi']),
                   xy=(0.03,0.56),xycoords='axes fraction',fontsize=6.0)
    ax[1].annotate('above: %+.4f\n[%+.4f, %+.4f]'
                   %(H['upper_half_pooled'],H['upper_half_lo'],H['upper_half_hi']),
                   xy=(0.56,0.30),xycoords='axes fraction',fontsize=6.0)
    ax[1].set_xlabel('$\\log_{10}$ parameter count (matched strata of 0.1 dex)')
    ax[1].set_ylabel('generated median minus corpus median')
    ax[1].set_title('(b) the two pools at a matched size',fontsize=8)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_oosband.pdf'),bbox_inches='tight')
    plt.close(fig)


def run_new(data,figdir,results):
    fig_richness(data,figdir,results); fig_effbudget(data,figdir,results)
    fig_turncov(data,figdir,results); fig_ordnoise(data,figdir,results)
    fig_oosband(data,figdir,results)
    print('wrote fig_richness.pdf, fig_effbudget.pdf, fig_turncov.pdf,',
          'fig_ordnoise.pdf, fig_oosband.pdf to',figdir)


# =========================================================================== #
# Figures of the second pool, the shortfall's calibration and the band's      #
# resolution.  Same greyscale discipline as above.                            #
# =========================================================================== #
def fig_secondpool(data,figdir,results):
    hdr,rows=readdat(os.path.join(data,'redundancy.dat'))
    iC=hdr.index('candidates')
    iG=hdr.index('gen_distinct'); iR=hdr.index('cor_distinct')
    cand=[float(r[iC]) for r in rows]
    gdist=[float(r[iG]) for r in rows]; cdist=[float(r[iR]) for r in rows]
    s69=json.load(open(os.path.join(results,'s69_second_pool.json')))
    G=s69['pools']['generated']; C=s69['pools']['corpus']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    ax[0].plot(cand,cdist,color='0.0',marker='s',ms=3.2,ls='--',
               label='corpus pool (evolutionary search)')
    ax[0].plot(cand,gdist,color='0.0',marker='o',ms=3.2,
               label='generated pool (language model)')
    for d,ls in ((C,'--'),(G,'-')):
        ax[0].axhline(d['chao1'],color='0.55',lw=0.6,ls=ls)
    ax[0].annotate('%.0f reachable'%C['chao1'],
                   xy=(cand[0]*1.1,C['chao1']*1.06),fontsize=6.2)
    ax[0].annotate('%.0f reachable'%G['chao1'],
                   xy=(cand[0]*1.1,G['chao1']*1.07),fontsize=6.2)
    ax[0].plot(cand,cand,color='0.78',lw=0.7,ls=':',label='one per candidate')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('candidates generated (log)')
    ax[0].set_ylabel('distinct keys reached (log)')
    ax[0].set_title('(a) how fast each proposal repeats itself',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='upper left',fontsize=6.0)
    ax[0].annotate('coverage %.3f against %.3f:\nthe repeats row is worth %.0f$\\times$ '
                   'more here'%(G['coverage'],C['coverage'],
                                s69['redundancy']['dedup_lever_run25']['factor']),
                   xy=(0.40,0.06),xycoords='axes fraction',fontsize=6.0)

    labs=['generated\n(language model)','corpus\n(evolutionary search)']
    fit=[G['fitted_endpoint']-G['pool_maximum'],C['fitted_endpoint']-C['pool_maximum']]
    cnt=[G['counted_ceiling_generous']-G['pool_maximum'],
         C['counted_ceiling_generous']-C['pool_maximum']]
    xx=[0,1]
    ax[1].bar([x-0.19 for x in xx],fit,width=0.36,color='0.80',edgecolor='0.0',lw=0.5,
              label='fitted tail endpoint')
    ax[1].bar([x+0.19 for x in xx],cnt,width=0.36,color='0.30',edgecolor='0.0',lw=0.5,
              label='counted ceiling')
    ax[1].axhline(0.0,color='0.0',lw=0.7)
    for x,(d,f,c) in zip(xx,((G,fit[0],cnt[0]),(C,fit[1],cnt[1]))):
        ax[1].annotate('%+.4f'%f,xy=(x-0.19,f+0.0005),ha='center',fontsize=6.2)
        ax[1].annotate('%+.4f'%c,xy=(x+0.19,max(c,0.0)+0.0005),ha='center',fontsize=6.2)
        ax[1].annotate('tail on %.0f%% distinct keys\nexceeded in %.1f%% of splits'
                       %(100*d['tail_support']['distinct_share'],
                         100*d['endpoint_out_of_sample']['rate']),
                       xy=(x,-0.0022),ha='center',fontsize=5.5,va='top')
    ax[1].set_xticks(xx); ax[1].set_xticklabels(labs,fontsize=6.8)
    ax[1].set_xlim(-0.6,1.6); ax[1].set_ylim(-0.0068,max(fit)*1.55)
    ax[1].set_ylabel('above the pool maximum')
    ax[1].set_title('(b) the two routes to the total, on both pools',fontsize=8)
    ax[1].grid(axis='y',alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='upper right',fontsize=6.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_secondpool.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_shortcal(data,figdir,results):
    s70=json.load(open(os.path.join(results,'s70_shortfall_calibration.json')))
    s71=json.load(open(os.path.join(results,'s71_ledger_robustness.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    shapes={}
    for r in s70['shape_sweep']['rows']:
        if r.get('rel_error') is None: continue
        shapes.setdefault(r['label'],[]).append((r['sigma'],r['rel_error']))
    for i,(lab,pts) in enumerate(sorted(shapes.items())):
        pts.sort()
        ax[0].plot([p[0] for p in pts],[100*p[1] for p in pts],
                   color=GREY[i%len(GREY)],ls=['-','--','-.',':'][i%4],
                   marker=MK[i%len(MK)],ms=3.0,label=lab)
    ax[0].axhline(0.0,color='0.0',lw=0.7)
    ax[0].axvline(s70['sigma']['sigma_e'],color='0.55',lw=0.6,ls=':')
    ax[0].annotate('$\\sigma_e$',xy=(s70['sigma']['sigma_e']+0.0013,62),fontsize=7.0)
    ax[0].set_xlabel("the score's error scale $\\sigma$")
    ax[0].set_ylabel('error of the shortfall integral (%)')
    ax[0].set_title('(a) the bias belongs to the merit shape',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='lower left',fontsize=5.8)

    rows=[b for b in s70['bootstrap'] if b['sigma_name']=='sigma_e']
    nice={'mixture':'normal mixture','nonparametric':'Richardson-Lucy'}
    for i,b in enumerate(rows):
        v=b['values']
        ax[1].plot(v,[i+0.20]*len(v),marker='|',ms=4.6,color='0.62',ls='none',
                   label='bootstrap replicates' if i==0 else None)
        ax[1].plot([b['estimate']],[i],marker='o',ms=5,color='0.0',ls='none',
                   label='as reported' if i==0 else None)
        ax[1].plot([b['corrected']],[i],marker='D',ms=4.4,color='0.0',mfc='white',
                   mew=0.9,ls='none',label='bias corrected' if i==0 else None)
    L=s70['ledger_rows']; H=s70['headroom']
    top=0.68
    for v,lab,st in ((L['T1_throughput'],'T1','-'),(L['T3_band657'],'T3 best','--'),
                     (H['counted'],'counted total','-.'),(H['fitted'],'fitted total',':')):
        ax[1].axvline(v,color='0.0',lw=0.6,ls=st)
        ax[1].annotate(lab,xy=(v+0.0005,top),rotation=90,fontsize=5.8,va='top')
    ax[1].set_yticks([0,1])
    ax[1].set_yticklabels([nice[b['route']] for b in rows],fontsize=6.6)
    ax[1].set_ylim(-1.35,3.05)
    ax[1].set_xlim(0,max(max(b['values']) for b in rows)*1.06)
    ax[1].set_xlabel('selection shortfall at a 25-cycle run')
    ax[1].set_title('(b) the row, and the spread of its estimator',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='upper center',fontsize=5.8,ncol=3,
                 bbox_to_anchor=(0.5,1.015),handletextpad=0.4,columnspacing=1.1)
    R=s71['readings']
    ax[1].annotate('over the draws of Section S11.2 the resolution is the largest\n'
                   'row in %.1f%% and above the counted total in %.1f%%'
                   %(100*R['resolution_is_largest'],
                     100*R['resolution_above_counted_total']),
                   xy=(0.02,0.025),xycoords='axes fraction',fontsize=5.8)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_shortcal.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_bandres(data,figdir,results):
    s72=json.load(open(os.path.join(results,'s72_band_resolution.json')))
    hdr,rows=readdat(os.path.join(data,'sizebudget.dat'))
    rate={}
    iB=hdr.index('band'); iR=hdr.index('rate')
    for r in rows:
        if r[0].startswith('#'): continue
        rate[float(r[iB])]=float(r[iR])
    bands=s72['half_decades']
    P=s72['pool']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))

    xx=list(range(len(bands)))
    ax[0].bar(xx,[b['sigma_within'] for b in bands],width=0.52,color='0.72',
              edgecolor='0.0',lw=0.5,label="within-key scale of the score")
    ax[0].axhline(P['sigma_within'],color='0.0',lw=0.8,ls='--')
    ax[0].annotate('whole pool %.4f'%P['sigma_within'],
                   xy=(-0.42,P['sigma_within']+0.0012),fontsize=6.2)
    ax[0].set_xticks(xx)
    ax[0].set_xticklabels(['$10^{%.1f}$'%b['lo'] for b in bands],fontsize=6.4)
    ax[0].set_xlabel('parameter count, half-decade from')
    ax[0].set_ylabel("the score's within-key scale")
    ax[0].set_ylim(0,max(b['sigma_within'] for b in bands)*1.35)
    ax[0].set_title('(a) where the score resolves worst',fontsize=8)
    ax[0].grid(axis='y',alpha=0.2,lw=0.4)
    axb=ax[0].twinx()
    axb.plot(xx,[100*rate.get(b['lo'],0.0) for b in bands],color='0.0',marker='o',
             ms=3.4,ls='-',label='top-5% hit rate')
    axb.set_ylabel('top-5% hit rate (%)',fontsize=7)
    axb.tick_params(axis='y',labelsize=6.5)
    h0,l0=ax[0].get_legend_handles_labels(); h1,l1=axb.get_legend_handles_labels()
    ax[0].legend(h0+h1,l0+l1,frameon=False,loc='upper left',fontsize=6.0)

    u=[x for x in s72['priced_bands'] if x['label'].endswith('1e6-1e7')][0]
    cats=['within-key\nscale','pairs the score\ncannot separate',
          'gap for 0.75\nagreement']
    pool=[P['sigma_within'],P['pairs']['share_below_scale'],P['gap_for']['0.75']]
    band=[u['sigma_within'],u['pairs']['share_below_scale'],u['gap_for']['0.75']]
    yy=list(range(len(cats)))
    ax[1].barh([y+0.19 for y in yy],pool,height=0.36,color='0.80',edgecolor='0.0',
               lw=0.5,label='whole pool')
    ax[1].barh([y-0.19 for y in yy],band,height=0.36,color='0.30',edgecolor='0.0',
               lw=0.5,label="the ledger's $10^{6}$-$10^{7}$")
    for y,(a,b) in enumerate(zip(pool,band)):
        ax[1].annotate('%.4f'%a,xy=(a+0.006,y+0.19),va='center',fontsize=6.0)
        ax[1].annotate('%.4f'%b,xy=(b+0.006,y-0.19),va='center',fontsize=6.0)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(cats,fontsize=6.4)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0,max(pool+band)*1.42)
    ax[1].set_xlabel('accuracy, or share of pairs')
    ax[1].set_title('(b) what taking the lever costs the score',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='lower right',fontsize=6.2)
    bt=u['bootstrap']
    ax[1].annotate('the band\'s scale is %.2f of the pool\'s\n(95%% %.2f to %.2f, above '
                   'one in %.1f%% of\narchitecture resamples)'
                   %(u['ratio_to_pool'],bt['lo'],bt['hi'],100*bt['share_above_one']),
                   xy=(0.355,0.985),xycoords='axes fraction',fontsize=5.9,va='top')
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_bandres.pdf'),bbox_inches='tight')
    plt.close(fig)


def run_newer(data,figdir,results):
    fig_secondpool(data,figdir,results)
    fig_shortcal(data,figdir,results)
    fig_bandres(data,figdir,results)
    print('wrote fig_secondpool.pdf, fig_shortcal.pdf, fig_bandres.pdf to',figdir)



# ===========================================================================
# the checks turned on the repeat key, the score's ceiling, the
# distribution-free endpoint and the memoryless null
# ===========================================================================
def fig_keyres(data,figdir,results):
    s73=json.load(open(os.path.join(results,'s73_key_resolution.json')))
    rows=s73['dedup_rows']; mult=s73['ceiling_against_multiplicity']
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
    n=[r['budget'] for r in rows]
    ax[0].plot(n,[r['key_gain'] for r in rows],color=GREY[0],marker=MK[0],ms=4,
               label='every key repeat counted as a repeat')
    ax[0].plot(n,[r['literal_gain'] for r in rows],color=GREY[1],marker=MK[1],ms=4,
               ls='--',label='only the measured literal replicates')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_ylim(2e-5,4e-2)
    ax[0].set_xlabel('candidates generated'); ax[0].set_ylabel('accuracy the row is worth')
    ax[0].set_title('(a) the de-duplication row, two readings of the key',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4); ax[0].legend(frameon=False,loc='upper left',fontsize=6.2)
    h=s73.get('headline',{})
    if h:
        ax[0].annotate('at 625 candidates the two readings\ndiffer by a factor of %.0f'
                       %h['bracket_ratio'],xy=(0.04,0.20),xycoords='axes fraction',
                       fontsize=6.2,va='bottom')
    mu=[r['multiplicity'] for r in mult]; cc=[r['counted_ceiling'] for r in mult]
    ax[1].plot(mu,cc,color=GREY[0],marker=MK[0],ms=4)
    cs=s73['corpus_structures']
    if cs:
        m0=cs[0]['structures_per_count']
        ax[1].axvline(m0,color='0.0',lw=0.6,ls=':')
        ax[1].annotate('measured on the corpus:\n%.2f architectures per key'%m0,
                       xy=(m0-0.08,min(cc)+0.30*(max(cc)-min(cc))),fontsize=6.2,ha='right')
    ax[1].set_xlabel('distinct architectures per parameter count')
    ax[1].set_ylabel('counted ceiling')
    ax[1].set_title("(b) what the key's coarseness does to the ceiling",fontsize=8)
    ax[1].grid(alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_keyres.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_proxyceil(data,figdir,results):
    s76=json.load(open(os.path.join(results,'s76_proxy_ceiling.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
    for i,band in enumerate(s76['ceilings']):
        xs=[c['sigma'] for c in band['ceiling']]; ys=[c['agreement'] for c in band['ceiling']]
        lab='whole pool' if band['share']==1.0 else 'top %g%%'%(100*band['share'])
        ax[0].plot(xs,ys,color=GREY[i%3],ls=['-','--','-.',':'][i%4],marker=MK[i],ms=3.2,label=lab)
    se=s76['sigma_e']; obs=s76['observed']
    ax[0].axvline(se,color='0.0',lw=0.6,ls=':')
    ax[0].annotate('$\\sigma_e$',xy=(se+0.0015,0.985),fontsize=6.5,va='top')
    for key,lab in (('all_pairs','all pairs'),('within_funnel','inside one funnel')):
        ax[0].plot([se],[obs[key]],marker='*',color='0.0',ms=7,ls='none')
    ax[0].annotate('measured: %.3f over all pairs,\n%.3f inside one funnel'
                   %(obs['all_pairs'],obs['within_funnel']),
                   xy=(0.995,0.03),xycoords='axes fraction',ha='right',va='bottom',fontsize=6.0)
    ax[0].set_ylim(0.45,1.02)
    ax[0].set_xlabel("the score's error scale $\\sigma$")
    ax[0].set_ylabel('attainable pairwise agreement')
    ax[0].set_title('(a) the agreement any such score can reach',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='upper right',fontsize=6.2,
                 title='pairs drawn from',title_fontsize=6.2)

    sets=s76['restriction']['sets']
    names=['the 19 fully\ntrained models','the whole\ngenerated pool',
           'the top 10% of\narchitecture means','the top 2% of\narchitecture means']
    rel=[s['reliability'] for s in sets]
    yy=list(range(len(sets)))
    ax[1].barh(yy,rel,height=0.5,color=['0.30' if r>0 else '0.80' for r in rel],
               edgecolor='0.0',lw=0.5)
    for y,(r,s) in enumerate(zip(rel,sets)):
        ax[1].annotate('%+.2f  (SD %.4f)'%(r,s['sd']),xy=(0.6,y),va='center',
                       ha='left',fontsize=6.0)
    ax[1].axvline(0,color='0.0',lw=0.7)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(names[:len(sets)],fontsize=6.0)
    ax[1].invert_yaxis()
    ax[1].set_xlim(min(rel)*1.12,abs(min(rel))*0.62)
    ax[1].set_xlabel('reliability over the set, $1-\\sigma_e^2/\\mathrm{Var}$')
    ax[1].set_title('(b) what a validation set can measure',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_proxyceil.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_freebound(data,figdir,results):
    s75=json.load(open(os.path.join(results,'s75_endpoint_freebound.json')))
    hdr,rows=readdat(os.path.join(data,'modelclass.dat'))
    n=[float(r[0]) for r in rows]
    ge=[float(r[hdr.index('gen_exact')]) for r in rows]
    gl=[float(r[hdr.index('gen_logfit')]) for r in rows]
    ce=[float(r[hdr.index('cor_exact')]) for r in rows]
    cl=[float(r[hdr.index('cor_logfit')]) for r in rows]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
    led=s75.get('ledger',{})
    ax[0].plot(n,ge,color=GREY[0],marker=MK[0],ms=3.2,label='order statistic of the pool')
    ax[0].plot(n,gl,color=GREY[1],ls='--',label='two-parameter log fit, fitted at $n\\leq150$')
    ax[0].axvline(s75['model_class']['generated']['fit_limit'],color='0.0',lw=0.6,ls=':')
    spec=[('fitted_endpoint','fitted tail endpoint','-.',0.0016,5.5),
          ('anchor','distribution-free anchor','-',0.0016,40.0),
          ('counted_ceiling','counted ceiling','--',-0.0038,400.0)]
    for key,lab,ls,dy,xa in spec:
        if key in led:
            ax[0].axhline(led[key],color='0.45',lw=0.6,ls=ls)
            ax[0].annotate('%s %.4f'%(lab,led[key]),xy=(xa,led[key]+dy),fontsize=5.9)
    ax[0].set_xscale('log'); ax[0].set_xlabel('candidates generated')
    ax[0].set_ylabel('expected best accuracy')
    ax[0].set_title('(a) three ceilings, and the curve they bound',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4); ax[0].legend(frameon=False,loc='lower right',fontsize=6.2)

    lim=s75['model_class']['generated']['fit_limit']
    nb=[x for x in n if x>lim]
    eg=[gl[i]-ge[i] for i,x in enumerate(n) if x>lim]
    ec=[cl[i]-ce[i] for i,x in enumerate(n) if x>lim]
    ax[1].plot(nb,eg,color=GREY[0],marker=MK[0],ms=4,label='generated pool (a language model)')
    ax[1].plot(nb,ec,color=GREY[1],marker=MK[1],ms=4,ls='--',
               label='corpus pool (an evolutionary search)')
    ax[1].axhline(0,color='0.0',lw=0.7)
    ax[1].set_xscale('log')
    ax[1].set_xticks([200,500,1000,2000])
    ax[1].set_xticklabels(['200','500','1000','2000'],fontsize=6.5)
    ax[1].set_xlabel('candidates generated, beyond the fitted range')
    ax[1].set_ylabel('log fit minus the order statistic')
    ax[1].set_title('(b) the log fit out of range, on two pools',fontsize=8)
    ax[1].grid(alpha=0.2,lw=0.4); ax[1].legend(frameon=False,loc='upper left',fontsize=6.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_freebound.pdf'),bbox_inches='tight')
    plt.close(fig)


SHORT={'qwenvanillabest':'Qwen V','qwenllmaticbest':'Qwen L',
       'deepseekvanillabest':'DeepSeek V','deepseekllmaticbest':'DeepSeek L',
       'mistralvanillabest':'Mistral V','mistralllmaticbest':'Mistral L'}
TINY={'qwenvanillabest':'QV','qwenllmaticbest':'QL','deepseekvanillabest':'DV',
      'deepseekllmaticbest':'DL','mistralvanillabest':'MV','mistralllmaticbest':'ML'}


def fig_nullloop(data,figdir,results):
    s77=json.load(open(os.path.join(results,'s77_null_loop.json')))
    hdr,rows=readdat(os.path.join(data,'nullloop.dat'))
    cyc=[int(r[0]) for r in rows]
    lo=[float(r[1]) for r in rows]; hi=[float(r[2]) for r in rows]; med=[float(r[3]) for r in rows]
    runs=hdr[4:]
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
    ax[0].fill_between(cyc,lo,hi,color='0.86',label='95% band, no memory')
    ax[0].plot(cyc,med,color='0.45',lw=0.8,ls='--',label='its median')
    for i,r in enumerate(runs):
        v=[float(x[4+i]) for x in rows]
        ax[0].plot(cyc,v,color=GREY[i//2],ls='-' if i%2==0 else '--',lw=0.9,
                   label=SHORT.get(r,r))
    ax[0].set_xlabel('cycle'); ax[0].set_ylabel('best accuracy so far')
    ax[0].set_ylim(min(min(lo),0.575),0.715)
    ax[0].set_title('(a) the six runs against the memoryless null',fontsize=8)
    ax[0].grid(alpha=0.2,lw=0.4)
    ax[0].legend(ncol=2,frameon=False,loc='lower right',fontsize=5.6)

    labs=[]; obs=[]; nul=[]; errlo=[]; errhi=[]
    for row in s77['schedule']:
        for s in row['statistics']:
            labs.append('%s %.0f%%'%(TINY.get(row['run'],row['run']),100*s['fraction']))
            obs.append(s['observed']); nul.append(s['null_median'])
            errlo.append(s['null_median']-s['lo']); errhi.append(s['hi']-s['null_median'])
    xx=list(range(len(labs)))
    ax[1].errorbar(xx,nul,yerr=[errlo,errhi],fmt='_',color='0.45',ms=9,lw=0.8,
                   capsize=2,label="null, matched on the run's own final")
    ax[1].plot(xx,obs,marker='o',ls='none',ms=4,color='0.0',mfc='white',mew=0.9,
               label='observed')
    ax[1].set_xticks(xx); ax[1].set_xticklabels(labs,fontsize=5.6,rotation=90)
    ax[1].set_ylabel('cycle by which the share had arrived')
    ax[1].set_ylim(0,58)
    ax[1].set_title('(b) the schedule: %d of %d inside the band'
                    %(s77['schedule_inside'],s77['schedule_of']),fontsize=8)
    ax[1].grid(axis='y',alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='upper left',fontsize=6.0,ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_nullloop.pdf'),bbox_inches='tight')
    plt.close(fig)


def fig_protonoise(data,figdir,results):
    s74=json.load(open(os.path.join(results,'s74_protocol_noise.json')))
    fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
    bands=s74['bands']
    xs=list(range(len(bands)))
    labs=['$10^{%.1f}$-\n$10^{%.1f}$'%(b['lo'],b['hi']) for b in bands]
    g=[b['generated']['sigma_w'] if b['generated']['df'] else 0.0 for b in bands]
    c=[b['corpus']['sigma_w'] if b['corpus']['df'] else 0.0 for b in bands]
    ax[0].bar([x-0.19 for x in xs],g,width=0.36,color='0.30',edgecolor='0.0',lw=0.5,
              label='generated pool')
    ax[0].bar([x+0.19 for x in xs],c,width=0.36,color='0.80',edgecolor='0.0',lw=0.5,
              label='corpus pool')
    ax[0].axhline(s74['sigma_e'],color='0.0',lw=0.7,ls=':')
    ax[0].annotate('$\\sigma_e=%.4f$, against full training'%s74['sigma_e'],
                   xy=(len(bands)-0.45,s74['sigma_e']+0.0018),fontsize=6.0,ha='right')
    ax[0].set_ylim(0,0.075)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(labs,fontsize=5.8)
    ax[0].set_xlabel('parameter count'); ax[0].set_ylabel('within-key spread $\\sigma_w$')
    ax[0].set_title('(a) the within-key scale, band by band',fontsize=8)
    ax[0].grid(axis='y',alpha=0.2,lw=0.4)
    ax[0].legend(frameon=False,loc='upper left',fontsize=6.2)

    names=['generated','corpus']; yy=[0,1]
    se2=s74['sigma_e']**2
    tot=[s74['decomposition'][n]['sigma_w']**2 for n in names]
    tau2=[max(0.0,t-se2) for t in tot]
    ax[1].barh(yy,[se2]*2,height=0.34,color='0.30',edgecolor='0.0',lw=0.5,
               label="the score's own error, $\\sigma_e^2$")
    ax[1].barh(yy,tau2,left=[se2]*2,height=0.34,color='0.80',edgecolor='0.0',lw=0.5,
               label='merit inside one key, $\\tau^2$')
    for y,nm in zip(yy,names):
        d=s74['decomposition'][nm]
        ax[1].annotate('$\\sigma_w=%.4f$, $\\tau=%.4f$\n%.0f%% of the variance is the score'
                       %(d['sigma_w'],d['tau'],100*d['score_share_of_within_key_variance']),
                       xy=(0.00012,y-0.32),va='top',fontsize=5.9)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(['generated\npool','corpus\npool'],fontsize=6.4)
    ax[1].set_ylim(1.75,-0.55); ax[1].set_xlim(0,max(tot)*1.25)
    ax[1].set_xlabel('variance within a repeat key')
    ax[1].set_title('(b) what the free reading contains',fontsize=8)
    ax[1].grid(axis='x',alpha=0.2,lw=0.4)
    ax[1].legend(frameon=False,loc='lower right',fontsize=6.0)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(figdir,'fig_protonoise.pdf'),bbox_inches='tight')
    plt.close(fig)


def run_newest(data,figdir,results):
    fig_keyres(data,figdir,results)
    fig_protonoise(data,figdir,results)
    fig_freebound(data,figdir,results)
    fig_proxyceil(data,figdir,results)
    fig_nullloop(data,figdir,results)
    print('wrote fig_keyres.pdf, fig_protonoise.pdf, fig_freebound.pdf,',
          'fig_proxyceil.pdf, fig_nullloop.pdf to',figdir)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data')
    ap.add_argument('--figures',default='figures'); ap.add_argument('--results',default='analysis/results')
    a=ap.parse_args(); run(a.data,a.figures,a.results)
