"""Small dependency-free statistics helpers shared by the analysis scripts."""
import math, itertools, random

def _rank(v):
    n=len(v); s=sorted(range(n),key=lambda i:v[i]); rk=[0.0]*n; i=0
    while i<n:
        j=i
        while j+1<n and v[s[j+1]]==v[s[i]]: j+=1
        a=(i+j)/2.0+1.0
        for k in range(i,j+1): rk[s[k]]=a
        i=j+1
    return rk

def spearman(x,y):
    n=len(x)
    if n<3: return float('nan')
    rx,ry=_rank(x),_rank(y); mx=sum(rx)/n; my=sum(ry)/n
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry))
    den=math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))
    return num/den if den else 0.0

def _betacf(a,b,x):
    tiny=1e-30; qab=a+b; qap=a+1; qam=a-1
    c=1.0; d=1-qab*x/qap
    if abs(d)<tiny: d=tiny
    d=1/d; h=d
    for m in range(1,301):
        m2=2*m
        aa=m*(b-m)*x/((qam+m2)*(a+m2))
        d=1+aa*d; d=tiny if abs(d)<tiny else d; d=1/d
        c=1+aa/c; c=tiny if abs(c)<tiny else c
        h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d=1+aa*d; d=tiny if abs(d)<tiny else d; d=1/d
        c=1+aa/c; c=tiny if abs(c)<tiny else c
        de=d*c; h*=de
        if abs(de-1)<3e-10: break
    return h

def betainc(a,b,x):
    if x<=0: return 0.0
    if x>=1: return 1.0
    lb=math.lgamma(a)+math.lgamma(b)-math.lgamma(a+b)
    front=math.exp(a*math.log(x)+b*math.log(1-x)-lb)
    if x < (a+1)/(a+b+2): return front*_betacf(a,b,x)/a
    return 1-betainc(b,a,1-x)

def t_sf2(t,df):
    """two-sided p of Student t"""
    t=abs(t)
    return betainc(df/2.0,0.5,df/(df+t*t))

def spearman_p(rho,n):
    if n<=3: return float('nan')
    if abs(rho)>=1-1e-12: return 0.0
    t=rho*math.sqrt((n-2)/(1-rho*rho))
    return t_sf2(t,n-2)

def fisher_ci_spearman(rho,n,z=1.959963985):
    """Fisher-transform CI with the Bonett-Wright variance 1.06/(n-3)."""
    rho=max(-0.999999,min(0.999999,rho))
    zr=0.5*math.log((1+rho)/(1-rho)); se=math.sqrt(1.06/(n-3))
    lo,hi=zr-z*se, zr+z*se
    return math.tanh(lo), math.tanh(hi)

def meta_spearman(rhos,ns,z=1.959963985):
    """Fixed-effect and random-effect (DerSimonian-Laird) pooling of Spearman rho
    in Fisher z space, with the Bonett-Wright variance."""
    zs=[0.5*math.log((1+max(-0.999999,min(0.999999,r)))/(1-max(-0.999999,min(0.999999,r)))) for r in rhos]
    vs=[1.06/(n-3) for n in ns]
    w=[1/v for v in vs]
    zf=sum(wi*zi for wi,zi in zip(w,zs))/sum(w); vf=1/sum(w)
    Q=sum(wi*(zi-zf)**2 for wi,zi in zip(w,zs)); k=len(zs); df=k-1
    C=sum(w)-sum(wi*wi for wi in w)/sum(w)
    tau2=max(0.0,(Q-df)/C) if C>0 else 0.0
    wr=[1/(v+tau2) for v in vs]
    zr=sum(wi*zi for wi,zi in zip(wr,zs))/sum(wr); vr=1/sum(wr)
    def back(zc,vc):
        se=math.sqrt(vc)
        return math.tanh(zc), math.tanh(zc-z*se), math.tanh(zc+z*se), 2*(1-norm_cdf(abs(zc)/se))
    I2=max(0.0,(Q-df)/Q*100) if Q>0 else 0.0
    return dict(fixed=back(zf,vf), random=back(zr,vr), Q=Q, df=df, tau2=tau2, I2=I2,
                p_Q=1-chi2_cdf(Q,df) if df>0 else float('nan'))

def norm_cdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))

def norm_ppf(p, lo=-12.0, hi=12.0, tol=1e-12):
    """Inverse standard normal CDF by bisection on norm_cdf.

    Bisection rather than a rational approximation so that the inverse is
    exactly the inverse of the norm_cdf used everywhere else in this file,
    which matters where a quantile is fed straight back into a probability.
    """
    if not (0.0 < p < 1.0):
        return float('-inf') if p <= 0.0 else float('inf')
    for _ in range(200):
        mid = 0.5*(lo+hi)
        if norm_cdf(mid) < p: lo = mid
        else: hi = mid
        if hi-lo < tol: break
    return 0.5*(lo+hi)

def chi2_cdf(x,k):
    if x<=0: return 0.0
    return _gammainc_lower(k/2.0, x/2.0)

def _gammainc_lower(a,x):
    if x<0: return 0.0
    if x<a+1:
        s=1.0/a; term=s
        for n in range(1,500):
            term*=x/(a+n); s+=term
            if abs(term)<abs(s)*1e-14: break
        return s*math.exp(-x+a*math.log(x)-math.lgamma(a))
    return 1-_gammainc_upper_cf(a,x)

def _gammainc_upper_cf(a,x):
    tiny=1e-300; b=x+1-a; c=1/tiny; d=1/b; h=d
    for i in range(1,500):
        an=-i*(i-a); b+=2
        d=an*d+b; d=tiny if abs(d)<tiny else d
        c=b+an/c; c=tiny if abs(c)<tiny else c
        d=1/d; de=d*c; h*=de
        if abs(de-1)<1e-14: break
    return h*math.exp(-x+a*math.log(x)-math.lgamma(a))

def sign_test(pos,n):
    """two-sided exact binomial sign test, p=0.5"""
    def C(n,k):
        return math.comb(n,k)
    tot=2**n
    k=min(pos,n-pos)
    p=sum(C(n,i) for i in range(0,k+1))/tot*2
    return min(1.0,p)

def perm_test_2sample(a,b,one_sided='greater',exact_limit=200000):
    """exact (or sampled) permutation test on the difference of means."""
    na,nb=len(a),len(b); pool=list(a)+list(b)
    obs=sum(a)/na-sum(b)/nb
    idx=range(na+nb)
    combos=list(itertools.combinations(idx,na)) if math.comb(na+nb,na)<=exact_limit else None
    if combos is not None:
        cnt=0
        for cb in combos:
            sa=[pool[i] for i in cb]; sb=[pool[i] for i in idx if i not in set(cb)]
            d=sum(sa)/na-sum(sb)/nb
            if one_sided=='greater': cnt+= (d>=obs-1e-15)
            elif one_sided=='less': cnt+= (d<=obs+1e-15)
            else: cnt+= (abs(d)>=abs(obs)-1e-15)
        return obs,cnt/len(combos),len(combos),True
    rnd=random.Random(12345); N=20000; cnt=0
    for _ in range(N):
        rnd.shuffle(pool); sa=pool[:na]; sb=pool[na:]
        d=sum(sa)/na-sum(sb)/nb
        if one_sided=='greater': cnt+= (d>=obs-1e-15)
        elif one_sided=='less': cnt+= (d<=obs+1e-15)
        else: cnt+= (abs(d)>=abs(obs)-1e-15)
    return obs,cnt/N,N,False

def wilson(k,n,z=1.959963985):
    if n==0: return (float('nan'),float('nan'))
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return ((c-h)/d,(c+h)/d)

def mean_sd(v):
    n=len(v); m=sum(v)/n
    s=math.sqrt(sum((x-m)**2 for x in v)/(n-1)) if n>1 else 0.0
    return m,s

def mean_ci_t(v,z=None):
    n=len(v); m,s=mean_sd(v)
    if n<2: return m,float('nan'),float('nan')
    # t critical by search on the two-sided p
    lo,hi=0.0,100.0
    for _ in range(200):
        mid=(lo+hi)/2
        if t_sf2(mid,n-1)>0.05: lo=mid
        else: hi=mid
    tc=(lo+hi)/2; se=s/math.sqrt(n)
    return m,m-tc*se,m+tc*se

def f_sf(F,d1,d2):
    """upper tail of the F distribution with d1, d2 degrees of freedom"""
    if F<=0: return 1.0
    return betainc(d2/2.0,d1/2.0,d2/(d2+d1*F))

def binom_test(k,n,p0=0.5):
    """two-sided exact binomial test against an arbitrary p0"""
    if n==0: return float('nan')
    pm=[math.comb(n,i)*p0**i*(1-p0)**(n-i) for i in range(n+1)]
    return min(1.0,sum(x for x in pm if x<=pm[k]*(1+1e-12)))

def binom_mde(n,p0=0.5,alpha=0.05,power=0.8,step=1e-4):
    """smallest p>p0 a sign test on n draws separates from p0 at the given power"""
    za,zb=1.959963985,0.8416212336
    p=p0+step
    while p<1.0:
        if (p-p0)/math.sqrt(p*(1-p)/n)>=za+zb: return p
        p+=step
    return float('nan')

def mannwhitney(a,b):
    """U of a against b with the normal approximation (two-sided p), ties at 0.5"""
    na,nb=len(a),len(b)
    U=sum(1 for x in a for y in b if x>y)+0.5*sum(1 for x in a for y in b if x==y)
    mu=na*nb/2.0; sd=math.sqrt(na*nb*(na+nb+1)/12.0)
    z=(U-mu)/sd if sd else 0.0
    return U,z,2*(1-norm_cdf(abs(z)))

def anova2_shares(M):
    """Two-way decomposition of a rows x cols matrix with one observation per
    cell: the share of the total sum of squares taken by the row main effect
    (the factor shared by all columns), by the column main effect and by the
    residual, with the F of the row effect against the residual."""
    nr=len(M); nc=len(M[0])
    gm=sum(sum(r) for r in M)/(nr*nc)
    rm=[sum(r)/nc for r in M]
    cm=[sum(M[i][j] for i in range(nr))/nr for j in range(nc)]
    ssr=nc*sum((x-gm)**2 for x in rm)
    ssc=nr*sum((x-gm)**2 for x in cm)
    sst=sum((M[i][j]-gm)**2 for i in range(nr) for j in range(nc))
    sse=sst-ssr-ssc
    d1,d2=nr-1,(nr-1)*(nc-1)
    F=(ssr/d1)/(sse/d2)
    return dict(share_row=ssr/sst,share_col=ssc/sst,share_resid=sse/sst,
                F_row=F,df1=d1,df2=d2,p_row=f_sf(F,d1,d2),ss_total=sst)

def icc_oneway(groups):
    """One-way random-effects decomposition of a dict of lists: the share of the
    sum of squares between groups, the intraclass correlation and the pooled
    within-group SD."""
    vals=[v for vs in groups.values() for v in vs]
    N=len(vals); k=len(groups); gm=sum(vals)/N
    ssb=sum(len(vs)*(sum(vs)/len(vs)-gm)**2 for vs in groups.values())
    ssw=sum((v-sum(vs)/len(vs))**2 for vs in groups.values() for v in vs)
    msb=ssb/(k-1); msw=ssw/(N-k); n0=N/k
    s2b=max(0.0,(msb-msw)/n0)
    return dict(share_between=ssb/(ssb+ssw),icc=s2b/(s2b+msw) if (s2b+msw) else 0.0,
                sd_within=math.sqrt(msw),n=N,k=k)

def kruskal(groups):
    """Kruskal-Wallis H over a dict of lists, with ties corrected."""
    flat=[(v,g) for g,vs in groups.items() for v in vs]
    N=len(flat); rk=_rank([v for v,_ in flat])
    by={}
    for (v,g),r in zip(flat,rk): by.setdefault(g,[]).append(r)
    H=12.0/(N*(N+1))*sum(len(r)*(sum(r)/len(r))**2 for r in by.values())-3*(N+1)
    cnt={}
    for v,_ in flat: cnt[v]=cnt.get(v,0)+1
    tie=1-sum(t**3-t for t in cnt.values())/float(N**3-N)
    if tie>0: H/=tie
    df=len(by)-1
    return H,df,1-chi2_cdf(H,df)


# ---------------------------------------------------------------------------
# Clustered, exact and multiplicity-aware estimators.
#
# Three assumptions that an analysis assembled one question at a time tends to
# make do not hold for this design: candidate-level binary outcomes come from
# runs whose generators differ, several statistics are read off the maximum of
# a sweep, and some comparisons are far too small for a normal or t
# approximation.  The helpers below are what the affected quantities are
# computed with.  Each one states the unit it treats as independent, because
# that is the choice a pooled test leaves implicit and gets wrong.
# ---------------------------------------------------------------------------

def icc_binary(groups):
    """Intraclass correlation of a binary outcome over clusters, from the
    one-way analysis of variance of the cluster proportions.

    `groups` is a list of (proportion, cluster size).  Returns the ICC, the
    Kish design effect at the mean cluster size, the weighted overall
    proportion, the total and the mean cluster size.  The design effect is the
    factor by which the variance of the overall proportion exceeds the
    binomial variance, so dividing a count and its denominator by it gives the
    sample size the clustered data actually carry.
    """
    N = sum(n for _, n in groups)
    k = len(groups)
    if k < 2 or N == 0:
        return dict(icc=0.0, deff=1.0, p=float('nan'), n=N, k=k, m=float('nan'))
    pbar = sum(p * n for p, n in groups) / N
    msb = sum(n * (p - pbar) ** 2 for p, n in groups) / (k - 1)
    msw = sum(n * p * (1 - p) for p, n in groups) / (N - k)
    m = N / k
    s2b = max(0.0, (msb - msw) / m)
    icc = s2b / (s2b + msw) if (s2b + msw) > 0 else 0.0
    return dict(icc=icc, deff=1 + (m - 1) * icc, p=pbar, n=N, k=k, m=m)


def deff_at(icc, m):
    """The Kish design effect of a cluster of size m at a given ICC."""
    return 1 + (m - 1) * icc


def wilson_cluster(k, n, deff=1.0, z=1.959963985):
    """Wilson interval on the effective sample size of clustered data.

    Dividing both the count and the denominator by the design effect is the
    standard first-order correction: the point estimate is unchanged and the
    interval widens by about the square root of the design effect.
    """
    if deff <= 0:
        deff = 1.0
    return wilson(k / deff, n / deff, z)


def two_prop_cluster(k1, n1, k2, n2, deff=1.0):
    """Two-proportion z test with the standard error inflated by the design
    effect of the clusters the candidates come from.

    Returns the difference, the z and the two-sided p.  At deff = 1 this is the
    pooled binomial test; the ratio of the two z values is the square root of
    the design effect, which is the factor by which treating candidates as
    independent overstates the evidence.
    """
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(1.0, deff) * p * (1 - p) * (1.0 / n1 + 1.0 / n2))
    z = (p1 - p2) / se if se else 0.0
    return p1 - p2, z, 2 * (1 - norm_cdf(abs(z)))


def t_crit(df, alpha=0.05):
    """Two-sided critical value of Student t, by bisection on the tail."""
    lo, hi = 0.0, 1000.0
    for _ in range(300):
        mid = (lo + hi) / 2
        if t_sf2(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def paired_mean_test(d, alpha=0.05):
    """Mean of a set of cluster-level differences with its exact t interval,
    its t statistic and p, and the exact sign test over the same clusters.

    This is the test to use when the clusters, not the observations inside
    them, are the independent units: with three generator families it has two
    degrees of freedom and says so, rather than borrowing the precision of the
    hundreds of candidates inside each family.
    """
    n = len(d)
    m, s = mean_sd(d)
    if n < 2:
        return dict(n=n, mean=m, sd=s, ci=[float('nan')] * 2, t=float('nan'),
                    p=float('nan'), df=0, positive=sum(1 for x in d if x > 0),
                    sign_p=float('nan'))
    se = s / math.sqrt(n)
    tc = t_crit(n - 1, alpha)
    t = m / se if se else float('inf')
    pos = sum(1 for x in d if x > 0)
    return dict(n=n, mean=m, sd=s, ci=[m - tc * se, m + tc * se], t=t,
                df=n - 1, p=t_sf2(t, n - 1) if se else 0.0,
                positive=pos, sign_p=sign_test(pos, n))


def exact_ranksum(a, b):
    """Exact two-sided Wilcoxon rank-sum test by enumerating the rank
    assignments, with midranks for ties.

    The normal approximation used elsewhere in this project is not reliable at
    the sizes it was applied to (five values against fourteen), so the exact
    distribution is enumerated whenever the number of assignments is small
    enough, and sampled otherwise.
    """
    vals = sorted(a + b)
    N = len(vals)
    pos = {}
    for i, v in enumerate(vals):
        pos.setdefault(v, []).append(i + 1)
    rk = {v: sum(ix) / len(ix) for v, ix in pos.items()}
    allr = [rk[v] for v in vals]
    n1 = len(a)
    Wobs = sum(rk[x] for x in a)
    mu = n1 * (N + 1) / 2.0
    U = Wobs - n1 * (n1 + 1) / 2.0
    total = math.comb(N, n1)
    if total <= 400000:
        cnt = sum(1 for cb in itertools.combinations(range(N), n1)
                  if abs(sum(allr[i] for i in cb) - mu) >= abs(Wobs - mu) - 1e-12)
        return dict(W=Wobs, U=U, mu=mu, p=cnt / total, draws=total, exact=True)
    rnd = random.Random(911)
    N_mc = 200000
    cnt = 0
    idx = list(range(N))
    for _ in range(N_mc):
        rnd.shuffle(idx)
        if abs(sum(allr[i] for i in idx[:n1]) - mu) >= abs(Wobs - mu) - 1e-12:
            cnt += 1
    return dict(W=Wobs, U=U, mu=mu, p=(cnt + 1) / (N_mc + 1), draws=N_mc,
                exact=False)


def exact_spearman_p(x, y, max_exact=8, n_mc=200000, seed=4242):
    """Permutation p of Spearman rho: exact for n <= max_exact, sampled above.

    The t approximation in `spearman_p` is poor at the sizes at which per-run
    correlations are taken here (six and twelve runs), and the permutation
    distribution needs no distributional assumption at all.
    """
    n = len(x)
    r = spearman(x, y)
    if n <= max_exact:
        cnt = tot = 0
        for perm in itertools.permutations(range(n)):
            tot += 1
            if abs(spearman(x, [y[i] for i in perm])) >= abs(r) - 1e-12:
                cnt += 1
        return dict(rho=r, p=cnt / tot, draws=tot, exact=True)
    rnd = random.Random(seed)
    yy = list(y)
    cnt = 0
    for _ in range(n_mc):
        rnd.shuffle(yy)
        if abs(spearman(x, yy)) >= abs(r) - 1e-12:
            cnt += 1
    return dict(rho=r, p=(cnt + 1) / (n_mc + 1), draws=n_mc, exact=False)


def holm(ps):
    """Holm step-down adjusted p values, in the order the inputs were given.

    Controls the family-wise error rate under any dependence, which is what a
    family of tests reported together needs and what a raw p does not give.
    """
    k = len(ps)
    order = sorted(range(k), key=lambda i: ps[i])
    adj = [0.0] * k
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (k - rank) * ps[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(ps):
    """Benjamini-Hochberg adjusted p values (false discovery rate), in input
    order.  The right control for a large exploratory family, where holding the
    family-wise error rate would leave no power at all."""
    k = len(ps)
    order = sorted(range(k), key=lambda i: ps[i], reverse=True)
    adj = [0.0] * k
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, min(1.0, ps[i] * k / (k - rank)))
        adj[i] = running
    return adj


def jackknife_ci(point, loo, alpha=0.05):
    """Delete-one-cluster jackknife interval around a statistic.

    `loo` holds the statistic recomputed with each cluster left out.  Used where
    a statistic is an average over pairs or cells that are not independent
    because they are built from a handful of runs: the jackknife counts the
    runs, the naive interval counts the pairs.
    """
    n = len(loo)
    if n < 2:
        return [float('nan'), float('nan')], float('nan')
    jm = sum(loo) / n
    se = math.sqrt((n - 1) / n * sum((x - jm) ** 2 for x in loo))
    tc = t_crit(n - 1, alpha)
    return [point - tc * se, point + tc * se], se


def cluster_bootstrap_ci(clusters, stat, n_boot=4000, alpha=0.05, seed=1234):
    """Percentile interval from resampling whole clusters with replacement.

    `clusters` is a list of cluster payloads and `stat` maps a resampled list of
    them to the statistic.  Returns the interval and the resamples that
    returned a value.
    """
    rnd = random.Random(seed)
    k = len(clusters)
    vals = []
    for _ in range(n_boot):
        pick = [clusters[rnd.randrange(k)] for _ in range(k)]
        v = stat(pick)
        if v is not None and v == v:
            vals.append(v)
    if not vals:
        return [float('nan'), float('nan')], 0
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return [lo, hi], len(vals)


def perm_within_rows(rows, stat, n_perm=20000, seed=20261126, side='greater'):
    """Permutation test that shuffles each row independently.

    With one row per run and one column per cycle this is the exact test of the
    null that the cycle index carries nothing, holding each run's own values and
    its own level fixed.  It needs no distributional assumption and no count of
    degrees of freedom, which is the step a pooled test over (run, cycle) pairs
    has to get right and cannot.
    Returns the observed statistic, the p and the permuted values.
    """
    rnd = random.Random(seed)
    obs = stat(rows)
    cnt = 0
    draws = []
    for _ in range(n_perm):
        P = []
        for r in rows:
            rr = list(r)
            rnd.shuffle(rr)
            P.append(rr)
        v = stat(P)
        draws.append(v)
        if side == 'greater':
            cnt += (v >= obs - 1e-12)
        elif side == 'less':
            cnt += (v <= obs + 1e-12)
        else:
            cnt += (abs(v) >= abs(obs) - 1e-12)
    return dict(obs=obs, p=(cnt + 1) / (n_perm + 1), n_perm=n_perm, draws=draws)


def perm_max_over_sweep(rows, stats, n_perm=20000, seed=20261126):
    """Sweep-wide permutation test for a statistic reported at its maximum.

    `stats` is a list of functions of the rows, one per setting of the swept
    parameter.  Shuffling within rows and keeping the largest value over the
    whole sweep gives the distribution of the maximum, so the p attached to the
    setting that happened to be best is corrected for having searched: that is
    the quantity a reader needs when a sweep is reported by its best cell, and
    a pointwise p is not it.  Returns the pointwise and the sweep-wide p.
    """
    rnd = random.Random(seed)
    obs = [s(rows) for s in stats]
    best = max(range(len(obs)), key=lambda i: obs[i])
    ge_max = 0
    ge_each = [0] * len(obs)
    for _ in range(n_perm):
        P = []
        for r in rows:
            rr = list(r)
            rnd.shuffle(rr)
            P.append(rr)
        v = [s(P) for s in stats]
        if max(v) >= obs[best] - 1e-12:
            ge_max += 1
        for i, vi in enumerate(v):
            if vi >= obs[i] - 1e-12:
                ge_each[i] += 1
    return dict(obs=obs, argmax=best, max_obs=obs[best],
                p_sweepwide=(ge_max + 1) / (n_perm + 1),
                p_pointwise=[(c + 1) / (n_perm + 1) for c in ge_each],
                n_perm=n_perm)


def fisher_combination(ps):
    """Fisher's combination of independent p values."""
    X = -2 * sum(math.log(max(p, 1e-300)) for p in ps)
    df = 2 * len(ps)
    return dict(X=X, df=df, p=1 - chi2_cdf(X, df))


def brown_combination(ps, series):
    """Brown's correction to Fisher's combination for dependent p values.

    Fisher's method assumes the p values are independent.  The six runs here
    are not: they share a corpus schedule, and the cycle index alone takes most
    of the variance of the quantities the per-run tests are run on, so Fisher's
    chi-square is far too large.  Brown scales the statistic and its degrees of
    freedom by the covariance of the per-test statistics, estimated from the
    observed correlations of the underlying series.
    """
    k = len(ps)
    F = fisher_combination(ps)
    E = 2.0 * k
    rs = []
    for a, b in itertools.combinations(range(k), 2):
        rs.append(spearman(series[a], series[b]))
    # Brown's polynomial approximation to cov(-2 ln p_a, -2 ln p_b)
    def cov(r):
        return (3.263 * r + 0.710 * r * r + 0.027 * r ** 3) if r >= 0 else \
               (3.263 * r + 0.710 * r * r - 0.027 * r ** 3)
    V = 4.0 * k + 2.0 * sum(cov(r) for r in rs)
    c = V / (2.0 * E)
    f = 2.0 * E * E / V
    Xa = F['X'] / c
    return dict(X=F['X'], df_fisher=F['df'], p_fisher=F['p'],
                mean_rho=sum(rs) / len(rs) if rs else 0.0,
                c=c, df_brown=f, X_brown=Xa, p=1 - chi2_cdf(Xa, f))
