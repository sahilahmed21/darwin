# Frozen-policy gradient estimation. sigma(theta)=.5, 60% of tasks reward a=1 (slow family), 40% reward a=0 (fast).
import numpy as np
rng=np.random.default_rng(0); T,N=2000,1024
def cohort(shift,T=T):
    fam=rng.random((T,N))<.6; a=rng.random((T,N))<.5
    g=(a-.5)*(a==fam); d=np.exp(rng.normal(0,.6,(T,N))+shift*fam)
    return fam,g,d
def ht(g,d,k,m,mu=None):
    o=np.argsort(d,1); gs=np.take_along_axis(g,o,1); D=N-k
    pick=np.argsort(rng.random((len(g),D)),1)[:,:m]; tail=gs[:,k:]
    if mu is None: return (gs[:,:k].sum(1)+D/m*np.take_along_axis(tail,pick,1).sum(1))/N
    ms=np.take_along_axis(mu,o,1)[:,k:]; r=tail-ms
    return (gs[:,:k].sum(1)+ms.sum(1)+D/m*np.take_along_axis(r,pick,1).sum(1))/N
def firstk(g,d,k): return np.take_along_axis(g,np.argsort(d,1),1)[:,:k].mean(1)
def rnd(g,k): return np.take_along_axis(g,np.argsort(rng.random(g.shape),1),1)[:,:k].mean(1)
def rep(n,e,full): x=e-full; print(f'  {n:34s} mean={e.mean():+.5f} bias={x.mean():+.5f} rmse={np.sqrt((x**2).mean()):.5f} wrong%={(e*full<=0).mean()*100:.2f}')
def cost(d,k,m): # worker-seconds: everyone runs to the k-th finish; m audits run on
    s=np.sort(d,1); c=s[:,:k].sum(1)+(N-k)*s[:,k-1]; extra=(s[:,k:]-s[:,k-1:k]).mean(1)*m
    return c.mean(),(c+extra).mean(),s.sum(1).mean(),s[:,k-1].mean(),s[:,-1].mean()
lo,hi=0,3
for _ in range(18):
    m=(lo+hi)/2; _,g,d=cohort(m,400); lo,hi=(m,hi) if firstk(g,d,768).mean()>-.0134 else (lo,m)
print('calibrated shift',round(m,3))
for name,sh in [('correlated',m),('independent',0)]:
    fam,g,d=cohort(sh); full=g.mean(1); print(name); rep('all 1024',full,full)
    for k in (768,800): rep(f'first {k}',firstk(g,d,k),full)
    rep('768 + 32 HT audits',ht(g,d,768,32),full); rep('uniform random 800',rnd(g,800),full)
    rep('768 + 128 HT audits',ht(g,d,768,128),full)
    c=cost(d,768,32); print('  worker-s: drop %.0f  +32audits %.0f  run-all %.0f | cutoff t=%.2f max t=%.2f'%c)
print('break-even: audit(32 of 256) vs drop, by duration/outcome coupling')
for sh in (0,.05,.1,.2,.3,.5,.8):
    fam,g,d=cohort(sh); full=g.mean(1); f=lambda e:np.sqrt(((e-full)**2).mean())
    print(f'  shift={sh:4.2f} drop={f(firstk(g,d,768)):.5f} ht32={f(ht(g,d,768,32)):.5f} ht64={f(ht(g,d,768,64)):.5f} ht128={f(ht(g,d,768,128)):.5f}')
# control variate with a prediction whose error R^2 varies; deliberately biased predictor
fam,g,d=cohort(m); full=g.mean(1)
for r in (0,.5,.8,.95):
    mu=r*g+.05+rng.normal(0,.35*np.sqrt(1-r),g.shape)*.5
    rep(f'768+32 difference est. corr~{np.corrcoef(mu.ravel(),g.ravel())[0,1]:.2f}',ht(g,d,768,32,mu),full)
    o=np.argsort(d,1); mt=np.take_along_axis(mu,o,1)[:,768:]; hd=np.take_along_axis(g,o,1)[:,:768]
    rep('   prediction only, no audit',(hd.sum(1)+mt.sum(1))/N,full)
# GRPO-style within-group normalisation, groups of 16, drop slowest 4 or audit 1..2 of 4
print('GRPO group normalisation (G=16, drop slowest 4)')
T2=20000; fam=np.repeat(rng.random((T2,1))<.6,16,1); a=rng.random((T2,16))<.5
p=np.where(a==fam,.8,.1); r=(rng.random((T2,16))<p)*1.; s=a-.5; d=np.exp(rng.normal(0,.5,(T2,16))+1.0*r)
def grpo(w): # w = inverse-inclusion weights
    W=w.sum(1,keepdims=True); mu=(w*r).sum(1,keepdims=True)/W; sd=np.sqrt((w*(r-mu)**2).sum(1,keepdims=True)/W)
    return (w*s*(r-mu)/(sd+1e-6)).sum(1)/16
rk=np.argsort(np.argsort(d,1),1); head=(rk<12)*1.; tailrank=np.where(rk>=12,rng.random((T2,16)),9); tr=np.argsort(np.argsort(tailrank,1),1)
f=grpo(np.ones_like(r))
for n,w in [('drop',head*16/12),('audit1',head+4*(tr<1)),('audit2',head+2*(tr<2))]:
    e=grpo(w); print(f'  {n:7s} full={f.mean():+.4f} est={e.mean():+.4f} bias={(e-f).mean():+.4f} +-{(e-f).std()/T2**.5:.4f} rmse/group={np.sqrt(((e-f)**2).mean()):.4f}')
