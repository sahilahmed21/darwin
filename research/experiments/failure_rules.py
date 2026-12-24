"""What does each failure rule optimize? Exact check of the algebra, then closed-loop learning.
alpha_x: survival of infrastructure faults (not the policy's fault). alpha_n: survival of faults the policy caused."""
import numpy as np, itertools
rng=np.random.default_rng(0)
def soft(t): e=np.exp(t-t.max(-1,keepdims=True)); return e/e.sum(-1,keepdims=True)
def grad(pi,f): return pi*(f-(pi*f).sum(-1,keepdims=True))        # d/dtheta E_pi[f]
# --- 1. exact enumeration of groups: 3 actions, binary reward, G=4
r=np.array([.6,.9,.8]); al=np.array([1.,.4,.5]); pi=soft(np.array([.3,-.2,.1])); G=4
cells=[(a,s,y) for a in range(3) for s in (0,1) for y in ((0,1) if s else (0,))]
pr={(a,s,y):pi[a]*((al[a] if s else 1-al[a]))*((r[a] if y else 1-r[a]) if s else 1) for a,s,y in cells}
E=np.eye(3)
def expected(rule):
    g=np.zeros(3)
    for grp in itertools.product(cells,repeat=G):
        p=np.prod([pr[c] for c in grp]); S=[c for c in grp if c[1]]
        if rule=='zero': use,mean=grp,np.mean([c[2] for c in grp])
        elif rule=='mask, 0 kept in mean': use,mean=S,np.mean([c[2] for c in grp])
        elif rule=='drop member': use,mean=S,np.mean([c[2] for c in S]) if S else 0
        elif rule=='drop group': use,mean=(S,np.mean([c[2] for c in S])) if len(S)==G else ([],0)
        elif rule=='drop group, std-norm':
            use,mean=(S,np.mean([c[2] for c in S])) if len(S)==G else ([],0)
            sd=np.std([c[2] for c in S]) if len(S)==G else 1; p=p/sd if sd>0 else 0
        for c in use: g+=p*(c[2]-mean)*(E[c[0]]-pi)/G
    return g
Z=(pi*al).sum(); pa=pi*al/Z; Jc=(pa*r).sum(); dZ=grad(pi,al); dZJ=grad(pi,al*r); dJc=(dZJ-Jc*dZ)/Z
cos=lambda a,b:a@b/np.linalg.norm(a)/np.linalg.norm(b)
print('1. exact expected update against closed form'); 
for rule,th in (('zero',dZJ),('mask, 0 kept in mean',Z*dJc+(1-Z)*Jc*dZ),('drop member',dJc),('drop group',dJc),('drop group, std-norm',dJc)):
    g=expected(rule); print(f'  {rule:24s} cosine to theory={cos(g,th):.6f}  size={np.linalg.norm(g):.4f}  |  to truth(infra fault, grad E[r])={cos(g,grad(pi,r)):+.3f}  to truth(policy fault, grad E[a r])={cos(g,dZJ):+.3f}')
# --- 2. closed loop: safe, crashy (policy's fault), long (infrastructure's fault)
r=np.array([.6,.9,.8]); an=np.array([1,.4,1.]); 
def learn(rule,ax,K=24,steps=400,lr=4.5,B=64,G=8,err=0.):   # K seeds at once
    R=np.random.default_rng(1); th=np.zeros((K,3)); sh=(K,B,G)
    for _ in range(steps):
        pi=soft(th); a=np.minimum((R.random(sh)[...,None]>np.cumsum(pi,1)[:,None,None,:]).sum(-1),2)
        ok=(R.random(sh)<ax[a]); n=R.random(sh)<an[a]; ok&=n; y=(R.random(sh)<r[a])*1.; w=ok*1.; rew=y*ok
        if rule=='zero': w=np.ones(sh)
        elif rule=='drop group': w=ok*ok.all(-1,keepdims=True)*1.
        elif rule=='attributed':   # policy faults score 0, infra faults leave; label wrong with prob err
            blame=~n; blame=np.where(R.random(sh)<err,~blame,blame); w=(ok|(~ok&blame))*1.
        elif rule=='replay': w=np.ones(sh); rew=y*n   # same actions rerun on healthy infrastructure
        m=rew.mean(-1,keepdims=True) if rule=='mask0' else (w*rew).sum(-1,keepdims=True)/np.maximum(w.sum(-1,keepdims=True),1e-9)
        A=w*(rew-m); g=np.stack([(A*(a==k)).sum((1,2)) for k in range(3)],1)-A.sum((1,2))[:,None]*pi; th=th+lr*g/(B*G)
    return soft(th)
true=r*an
print('\n2. closed loop. true value: safe .60, crashy .36, long .80. final true reward (24 seeds) and policy')
for px in (.02,.1,.3,.5):
    ax=np.array([1,1,1-px]); print(f'  infrastructure kills {px:.0%} of long attempts')
    for rule,e in (('zero',0),('drop member',0),('drop group',0),('mask0',0),('attributed',0),('attributed',.1),('attributed',.3),('replay',0)):
        P=learn(rule,ax,err=e); v=P@true
        print(f'    {rule+(f" ({e:.0%} mislabelled)" if e else ""):28s} reward={v.mean():.3f}±{v.std():.3f}  safe/crashy/long={np.round(P.mean(0),2)}')
# --- 3. worst-case regret of the optimum each rule converges to
print('\n3. random problems (5 actions): regret of the rule\'s own optimum vs truth E[a_n r]')
for h in (.02,.1,.3):
    n=100000; rr=rng.random((n,5)); nn=rng.random((n,5))**.3; xx=1-h*rng.random((n,5)); T=rr*nn
    f=lambda s:T.max(1)-T[np.arange(n),s.argmax(1)]
    z,m=f(T*xx),f(rr); print(f'  max infra loss {h:.0%}: score-0 mean={z.mean():.4f} max={z.max():.3f} | mask/drop/regenerate mean={m.mean():.4f} max={m.max():.3f}')
