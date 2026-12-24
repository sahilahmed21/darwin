"""Kill test: at realistic failure rates and shared parameters, how much true reward does each rule cost?
Random problems: 40 tasks x 6 actions, linear softmax policy with 8 shared features (tasks compete for parameters).
Exact expected gradients, no sampling noise. Truth = E[alpha_n * R]. Loss is measured against training on the truth."""
import numpy as np
N,C,A,F=120,40,6,8
def soft(t): e=np.exp(t-t.max(-1,keepdims=True)); return e/e.sum(-1,keepdims=True)
def train(phi,score,keep,G=0,steps=500):
    # score: expected credited reward per action; keep: probability the attempt stays in training
    m=np.zeros((N,F)); v=np.zeros((N,F)); th=np.zeros((N,F))
    for t in range(1,steps+1):
        pi=soft(np.einsum('ncaf,nf->nca',phi,th)); Z=(pi*keep).sum(-1,keepdims=True); b=(pi*score).sum(-1,keepdims=True)/Z
        adv=pi*(score-keep*b)*(Z**(G-1) if G else 1/Z)            # member drop / group drop task weighting
        g=np.einsum('nca,ncaf->nf',adv,phi)/C
        m=.9*m+.1*g; v=.99*v+.01*g*g; th+=.06*(m/(1-.9**t))/(np.sqrt(v/(1-.99**t))+1e-6)
    return soft(np.einsum('ncaf,nf->nca',phi,th))
def study(infra,policy,corr=.8):
    rng=np.random.default_rng(0)
    phi=rng.normal(size=(N,C,A,F)); w=rng.normal(size=(N,1,1,F))
    q=1/(1+np.exp(-(phi*w).sum(-1)*.5-rng.normal(size=(N,C,A))*.7))    # success probability if it survives
    hard=np.clip(1+corr*rng.normal(size=(N,C,A))+corr*(q-.5)*2,0,None)      # failures fall unevenly; better actions run longer
    ax=1-np.clip(infra*hard,0,.95); an=1-np.clip(policy*2*rng.random((N,C,A)),0,.95) if policy else np.ones((N,C,A))
    T=q*an; one=np.ones_like(q); val=lambda pi:(pi*T).sum(-1).mean(-1)
    best=val(train(phi,T,one)); out=[]
    e=.1  # label error for the cheap fix
    keepL=ax*an+(1-an)*(1-e)+an*(1-ax)*e
    for s,k,G in ((T*ax,one,0),(T*ax,ax*an,0),(T*ax,ax*an,8),(T*ax,keepL,0)):
        d=best-val(train(phi,s,k,G)); out.append((d.mean()*100,np.percentile(d,95)*100))
    c=np.clip((infra+policy)*hard,0,.95)   # one-sided masking: a run hits the limit w.p. c; failures there vanish, passes train
    d=val(train(phi,T,one))-val(train(phi,T,1-c*(1-q)))
    out.append((d.mean()*100,np.percentile(d,95)*100)); return infra,policy,best.mean(),out
if __name__=='__main__':
    from multiprocessing import Pool
    print('true reward lost, in percentage points: mean (95th percentile of 120 random problems)')
    print(f"{'infra':>6}{'policy':>7} {'best':>6} | {'score 0':>14}{'drop member':>16}{'drop group':>16}{'labels,10% wrong':>17}{'mask only fails':>16}")
    with Pool(6) as p:
        for i,q,b,o in p.starmap(study,((.03,.0),(.03,.03),(.07,.03),(.07,.10),(.20,.03),(.20,.20)),chunksize=1):
            print(f'{i:6.0%}{q:7.0%} {b:6.3f} | '+''.join(f'{m:7.2f} ({x:5.2f}) ' for m,x in o))
