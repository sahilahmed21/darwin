import numpy as np, itertools
rng=np.random.default_rng(3)
print('E4 crash hazard h; duration d; reward higher for long tasks (deep .8 med 3, shallow .4 med 1)')
n=400000; deep=rng.random(n)<.5; d=np.where(deep,3,1)*np.exp(rng.normal(0,.5,n)); r=(rng.random(n)<np.where(deep,.8,.4))*1.
for h in (.05,.2,.5):
    # regenerate: draw fresh trajectories until one survives; replay: same trajectory rerun
    m=100000; got=np.full(m,-1); todo=np.arange(m)
    while len(todo):
        i=rng.integers(0,n,len(todo)); ok=rng.random(len(todo))<np.exp(-h*d[i]); got[todo[ok]]=i[ok]; todo=todo[~ok]
    w=np.exp(h*d[got]); th=np.exp(-h*d)
    print(f' h={h}: true deep share={deep.mean():.3f} E[r]={r.mean():.3f} | regenerate deep={deep[got].mean():.3f} E[r]={r[got].mean():.3f} (theory {(th*deep).sum()/th.sum():.3f}) | weight e^(hd): deep={(w*deep[got]).sum()/w.sum():.3f} E[r]={(w*r[got]).sum()/w.sum():.3f} ESS={w.sum()**2/(w**2).sum()/m:.2f}')
print('E5 exhaustive single+double crash enumeration: each optimizer step must be applied exactly once')
def sim(order,crashes,batches=4):
    # durable: ckpt=(tuple applied), consumed=set. steps per batch: fetch, step(mem), then persist ops in given order
    ck=(); cons=set(); tick=0; guard=0
    while guard<50:
        guard+=1; mem=ck  # restart: load checkpoint
        dead=False
        def t():
            nonlocal tick; tick+=1; return tick in crashes
        while True:
            nxt=next((b for b in range(batches) if b not in cons and not(order=='derive' and b in ck)),None)
            if nxt is None: return ck
            if t(): dead=True;break
            mem=mem+(nxt,)
            if t(): dead=True;break
            if order=='atomic': ck=mem; cons=cons|{nxt}
            elif order=='derive': ck=mem
            else:
                for op in order:
                    if op=='C': ck=mem
                    else: cons=cons|{nxt}
                    if t(): dead=True;break
                if dead:break
            if t(): dead=True;break
        if not dead: return ck
for name,o in (('checkpoint then mark-consumed','CM'),('mark-consumed then checkpoint','MC'),('one atomic commit','atomic'),('consumed set derived from checkpoint','derive')):
    c=dup=lost=0
    for k in (0,1,2):
        for cr in itertools.combinations(range(1,24),k):
            f=sim(o,set(cr)); c+=1; dup+=len(f)!=len(set(f)); lost+=set(f)!=set(range(4))
    print(f'  {name:38s} schedules={c} duplicated={dup} lost={lost}')
