# Real-trace replay: 1,068 Mercor TB2.1 trajectories. Estimand: pass-rate (mean reward) of the set under the 3h env limit.
# A missing final_score is an errored run; the dataset card counts those as failures.
import json,urllib.request,numpy as np
rng=np.random.default_rng(1); R=[]
URL='https://huggingface.co/datasets/mercor/ApexAgentsRecipe-TBench2_1-EvalTraces/resolve/main/%s_traces/trajectories_index.json'
for s in ('Qwen3p6-35B_untrained','Qwen3p6-35B_trained','Qwen3p5-397B_untrained','Qwen3p5-397B_trained'):
    for x in json.load(urllib.request.urlopen(URL%s,timeout=60)): R.append((s,x['task_name'],float(x['trajectory_time_elapsed'] or 0),float(x['final_score'] or 0)))

t=np.array([r[2] for r in R])/3600; y=np.array([r[3] for r in R]); setn=np.array([r[0] for r in R])
full=y.mean(); H=t.sum(); n=len(y); print(f'n={n} pass={full:.4f} hours={H:.0f}')
print('cut(min) hrs%  drop_est  drop_bias  asfail_bias | audit p: hrs%, rmse, rmse of plain random subsample at equal hours')
for c in (10,30,60,120):
    C=c/60; late=t>C; base=np.minimum(t,C).sum(); b1=y[~late].mean()-full; b0=(y*~late).mean()-full; o=[]
    for p in (.05,.1,.25,.5):
        rem=(t-C)[late].sum(); hrs=(base+p*rem)/H
        m=max(1,round(p*late.sum())); yl=y[late]; L=late.sum()
        e=np.array([(y[~late].sum()+L/m*yl[rng.permutation(L)[:m]].sum())/n for _ in range(3000)])-full
        k=int(hrs*n); s=np.array([y[rng.permutation(n)[:k]].mean() for _ in range(3000)])-full
        o.append(f'{p:.2f}:{hrs*100:.0f}%,{np.sqrt((e**2).mean()):.4f},{np.sqrt((s**2).mean()):.4f}')
    print(f'{c:4d} {base/H*100:5.1f} {b1+full:.4f} {b1:+.4f} {b0:+.4f} | '+'  '.join(o))
# superpopulation Neyman/Russian-roulette: continue prob p*(C)=sqrt(E[z^2|late]/E[rem|late]) / sqrt(E[z^2 head]/cost head)
print('\nvariance x cost, fresh-sampling view: z=(y-b), b=pass rate; best p per cutoff vs run-all')
z=y-full
for b,zz in (('REINFORCE no baseline',y),('with baseline',z)):
    allv=(zz**2).mean()*t.mean()
    for c in (30,60,120):
        C=c/60; l=t>C; q=np.linspace(.01,1,100)
        vc=[((zz[~l]**2).sum()+(zz[l]**2).sum()/p)/n*(np.minimum(t,C).mean()+p*np.maximum(t-C,0).mean()) for p in q]
        i=int(np.argmin(vc)); print(f'  {b:22s} cut={c:3d}min p*={q[i]:.2f} var*cost/run-all={vc[i]/allv:.3f}')
print('\nper-set bias of dropping >60min and >120min'); 
for s in sorted(set(setn)):
    k=setn==s; print(f'  {s:24s} pass={y[k].mean():.3f} drop60={y[k&(t<=1)].mean():.3f} drop120={y[k&(t<=2)].mean():.3f} fail120={(y[k]*(t[k]<=2)).mean():.3f}')
print('\nregenerate-on-crash bias: survivors ~ exp(-h t)')
for h in (.05,.1,.25,.5,1):
    w=np.exp(-h*t); print(f'  hazard {h:.2f}/h: survive={w.mean():.3f} pass {full:.3f}->{(w*y).sum()/w.sum():.3f} mean hours {t.mean():.2f}->{(w*t).sum()/w.sum():.2f}')

print('\ndrop on failure, groups of 3 (set x task): member-drop vs whole-group-drop')
g={}
for i,r in enumerate(R): g.setdefault((r[0],r[1]),[]).append(i)
for h in (.05,.1,.25,.5):
    w=np.exp(-h*t); G=[np.array(v) for v in g.values()]; W=np.array([w[v].prod() for v in G]); Y=np.array([y[v].mean() for v in G]); D=np.array([t[v].mean() for v in G])
    q=D>=np.quantile(D,.75); print(f'  h={h:.2f}/h member: pass={(w*y).sum()/w.sum():.3f} | group: survive={W.mean():.3f} pass={(W*Y).sum()/W.sum():.3f} share of slowest-quarter tasks {q.mean():.2f}->{(W*q).sum()/W.sum():.2f}')
