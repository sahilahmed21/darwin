"""Closed-loop discrete-event simulation: 64 workers, tabular softmax policy, REINFORCE with a mean baseline.
Usage: python3 scheduler_sim.py <workload|nobaseline> [seeds]. Synthetic; ranks schedulers, does not predict LLM training."""
import heapq, math, random, sys
from multiprocessing import Pool
import numpy as np

K, M, B, TRAIN, CUT, HORIZON, P_AUDIT = 8, 64, 64, .3, 2.0, 160.0, .2
# per context: success probability and median duration of actions (shallow, deep, junk)
same = lambda p, d: ([p] * K, [d] * K)
WORKLOADS = {
    'slow-success': same((.4, .8, .1), (1, 3, 1)),
    'slow-fail': same((.4, .8, .02), (1, 1.2, 6)),
    'independent': same((.4, .8, .1), (1.5, 1.5, 1.5)),
    # two actions, one shared parameter: 5 slow task families want action 0, 3 fast ones want action 1
    'conflict': ([(.9, .1, 0)] * 5 + [(.1, .9, 0)] * 3, [(3, 3, 1)] * 5 + [(1, 1, 1)] * 3),
}
TARGET = {'conflict': .55}
BARRIER = ('sync', 'firstk', 'firstk+spw', 'firstk+strat')
ASYNC = ('async-all', 'async-maxstale1', 'timeout-mask', 'timeout-mask+strat', 'timeout-zero', 'timeout-audit', 'timeout-audit-dr')

def run(job):
    wl, st, lr, seed, use_b = job
    P, med = WORKLOADS[wl]; Pa = np.array(P, float); lm = np.log(np.array(med, float)).tolist()
    tied = wl == 'conflict'; R = random.Random(seed)
    th = np.zeros((K, 3)); th[:, 2 if tied else 1] = -30 if tied else -.5
    ver, b, busy, log = 0, .4 * use_b, 0.0, []

    def policy():
        e = np.exp(th - th.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
    pi = policy(); pl = pi.tolist()
    J = lambda: float((pi * Pa).sum(1).mean())

    def draw():  # (context, action, reward, duration, length, behaviour prob, policy version)
        k = R.randrange(K); u = R.random(); x = 0; c = pl[k][0]
        while u > c and x < 2: x += 1; c += pl[k][x]
        L = math.exp(lm[k][x] + R.gauss(0, .4))
        return k, x, float(R.random() < P[k][x]), L * math.exp(R.gauss(0, .3)), L, pl[k][x], ver

    def update(batch):  # rows: context, action, signal, weight, behaviour prob, signal-is-reward
        nonlocal th, pi, pl, ver, b
        A = np.array(batch, float); k, x = A[:, 0].astype(int), A[:, 1].astype(int); r, w, p0, isr = A[:, 2:].T
        v = w * np.minimum(pi[k, x] / p0, 2) * np.where(isr > 0, r - b, r)
        E = -pi[k] * v[:, None]; E[np.arange(len(k)), x] += v
        g = np.zeros_like(th); np.add.at(g, k, E)
        if tied: g = np.tile(g.sum(0) / K, (K, 1))
        n = w[isr > 0].sum() if st.startswith('firstk') or st == 'sync' else count
        th = th + lr * g / n; pi = policy(); pl = pi.tolist(); ver += 1
        if use_b and (w * isr).sum(): b = .9 * b + .1 * (w * isr * r).sum() / (w * isr).sum()

    if st in BARRIER:
        t = 0.0
        while t < HORIZON:
            e = [draw() for _ in range(M)]; s = sorted(e, key=lambda z: z[3])
            n = M if st == 'sync' else 43; c = s[n - 1][3]; busy += sum(min(z[3], c) for z in s); s = s[:n]; w = [1.0] * n
            if st == 'firstk+spw':  # generous to the baseline: true P(latency<cutoff | length); clip 10 as in LCSB
                w = [min(10, 1 / max(1e-9, .5 * (1 + math.erf(math.log(c / z[4]) / .3 / 2 ** .5)))) for z in s]
            if st == 'firstk+strat':  # launched share / admitted share of the known task family
                L = np.bincount([z[0] for z in e], minlength=K); a = np.bincount([z[0] for z in s], minlength=K)
                w = [min(10, L[z[0]] / a[z[0]]) for z in s]
            update([(z[0], z[1], z[2], wi, z[5], 1) for z, wi in zip(s, w)]); t += c + TRAIN; log.append((t, busy, J()))
        return job, log
    h, q, seq, count, free = [], [], 0, 0.0, 0.0
    launched, done = np.ones(K), np.ones(K); mh, mr = np.ones((K, 3)), np.full((K, 3), .3)

    def push(t, kind, z):
        nonlocal seq
        heapq.heappush(h, (t, seq, kind, z)); seq += 1
    def launch(t):
        nonlocal busy
        z = draw(); end, kind = z[3], 'ok'
        if end > CUT and st.startswith('timeout'):
            if st == 'timeout-audit-dr': push(t + CUT, 'pred', z)
            if 'audit' in st and R.random() < P_AUDIT: kind = 'audit'
            else: end, kind = CUT, 'late'
        busy += end; push(t + end, kind, z)
    for _ in range(M): launch(0.0)
    while h:
        t, _, kind, (k, x, r, _, _, p0, v) = heapq.heappop(h)
        if t > HORIZON: break
        if kind != 'pred': launch(t)
        if kind in ('ok', 'late'): launched[k] += 1; done[k] += kind == 'ok'
        w = 0.0
        if kind == 'ok': w = min(10, launched[k] / done[k]) if st == 'timeout-mask+strat' else 1.0; q.append((k, x, r, w, p0, 1, v))
        elif kind == 'late' and st == 'timeout-zero': w = 1.0; q.append((k, x, 0.0, w, p0, 1, v))
        elif kind == 'audit' and st == 'timeout-audit': w = 1 / P_AUDIT; q.append((k, x, r, w, p0, 1, v))
        elif kind == 'audit':  # difference estimator: prediction for every late run, correction for audited ones
            q.append((k, x, (r - mr[k, x]) / P_AUDIT, 1.0, p0, 0, v)); mh[k, x] += 1; mr[k, x] += (r - mr[k, x]) / mh[k, x]
        elif kind == 'pred': w = 1.0; q.append((k, x, mr[k, x] - b, w, p0, 0, v))
        count += w
        if count >= B and t >= free:
            if st == 'async-maxstale1':
                q = [z for z in q if ver - z[6] <= 1]; count = len(q)
                if count < B: continue
            update([z[:6] for z in q]); q, count, free = [], 0.0, t + TRAIN; log.append((free, busy, J()))
    return job, log

if __name__ == '__main__':
    mode = sys.argv[1]; seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    C = [('slow-success', s, b) for s in ('firstk', 'timeout-mask', 'async-all') for b in (0, 1)] if mode == 'nobaseline' else [(mode, s, 1) for s in BARRIER + ASYNC]
    jobs = [(w, s, lr, i, b) for w, s, b in C for lr in (6., 24., 96.) for i in range(seeds)]
    with Pool(3) as pool: out = pool.map(run, jobs, chunksize=4)
    res = {}
    for (w, s, lr, _, b), l in out: res.setdefault((w, s, b), {}).setdefault(lr, []).append(l)
    print(f'{mode}: time/worker-seconds to target (median [IQR]), best lr of 6/24/96, {seeds} seeds')
    for (w, s, b), by in res.items():
        best = None
        for lr, ls in by.items():
            hit = [next((x[:2] for x in l if x[2] >= TARGET.get(w, .7)), (np.inf, np.inf)) for l in ls]
            t = np.array([x[0] for x in hit]); q = np.percentile(t, (25, 50, 75), method='nearest')
            row = (q[1], -np.mean([l[-1][2] for l in ls]), lr, q[0], q[2], np.percentile([x[1] for x in hit], 50, method='nearest'), np.isfinite(t).mean())
            best = min(best, row) if best else row
        print(f'  {s:20s} baseline={b} lr={best[2]:<3.0f} t={best[0]:6.1f} [{best[3]:.1f}, {best[4]:.1f}] work={best[5]:6.0f} reached={best[6]:.2f} final={-best[1]:.3f}')
