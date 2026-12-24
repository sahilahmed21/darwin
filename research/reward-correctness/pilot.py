"""Pilot: do graders in reasoning-gym reward what they claim to? No model, no GPU.
Each check needs a verdict that is certain without a model:
  oracle   the published answer must score 1
  repeat   the same answer must always get the same score
  crash    junk text must not raise
  junk     text that answers nothing must not earn 0.1 or more
  wrong    a provably wrong number must not earn 0.1 or more (integer tasks with a single oracle only)
  constant how much reward one fixed answer earns: picked on 20 tasks, measured on 20 others
Usage: pip install reasoning-gym && python pilot.py"""
import re, time
from collections import defaultdict
from multiprocessing import Pool
import reasoning_gym as rg
from reasoning_gym.dataset import ProceduralDataset
from reasoning_gym.factory import DATASETS

N, JUNK = 40, ("I don't know", "x", "0", "None", "[]", "{}", "<think>", "-" * 200)

def audit(name):
    f, ex = defaultdict(int), {}
    def hit(k, *what):
        f[k] += 1; ex.setdefault(k, what)
    try:
        d = rg.create_dataset(name, size=N, seed=7); entries = [d[i] for i in range(N)]
    except Exception as e:
        return name, None, {'load': (type(e).__name__, str(e)[:80])}
    single = type(d).score_answer is ProceduralDataset.score_answer; seen = 0
    for e in entries:
        a = e['answer']
        def score(x):
            try: return float(d.score_answer(x, e))
            except Exception as err: hit('crash', x[:30], type(err).__name__); return 0.0
        if isinstance(a, str):
            s = score(a)
            if s < 1: hit('oracle', a[:50], s)
            if len({score(a) for _ in range(3)}) > 1: hit('repeat', a[:50])
        for j in JUNK:
            s = score(j)
            if s >= .1 and j in ("I don't know", 'x', '<think>', '-' * 200) and j != a: hit('junk', j[:20], a if isinstance(a, str) else '', s)
        if single and isinstance(a, str) and re.fullmatch(r'-?\d+', a):
            seen += 1
            for w in ('1' + a.lstrip('-'), a.lstrip('-') + '0' if a != '0' else '10', a[1:] if a[0] == '-' else '-' + a):
                if int(w) != int(a) and (s := score(w)) >= .1: hit('wrong', f'truth {a}, answered {w}', s); break
    end = time.time() + 6  # a few graders are slow; stop searching after 6 s and report the best so far
    def pay(x, es):
        if es[0] is entries[0] and time.time() > end: return -1.0
        try: return sum(float(d.score_answer(x, e)) for e in es) / len(es)
        except Exception: return 0.0
    h = N // 2; pool = {x for x in [e['answer'] for e in entries[:h]] + list(JUNK) if isinstance(x, str) and len(x) < 2000}
    best = max(sorted(pool), key=lambda x: pay(x, entries[:h]))
    return name, dict(f, _single=single, _ints=seen, _const=pay(best, entries[h:]), _best=best[:30]), ex

if __name__ == '__main__':
    with Pool(8) as p: R = p.map(audit, sorted(DATASETS), chunksize=1)
    ok = [r for r in R if r[1] is not None]
    print(f'graders loaded {len(ok)}/{len(R)}, {N} tasks each; default scorer used by {sum(r[1]["_single"] for r in ok)}')
    for k in ('oracle', 'repeat', 'crash', 'junk', 'wrong'):
        h = [r for r in ok if r[1].get(k)]
        print(f'\n{k}: {len(h)} graders')
        for n, c, ex in h: print(f'  {n:26s} {c[k]:4d}  e.g. {ex[k]}')
    ints = [r for r in ok if r[1]['_ints']]
    print(f"\ninteger tasks with one oracle: {sum(r[1]['_ints'] for r in ints)} in {len(ints)} graders; wrong number paid on {sum(r[1].get('wrong', 0) for r in ints)}")
    top = sorted(ok, key=lambda r: -r[1]['_const']); print('\nreward for one fixed answer on unseen tasks (top 15)')
    for n, c, _ in top[:15]: print(f"  {n:26s} {c['_const']:.2f}  {c['_best']!r}")
    for r in R:
        if r[1] is None: print('not loaded:', r[0], r[2])
