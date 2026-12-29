<img src="assets/icon.svg" width="64" height="64" alt="">

# DARWIN

[![check](https://github.com/sahilahmed21/darwin/actions/workflows/check.yml/badge.svg)](https://github.com/sahilahmed21/darwin/actions/workflows/check.yml)

Can you tell which grader bugs a model will exploit before you train it? This repository tests four pre-training checks on eight real grader bugs that shipped in `reasoning-gym` 0.1.25, with 48 GRPO training runs.

**Result: no check is confirmed.** None of the 8 planned comparisons was significant. With only 8 bugs, that means "not confirmed", not "they do not work".

| | |
|---|---|
| **A real bug can replace the task** | `coin_flip` reached 82% to 86% correct with the fixed grader. With the released one it fell to 7% to 8%, and about 92% of its answers were just "0". |
| **A bug is not always exploited** | `puzzle24` pays full marks for one fixed answer. No run learned it. |
| **The best lead needs a new test** | `exposure`, how often the untrained model is already paid by the bug, reached a rank correlation of 0.826 (p = 0.017). That was on a measure added after seeing part of the data, and it does not survive correction. |
| **A published rule missed the worst bug** | The verifier-truth `gap` rated `coin_flip` as safe. |

![Accuracy lost to each bug](research/reward-correctness/results/harm.png)

Small study: one 1.5B model, 30 steps, 3 seeds. The strict graders that measure real accuracy were written and checked by an AI agent, not a person.

- [Article](research/reward-correctness/ARTICLE.md): the short version, with limits
- [Results](research/reward-correctness/results/results.md): every table, rebuilt from the runs in CI
- [Experiment contract](research/reward-correctness/PLAN.md): predictors, outcomes and stages set before training, and a log of all 19 changes
- [Hand check of the strict graders](research/reward-correctness/truth_check.md)

## How it works

Each bug is trained twice, with the grader as released and with the smallest fix for that one bug. A third, strict grader measures real accuracy and is never used as a reward.

```
pairs.py -> sample.py -> predictions.json -> train.py -> runs/ -> analyze.py -> results/
graders     untrained    frozen before       GRPO, 8 bugs x        correlations
            model        training            2 graders x 3 seeds   and charts
```

## Layout

| Path | What it is |
|---|---|
| [research/reward-correctness/](research/reward-correctness/) | The study: code, tests, 48 run files and results |
| [pilot.py](research/reward-correctness/pilot.py), [pilot.txt](research/reward-correctness/pilot.txt) | Scan of 105 graders for answers that are wrong but paid. The four worst were already reported upstream: [#543](https://github.com/open-thought/reasoning-gym/issues/543), [#544](https://github.com/open-thought/reasoning-gym/issues/544), [#588](https://github.com/open-thought/reasoning-gym/issues/588), [#589](https://github.com/open-thought/reasoning-gym/issues/589) |
| [research/REPORT.md](research/REPORT.md), [research/ROOT-AND-RIVALS.md](research/ROOT-AND-RIVALS.md) | Where DARWIN started: a distributed RL runtime that testing did not support building |
| [research/experiments/](research/experiments/) | Simulations behind that decision |

## Reproduce

Python 3.12. The tests and the analysis need no GPU:

```sh
cd research/reward-correctness
pip install -r requirements.txt
python -m pytest -q
python analyze.py --predictions predictions.json --runs runs --out /tmp/out
diff results/results.md /tmp/out/results.md
```

Training ran on free Kaggle T4 GPUs through [`kaggle_job.py`](research/reward-correctness/kaggle_job.py). The raw model answers are not in the repository, so [`describe.py`](research/reward-correctness/describe.py), which counts the most common answers, needs a fresh set of runs.

## Prior work

This is an independent test, not a new method. The checks come from or build on [exposure](https://arxiv.org/abs/2611.29651) and the [verifier-truth gap](https://arxiv.org/abs/2612.20932). Related: [SimHack](https://arxiv.org/abs/2610.28707), on when hacking starts, and studies of [leaky coding tests](https://arxiv.org/abs/2607.11022) and [systematic false accepts](https://arxiv.org/abs/2605.02909).

## Licence

[MIT](LICENSE)
