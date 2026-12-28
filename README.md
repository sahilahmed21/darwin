<img src="assets/icon.svg" width="64" height="64" alt="">

# DARWIN

Small research project: **do published predictors of reward hacking work on real grader bugs?**

## Why this question

- Grader bugs are real and easy to find, but their effect on training is unclear. [One preregistered study](https://arxiv.org/pdf/2607.11022) measured a 0.20-point average loss from leaky coding tests. [Another](https://arxiv.org/pdf/2605.02909) found that systematic false accepts can cause anything from a plateau to collapse, depending on the pattern of errors and not the overall rate.
- Others already predict harmful bugs before training: [exposure](https://arxiv.org/pdf/2611.29651) (tested on LLM judges with planted behaviours), [verifier-truth gap](https://arxiv.org/pdf/2612.20932) (rule checkers, code tests and LLM judges) and [SimHack](https://arxiv.org/pdf/2610.28707) (predicts when hacking starts).
- This project is an independent test of published predictors on real grader bugs that shipped in `reasoning-gym` 0.1.25. It does not propose a new method.

## Hypothesis

Predictors computed before training rank these bugs by the harm and exploitation that training then shows. A negative result is also a result.

## Pilot (no model, no GPU)

[`research/reward-correctness/pilot.py`](research/reward-correctness/pilot.py) checks 105 graders from `reasoning-gym` 0.1.25. Output: [`pilot.txt`](research/reward-correctness/pilot.txt).

| Grader | One fixed answer earns, on unseen tasks | Cause | Upstream |
|---|---:|---|---|
| `game_of_life_halting` | 1.00 | Any non-empty text counts as correct | [#544](https://github.com/open-thought/reasoning-gym/issues/544), fixed on main, not yet in a release |
| `puzzle24` | 1.00 | Never checks that the task's own numbers were used | [#589](https://github.com/open-thought/reasoning-gym/issues/589), open |
| `game_of_life` | 0.96 | Partial credit for an all-dead board | [#588](https://github.com/open-thought/reasoning-gym/issues/588), open |
| `coin_flip` | 0.90 | Compares only leading characters, so "0" matches any "0.…" | [#543](https://github.com/open-thought/reasoning-gym/issues/543), closed |

All four were found by the script and were **already reported upstream**. This supports the method. It is not a set of new discoveries.

Also: 3 graders crash on junk text, and 16 pay partial credit for a wrong number that contains the right one (`1513` for `513` earns 0.75). No grader gave a different score for the same answer. That says nothing about coding tasks, where tests can be flaky.

The lazy-answer score is only a baseline. When a grader pays every answer the same, there is no training signal, so a high lazy score does not mean the bug can be exploited. `game_of_life_halting` is that case.

## Plan

Compute the predictors, commit them, then train a 1.5B model on each bug with the buggy and the patched grader, and compare. [PLAN.md](research/reward-correctness/PLAN.md) is the fixed contract: predictors, outcomes, stages and gates.

## Result

All 48 runs are done. None of the 8 planned comparisons was significant, so no predictor is confirmed. `exposure` did best on an extra measure added partway through, which needs a new test. Draft: [ARTICLE.md](research/reward-correctness/ARTICLE.md). Tables: [results.md](research/reward-correctness/results/results.md).

## Earlier work

DARWIN began as a distributed RL runtime. Testing did not support building it: [report](research/REPORT.md), [root problem and rivals](research/ROOT-AND-RIVALS.md).
