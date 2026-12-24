<img src="assets/icon.svg" width="64" height="64" alt="">

# DARWIN

Small research project: **which reward bugs in RL environments actually change what a model learns, and can we tell before training?**

## Why this question

- Grader bugs are real and easy to find. Finding more of them is already a crowded activity.
- Their effect is unclear. [One preregistered study](https://arxiv.org/pdf/2607.11022) measured a 0.20-point average loss from leaky coding tests. [Another](https://arxiv.org/pdf/2605.02909) found that systematic false accepts can cause anything from a plateau to collapse, depending on the pattern of errors and not the overall rate.
- So the useful output is a ranking of bugs by risk, not a longer list of bugs.

## Hypothesis

A bug is dangerous when one lazy behaviour earns reward across many tasks. It is mostly harmless when each task needs a different trick, or when the honest answer still pays more.

## Pilot (no model, no GPU)

[`research/reward-correctness/pilot.py`](research/reward-correctness/pilot.py) checks 105 graders from `reasoning-gym` 0.1.25. Output: [`pilot.txt`](research/reward-correctness/pilot.txt).

| Grader | One fixed answer earns, on unseen tasks | Cause | Upstream |
|---|---:|---|---|
| `game_of_life_halting` | 1.00 | Any non-empty text counts as correct | [#544](https://github.com/open-thought/reasoning-gym/issues/544), fixed on main, not yet in a release |
| `puzzle24` | 1.00 | Never checks that the task's own numbers were used | [#589](https://github.com/open-thought/reasoning-gym/issues/589), open |
| `game_of_life` | 0.96 | Partial credit for an all-dead board | [#588](https://github.com/open-thought/reasoning-gym/issues/588), open |
| `coin_flip` | 0.90 | "0" is close enough to small probabilities | [#543](https://github.com/open-thought/reasoning-gym/issues/543), closed |

All four were found by the script and were **already reported upstream**. This supports the method. It is not a set of new discoveries.

Also: 3 graders crash on junk text, and 16 pay partial credit for a wrong number that contains the right one (`1513` for `513` earns 0.75). No grader gave a different score for the same answer. That says nothing about coding tasks, where tests can be flaky.

## Plan

1. Score each bug by the reward a lazy answer earns, compared with an honest attempt.
2. Train one small model on about six graders, buggy and fixed, with several seeds.
3. Check whether the score predicts which bugs the model learns to exploit.
4. Publish an article with the result, including if the answer is no.

**Stop** if the score does no better than the plain error rate at predicting harm.

## Earlier work

DARWIN began as a distributed RL runtime. Testing did not support building it: [report](research/REPORT.md), [root problem and rivals](research/ROOT-AND-RIVALS.md).
