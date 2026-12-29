# DARWIN: late rollouts, failures and learning

24 December 2026. Can infrastructure decisions (late rollouts, timeouts, retries) distort reinforcement learning, and is a runtime worth building to correct it? A later test found the damage too small to justify the runtime: see [ROOT-AND-RIVALS.md](ROOT-AND-RIVALS.md). The study that replaced it is in [reward-correctness/](reward-correctness/).

## 1. Summary

The proposal was to audit a random sample of late rollouts to make asynchronous RL faster.

1. **The basic effect is real, and already published.** The numbers in the original proposal reproduce. The NeurIPS 2026 LCSB work already formalizes the bias and corrects it with inverse-probability weights.
2. **Audits gave no robust speed-up.** In a closed-loop simulation with tuned step sizes, audits roughly tied with the simplest asynchronous design: accept every rollout, however late. Audits did beat silent dropping, and they reached the target in most or all seeds of every workload, where "drop" and "count as failure" each failed completely somewhere.
3. **Leading runtimes already avoid the simple form of the bias.** AReaL and SkyRL limit work at *admission* and then train on late rollouts. Bias enters through deadlines, masking, cancellation and retries.
4. **Failure handling is the stronger gap.** On 1,068 real agent traces, a simulated failure rate of 0.1 per hour moves the measured pass rate from 0.504 to 0.532 if failed members are dropped, and to 0.571 if whole groups are dropped. Whole-group dropping is a documented production rule.
5. **Regenerating a crashed attempt from scratch is not a neutral retry.** It favours short attempts exactly as much as dropping does. DeepSeek-V4 states this for token generation.

## 2. The problem

A policy proposes attempt *i*. The system decides whether its result reaches the optimizer. Let `α_i` be the probability that it does. The learner then trains on `p(τ)·α(τ)/Z` instead of `p(τ)`. Scheduling changes learning exactly when `α` is correlated with the gradient contribution `g`.

Two questions decide the answer:

- **What is the estimand?** If "solve it within 3 hours" is part of the task, a timeout is an observed failure and nothing is missing. If the deadline exists only to keep the trainer busy, the outcome is censored. The same event needs opposite treatment.
- **Which selection is happening?** Section 3 shows that action-level and task-level selection behave differently.

## 3. Fundamentals

### 3.1 When an audit is worth it

`N` attempts start and `D` are late. Audit `m` of them at random and give each the weight `D/m`. The estimate is unbiased for the cohort, with error variance

```
(D/N)² · (1 − m/D) · S²_D / m        S²_D = variance of g among late attempts
```

Dropping has almost no variance but a fixed bias. So **audit only when bias² exceeds that variance**. For N=1024, D=256, m=32 the formula gives an RMSE of about 0.014, matching the simulated 0.0141.

| Strategy (2,000 trials) | Proposal RMSE | Reproduced RMSE | Reproduced wrong sign |
|---|---:|---:|---:|
| First 768, correlated | 0.06351 | 0.06367 | 85.75% |
| 768 + 32 audits, correlated | 0.01096 | 0.01085 | 0.10% |
| Random 800, correlated | 0.00582 | 0.00577 | 0% |
| First 768, independent | 0.00620 | 0.00652 | 0% |
| 768 + 32 audits, independent | 0.01449 | 0.01415 | 0.25% |

I calibrated the unstated duration shift to match the proposal's mean, so this confirms consistency rather than an independent replication. The proposal compares equal *counts*. In worker-seconds, 768 + 32 audits cost 2,443 against 3,000 for running everything, a 19% saving.

### 3.2 A baseline removes one kind of sign flip, not the other

With two actions, the expected update for the better, slower action is proportional to

```
α_deep·(r_deep − b) − α_shallow·(r_shallow − b)
```

- With `b = 0` it goes negative when `α_shallow·r_shallow > α_deep·r_deep`. This is LCSB's preference-flip condition.
- With `r_shallow ≤ b ≤ r_deep`, both terms help. Selection slows learning but cannot reverse it.

The simulation agrees: first-K without a baseline ended at reward 0.406, and with one at 0.775 (maximum 0.80).

**Task-level selection is different.** If slow and fast task families pull a *shared* parameter in opposite directions, a baseline does not help. First-K ended at 0.446 and masking at 0.410, against 0.599 for the unbiased methods. Because the task family is known at launch, reweighting by launched share over admitted share fixes this without any audit.

This does not contradict LCSB, which reports PPO losses. Slower learning and shared parameters can both produce those losses.

### 3.3 Retry is a statistical operation

With crash hazard `h` per second, an attempt of duration `d` survives with probability `e^(−h·d)`. Regenerating until something survives samples from `p(τ)·e^(−h·d)/Z`, which is the same distribution as dropping crashed attempts.

At h=0.2 the share of "deep" attempts fell from 0.499 to 0.396 (theory 0.400). Weighting by `e^(h·d)` restored it to 0.495. At h=0.5 the effective sample size was only 34%, so weighting is a fallback. The real fix is to **resume or replay the same attempt**.

## 4. Existing systems

### 4.1 Source code

| System, commit | Behaviour | Consequence |
|---|---|---|
| AReaL `050f6f8` | [`StalenessManager.get_capacity`](https://github.com/inclusionAI/AReaL/blob/050f6f807c9ec4f93fac05b971b300ee09cd525e/areal/infra/staleness_manager.py#L79) admits `(max_staleness + version + 1)·batch − (accepted + running)` | The gate acts before the outcome is known, so it does not select on duration |
| AReaL | [`_policy_version_loss_mask`](https://github.com/inclusionAI/AReaL/blob/050f6f807c9ec4f93fac05b971b300ee09cd525e/areal/trainer/ppo/actor.py#L1564) masks old tokens; `mask_stale_tokens` [defaults to False](https://github.com/inclusionAI/AReaL/blob/050f6f807c9ec4f93fac05b971b300ee09cd525e/areal/api/cli_args.py#L3637) | If enabled, it selects against early tokens of long attempts |
| SkyRL `b2371a3` | [`_AsyncStalenessManager`](https://github.com/NovaSky-AI/SkyRL/blob/b2371a317c5e148ff3df6f5e21fafa74c15231fd/skyrl/train/fully_async_trainer.py#L141) uses the same rule. A too-stale group is [logged and still trained](https://github.com/NovaSky-AI/SkyRL/blob/b2371a317c5e148ff3df6f5e21fafa74c15231fd/skyrl/train/fully_async_trainer.py#L1252) | "Accept late" is the baseline to beat |
| SkyRL | Saves consumed and filtered task IDs for resume | Prior art for deduplication |

I read these paths but did not run either system. I also cloned prime-rl and verl but did not trace them far enough to make claims.

### 4.2 Prior work and what is left

| Source | What it settles | What it leaves |
|---|---|---|
| [LCSB, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148493) ([slides](https://neurips.cc/media/neurips-2026/Slides/148493.pdf)) | Selection bias in discard-style rollouts. Weighting recovers 44.1% to 66.9% on GSM8K, against 68.4% on-policy | GRPO, recycled rollouts and variables other than length are listed as untested. Needs `α > 0`; effective sample size falls below 0.15 under heavy truncation |
| [Applied Compute](https://www.appliedcompute.com/research/staleness-in-fully-async-rl) | Queue-drop is about length-neutral in steady state (trained mean 1403 vs 1404 sampled). Dropping by staleness is not (1229 vs 1401) | Asks which other properties correlate with generation time |
| [Precog-RM](https://arxiv.org/pdf/2610.19614) | Ends rollouts early on a predicted outcome while forcing 4 per group (25%) to finish. Closest to the audit idea | I found no inverse-probability weighting in its text |
| [DeepSeek-V4 §5.2.3](https://arxiv.org/pdf/2606.19348) | Regeneration causes length bias; a token log or a fixed seed fixes it | Covers generation, not stateful tool environments |
| [K2-Horizon](https://arxiv.org/pdf/2611.21003) | Drops a *whole group* if any member fails, because failures correlate with long or tool-heavy episodes | I found no figure for the resulting shift in task mix |
| [Belayer](https://arxiv.org/pdf/2608.14635) | Checkpoints environment and context together; warns that replaying non-idempotent actions is unsafe | A recovery system, not an estimator |
| [Chhabra, AAAI Symposium](https://ojs.aaai.org/index.php/AAAI-SS/article/view/43517) | Treats infrastructure failure as censoring in agent *evaluation* (search summary only; I could not open the text) | Training |
| [DORA](https://arxiv.org/pdf/2604.26256) | Its staleness gap was selection by difficulty and vanished once stratified | Shows bias and staleness are easy to confuse |

**Novelty:** I found no paper that measures how failure-handling rules change RL *training* and separates the task-mix effect from the within-group effect. My search was limited. Absence of a hit is not proof.

## 5. Experiments

### 5.1 Real traces

Data: [Mercor's 1,068 Terminal-Bench 2.1 trajectories](https://huggingface.co/datasets/mercor/ApexAgentsRecipe-TBench2_1-EvalTraces), analysed by [Union.ai](https://www.union.ai/blog-post/rl-recipe-what-the-traces-say). My recount gives 981 hours and 209 runs at the limit; theirs gives 969 and 207. The small gap probably comes from a different duration field.

| Run time | Runs | Pass rate | Agent-hours |
|---|---:|---:|---:|
| 0–5 min | 218 | 86.2% | 11 |
| 5–60 min | 563 | 54.9% | 185 |
| 60–120 min | 56 | **57.1%** | 75 |
| 120–178 min | 22 | 22.7% | 56 |
| at the 3 h limit | 209 | **1.9%** | **654** |

The tail is not uniform. Cutting at 30 minutes loses real successes. Cutting at 2 hours loses very few.

Effect of a 2-hour cutoff on the estimated pass rate (truth 0.504):

| Rule | Hours used | Error |
|---|---:|---:|
| Drop late runs | 75% | +0.128 bias |
| Count late runs as failures | 75% | −0.008 bias |
| Audit 10% of late runs | 77% | 0.0084 RMSE |
| Run a random 77% of attempts in full | 77% | 0.0083 RMSE |
| Audit 25% of late runs | 81% | 0.0048 RMSE |

A well-chosen deadline counted as failure is about as good as a small audit here, and simpler. But knowing the deadline is safe requires running the tail, which is what an audit does.

With a reward baseline, the best audit rate improved variance × cost by only 0.2–9% over running everything. Without a baseline it was 15–25%. Those rates were chosen on the same data, so they are optimistic.

### 5.2 Failure rules on the same traces

| Hazard | Drop failed member | Drop whole group of 3 | Slowest-quarter tasks' share, group rule |
|---|---:|---:|---:|
| none | 0.504 | 0.504 | 25% |
| 0.05/h | 0.518 | 0.541 | 19% |
| 0.10/h | 0.532 | 0.571 | 14% |
| 0.25/h | 0.567 | 0.629 | 6% |

Dropping the group protects the within-group baseline, as K2-Horizon intends. The price is a larger shift in *which tasks* are trained. Failures here are simulated with a constant hazard. This measures distribution shift, not trained-model quality.

### 5.3 Closed-loop scheduling

64 workers, REINFORCE with a mean baseline, best of three step sizes, 24 seeds. Cells show median simulated time to target, with the interquartile range.

| Strategy | Slow successes | Slow failures | Independent | Task conflict |
|---|---:|---:|---:|---:|
| Synchronous | 20.9 [16.5–24.2] | 30.6 [27.8–34.7] | 11.5 [9.8–15.4] | 16.1 [8.5–20.1] |
| **Async, accept all** | **8.9 [6.4–13.5]** | 7.9 [6.3–8.2] | **5.9 [4.4–6.4]** | 10.7 [8.9–13.1] |
| Async, drop stale | 10.4 [7.3–14.9] | 8.3 [6.3–9.9] | 6.3 [4.4–8.1] | 17.4 [9.5–21.4] |
| First-K + length weighting | 26.0 [21.4–32.2] | 9.5 [6.4–11.0] | 8.4 [6.3–13.1] | **6.7 [3.7–7.0]** |
| Timeout, drop | 41.4 [25.9–53.2] | 7.1 [5.7–8.2] | 6.7 [5.1–8.3] | **never** |
| Timeout = failure | **never** | **5.1 [5.0–6.4]** | 6.7 [5.4–12.6] | **never** |
| Timeout + 20% audit | 10.3 [8.4–23.8] | 7.3 [6.1–9.7] | 5.9 [5.7–7.7] | 9.0 [7.2–20.7] |

- An earlier run limited to step sizes 2 and 6 showed audits reaching the target in 24–32% less time than accept-all on the two slow workloads. **That lead mostly disappeared after tuning.** Any future claim must tune every baseline.
- The best step size was usually the largest tried, so rankings remain provisional.
- In slow-success, 8% of audit seeds missed the target. Accept-all never missed.
- The First-K weighting baseline used the true retention probability, which favours it.

### 5.4 Crash consistency

I enumerated every crash schedule with zero, one or two crashes across 23 points (277 schedules).

| Commit order | Schedules with a duplicated batch | Schedules with a lost batch |
|---|---:|---:|
| Checkpoint, then mark consumed | 86 | 0 |
| Mark consumed, then checkpoint | 0 | 86 |
| One atomic commit | 0 | 0 |
| Consumed set stored *inside* the checkpoint | 0 | 0 |

The last option needs no transaction across storage systems. The model assumes that writing one checkpoint is atomic, so write to a temporary file, sync, then rename.

### 5.5 Group-normalised rewards

Weighting a group ratio is not exactly unbiased. Dropping the slowest 4 of 16 gave a gradient bias of −0.0084. One weighted audit per group reduced it to −0.0003 ± 0.0006.

## 6. Limits

- All learning results are toy simulations. No language model was trained.
- Trace durations are capped at 3 hours, come from evaluation rather than training, and cover 89 tasks. There are three runs per task and set, so rows are not independent.
- I read the LCSB abstract and slides, not a full paper. StaleFlow, SortedRL and Sandman were checked only from search summaries. For the other papers I read only the passages relevant here.
- Failure hazards in §5.2 are illustrative. I have no measured production rate.

## Reproduce

Needs NumPy; `traces.py` downloads about 2 MB from Hugging Face. Recorded outputs are in `experiments/results/`.

```
cd research/experiments
python3 gradient.py
python3 traces.py
python3 recovery.py
python3 scheduler_sim.py slow-success 24   # also: slow-fail, independent, conflict, nobaseline
```
