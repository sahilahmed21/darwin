# DARWIN: what failure rules optimise, and related work

25 December 2026. Extends [REPORT.md](REPORT.md).

**Result: the runtime was not built.** The example in §2.4 was built to expose the mechanism. On 120 random problems with shared parameters (`experiments/worth_it.py`), the damage at realistic failure rates was small, and simple failure labels removed nearly all of it.

| Infra / policy failure rate | Score 0 | Drop member | Drop group | Labels, 10% wrong |
|---|---:|---:|---:|---:|
| 3% / 3% | 0.04 | 0.02 | 0.07 | 0.00 |
| 7% / 10% | 0.16 | 0.20 | 0.37 | 0.00 |
| 20% / 3% | 2.05 | 0.05 | 0.81 | 0.13 |
| 20% / 20% | 1.62 | 0.91 | 1.55 | 0.32 |

Mean true reward lost, in percentage points. Synthetic, exact gradients, no sampling noise. No published language-model ablation was found.

## 1. The problem

**When an attempt does not finish, the system must decide how much of that is the policy's fault. Every timeout, mask, retry and drop rule is a hidden answer to that question, and the answer becomes part of what the policy is trained to do.**

Scheduling bias, length bias, retry bias and masking bias are all cases of this. It is a *credit assignment* problem that sits in infrastructure code.

The clearest evidence that it is unsolved: major frameworks blame opposite parties for the same event. NeMo-RL lists `agent_timeout` among failures the policy causes. A torchtitan pull request treats agent timeouts as infrastructure failures.

## 2. Theory

### 2.1 Setup

For one task, attempt `τ` has reward `R` if it finishes. It survives infrastructure faults with probability `α_x(τ)` and faults it caused itself with probability `α_n(τ)`. Let `α = α_x·α_n`, `Z = E[α]` and `J_s = E[R | survived]`.

The correct objective is `E[α_n·R]`: the policy answers for its own crashes and not for ours.

### 2.2 What each rule really optimizes

| Rule | Expected update direction | Hidden objective | Credit for surviving |
|---|---|---|---|
| Score failures 0 | `Z∇J_s + J_s∇Z` | `E[α·R]` | Full, including for our faults |
| Mask the loss, keep the 0 in the group mean | `Z∇J_s + (1−Z)·J_s∇Z` | No single objective in general | Partial; vanishes when failures are rare |
| Drop the failed member | `∇J_s` | `E[R given survived]` | **None** |
| Drop the whole group | `∇J_s` | `E[R given survived]` | **None** |
| Regenerate until one survives | `∇J_s` | `E[R given survived]` | **None** |
| Resume or replay, infrastructure faults removed | `∇E[α_n·R]` | **The correct one** | Exactly the policy's share |

The first four rows were checked by exact enumeration of every group outcome: cosine 1.000000 with the formula. The group-drop result also holds with standard-deviation normalization for 0/1 rewards. The regeneration row follows from the same distribution argument as REPORT §3.3.

Assumptions: independent members, one policy version, and a zero-mean group advantage.

### 2.3 Three consequences

**A. Dropping the whole group does not remove the bias it is meant to remove.** K2-Horizon drops the group because surviving members "would yield a biased baseline". But member drop and group drop push in the *same* expected direction within a task. Group drop differs by weighting each task by about `Z^G`, so failure-prone tasks fade out of training, and it discards good data.

**B. Dropping gives the policy no reason to avoid crashing.** An action that succeeds 90% of the time *when it survives* beats an 80% action, even if it crashes most of the time.

**C. Scoring 0 has a worst case we control. Dropping does not.** For a policy free to choose per task, let `h` be the infrastructure loss rate of the truly best action, and let `T` be true value. Scoring 0 picks `a'` with `α_x(a')·T(a') ≥ (1−h)·T(best)`, so its regret is at most `h·T(best)`. Dropping ranks actions by `E[R | survived]`, which ignores `α_n`. Its regret is at most the crash rate of the action it ends up choosing, times `T(best)`. That limit is weak because the rule itself does nothing to keep the crash rate low, so regret can approach the full value.

The two limits are symmetric: scoring 0 is exposed to *our* failure rate, which we can measure and reduce. Dropping is exposed to the *learned policy's* failure rate, which training can raise. If policy-caused failures stay rare, dropping does little harm.

### 2.4 Test

Three actions with true values: safe 0.60, crashy 0.36 (0.90 when it survives, policy's fault), long 0.80 (infrastructure sometimes kills it). 24 seeds, groups of 8, 400 updates. Cells show the true reward of the learned policy.

| Rule | 2% infra loss | 10% | 30% | 50% |
|---|---:|---:|---:|---:|
| Score 0 | **0.800** | **0.799** | 0.601 | 0.600 |
| Drop member | 0.362 | 0.362 | 0.362 | 0.363 |
| Drop group (still converging) | 0.463 | 0.476 | 0.518 | 0.546 |
| Mask loss, keep 0 in mean | 0.751 | 0.792 | 0.797 | 0.522 |
| Blame assigned correctly | 0.800 | 0.800 | 0.800 | 0.799 |
| Blame, 30% of labels wrong | 0.799 | 0.799 | 0.799 | 0.795 |
| Replay on healthy machines | 0.800 | 0.800 | 0.800 | 0.800 |

On 100,000 random five-action problems the worst regret at 10% infrastructure loss was 0.087 for scoring 0 and 0.872 for dropping.

**Practical rules**

- If infrastructure loss is low, score 0. It is simple and the damage is bounded.
- If it is high, fix attribution. Even imperfect blame did well here.
- Drop only when the policy cannot influence the failure.

**Limits:** I built this example to expose the mechanism, and it includes a tempting crash-prone action. If no failure is ever the policy's fault, dropping has zero regret and scoring 0 is the worse rule. A language model shares parameters across tasks and need not reach these fixed points.

## 3. What practitioners are seeing

| Source | Observation | What it shows |
|---|---|---|
| [Marin #13681](https://github.com/marin-community/marin/issues/13681) | Failed timeouts masked, passing timeouts trained: 9,268 against 2,784 over 200 steps. In one environment, trained reward read 0.68 against 0.41 if all were graded | Masking *by outcome* inflates reward |
| Same | On paired tasks, timeouts rose from 15.8% to 35.4% while generation slowed | Infrastructure speed leaks into the training signal. This is **not** evidence that the policy gamed the mask |
| [torchtitan PR #243](https://github.com/felipemello1/torchtitan/pull/243) | 19% of rollouts hit the limit after a slowdown. Separately, of 409 harness exits in another run, 204 were the agent's own `pkill -f` and 124 were the agent ending its terminal | One label mixes policy and infrastructure faults |
| [NeMo Gym fork PR #11](https://github.com/nicolo-domyn/Gym/pull/11) | Never mask what the policy controls, or the model learns that running out the clock beats a wrong answer | Consequence B is known qualitatively |
| [Harbor RFC #3508](https://github.com/harbor-framework/harbor/issues/3508) | Wall-clock limits mix capability with serving speed; proposes token and turn budgets | The clock itself is part of the problem |

**My check on the Terminal-Bench traces.** Among 397B runs stopped at the same 3-hour limit, tokens generated ranged from about 70,000 (10th percentile) to 208,000–252,000 (90th). An equal clock did not mean equal effort. Slow tools explain some of that.

I also considered the jump in errored 35B runs after RL (3 to 18) as evidence for consequence B. It is not usable: the two sets were served by different providers.

## 4. Related problems in other fields

| Field | Their version | What DARWIN can borrow |
|---|---|---|
| RL theory | [Pardo et al., ICML 2018](https://arxiv.org/abs/1712.00378): is a time limit part of the task or only a training device? | The closest ancestor. It covers clocks, not faults |
| Clinical trials | [ICH E9(R1)](https://arxiv.org/pdf/2006.03105): name how each "intercurrent event" is handled before analysis | Vocabulary: score 0 is "composite", resume is "hypothetical", dropping resembles analysing survivors only |
| Survey statistics and survival analysis | Inverse-probability weighting; informative censoring | Weights need a known, non-zero inclusion probability |
| Federated learning | [FedBuff](https://arxiv.org/pdf/2106.06639) and [straggler studies](https://arxiv.org/pdf/2403.09086): keeping only the fastest clients biases the model | Same first-K problem, studied years earlier |
| MDP theory | A constant chance of dying per step acts like a discount factor | Scoring crashes 0 quietly adds discounting, so it favours short solutions |
| Operating systems | CPU time is billed separately from wall time | Bill the policy only for what it controls |

## 5. Related work

### 5.1 How frameworks assign blame

| System | Rule found | Gap |
|---|---|---|
| [NeMo-RL `dcaba54`](https://github.com/NVIDIA-NeMo/RL/blob/dcaba545448b/nemo_rl/experience/rollouts.py#L463) | Default `exclude_infra`: masked rows count in group statistics only if their failure kind is on a hand-written policy-fault list | Closest prior work. Blame comes from a label, not a measurement |
| [SkyRL `b2371a3`](https://github.com/NovaSky-AI/SkyRL/blob/b2371a317c5e148ff3df6f5e21fafa74c15231fd/skyrl/integration/harbor/masking.py#L14) | Any error masks the whole group. Timeouts mask the group at 25% or more of its trials, otherwise only themselves | Threshold rule; the hidden objective changes at 25% |
| [K2-Horizon](https://arxiv.org/pdf/2611.21003) | Drop the group on any failure; truncated samples count in the mean with their loss masked | Consequence A |
| prime-rl `289ed8c` | Skips traces that errored or were dropped | No credit for surviving |
| torchtitan PR | Drop errored members if at least 2 remain; its author notes this can hide policy-caused failures | Consequence B, acknowledged |
| slime `7acc881`, coding example | Aborted sample gets reward 0 and zero loss | Example code, not a framework-wide rule |
| AReaL `050f6f8` | A workflow returns `None` to reject a trajectory | Left to the user |

### 5.2 Research

| Group | Work | Relation |
|---|---|---|
| **Staleness** | [StaleFlow](https://arxiv.org/pdf/2601.12784), [PACE](https://arxiv.org/pdf/2609.36830), [GMC-GRPO](https://arxiv.org/pdf/2610.01896), [VCPO](https://arxiv.org/pdf/2602.17616), [SAT](https://arxiv.org/pdf/2607.18722), [BRACE](https://arxiv.org/pdf/2609.09783), [S·η scaling](https://arxiv.org/pdf/2607.01083), [RAC](https://arxiv.org/pdf/2606.27580) | Crowded area. GMC-GRPO explicitly excludes systems that filter by completion time |
| **Recovery** | [Belayer](https://arxiv.org/pdf/2608.14635), [RobustRL](https://arxiv.org/pdf/2512.22492), DeepSeek-V4 | Strong engineering that makes failures rarer. They do not decide blame |
| **Sandboxes** | [Sandman](https://arxiv.org/pdf/2610.39711), DSec, [infrastructure tax](https://arxiv.org/pdf/2607.01415) | Scale and latency. Cannot be matched on a laptop |
| **Selection** | LCSB, [Parity Replay](https://arxiv.org/pdf/2612.00739), Chhabra | LCSB covers latency, Parity Replay covers filtered logs, Chhabra covers evaluation |
| **Attribution** | [CausalLoss-Fin](https://arxiv.org/pdf/2609.25960), [Causal Agent Replay](https://arxiv.org/pdf/2606.08275) | Closest in method. The first separates infrastructure from decision loss by replay, in a simulated finance benchmark. Neither appears to feed blame into a training update |

**What looks open:** (1) a formal account of the objective behind each failure rule, (2) blame *measured* at runtime by replay, and (3) feeding that into the update. Several searches found no paper joining these. Practitioners are moving quickly, so the window may be short.

## 6. Reading depth

- **Read in full or nearly so:** the Applied Compute post, LCSB slides, Union.ai post, torchtitan and NeMo Gym threads, and the cited code paths.
- **Abstract plus targeted passages:** Belayer, RobustRL, PACE, GMC-GRPO, StaleFlow, SortedRL, Sandman, BRACE, RAC, VCPO, SAT, S·η scaling, ROLL Flash, K2-Horizon, DeepSeek-V4, Parity Replay, CausalLoss-Fin, Pardo.
- **Search summary only:** FedBuff and the straggler study, ICH E9(R1) sources, Causal Agent Replay, Chhabra, DSec.

Reproduce §2: `python3 experiments/failure_rules.py` (about 35 seconds). Output: `experiments/results/failure_rules.txt`.
