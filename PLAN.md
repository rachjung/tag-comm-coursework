# Project plan (written 2026-12-02, before main experiments)

## Source
TAG (Paolo et al., arXiv:2502.15425). Code: GPaolo/TAG_Framework, commit 9807bb3.
My repository: rachjung/tag-comm-coursework. Environment: Simple Spread, 4 agents, 3-level PPO (3PPO).

## Coursework task
In the paper, 3PPO-comm (autoencoder messages trained to reconstruct observations) performs worse than 3PPO with identity messages on Simple Spread. The authors suggest performance-related communication training as future work. Why does learned communication hurt, and can a task-related training signal help?

## Hypotheses
H1: Adding a reward-prediction term to the autoencoder loss gives higher final reward than reconstruction-only 3PPO-comm, by more than the across-seed 95% CI, under matched budgets.
H2 (alternative explanation): the weakness is caused by message drift (the autoencoder keeps changing while PPO trains on stored messages). Freezing the autoencoder after a warm-up gives higher final reward than the reconstruction-only arm, by more than the 95% CI. Falsified if intervals overlap. A null result will be reported.

## Arms (5 seeds each: 10-14)
1. 3PPO, identity messages (learn_comm=False)  [baseline + reproduction]
2. 3PPO-comm, reconstruction only (comm_size=8, ae_epochs=50, as in the paper)  [reproduction]
3. 3PPO-comm + reward-prediction head  [contribution]
4. 3PPO-comm, autoencoder frozen after warm-up  [alternative-explanation control]
Same budget, same PPO hyperparameters, same evaluation for all arms.

## Metrics
Final reward (mean of last 100 training episodes, and 10 evaluation episodes of 100 steps),
learning curves with 95% CI, area under the curve, steps to a fixed threshold.
Units: report per-step reward summed over the 4 agents (to be checked against the paper).

## Reproduction target
Paper Fig. 3(a): qualitative ordering of 3PPO vs 3PPO-comm; learning above a random policy.

## Budget
2,000,000 steps per run (~35 min for 3PPO; autoencoder arms to be timed). If too slow, reduce
all arms equally and state it.

## Known risks / what if it goes wrong
- Arm 2 does not underperform arm 1: report as a reproduction discrepancy; still compare arms 3-4.
- Variant gives no gain: report as negative result.
- Runs too slow: reduce steps for all arms equally.
- mpe2 may differ from the original environment (not verified).

## Known inherited-code issues
Evaluation is hard-coded to 1,000 steps (training uses 100). Fix to match training.

## Seeds (decided before running arms 3 and 4)
Seeds 10-14 for all four arms. If time allows, seeds 15-19 for all four arms, so every arm has the same n. Extension is decided in advance, not on seeing results.