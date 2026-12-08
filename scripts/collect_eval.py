"""Collect the final-evaluation results of every run and compare the arms (same statistics as compare_arms.py).

Each run ends with 10 evaluation episodes (100 steps each, greedy actions, evaluation environment seeded with seed+1000).
Each evaluation episode is stored in exps/simple_spread/<arm>__a4_s<seed>/evaluations/eval_<k>/traces/mean_reward_reward_trace.csv
as the per-step mean reward of each agent. Unit here: team reward per step = sum over the 4 agents.
Writes results/raw/eval_episodes.csv (one row per evaluation episode) and results/raw/eval_final.csv (one row per run).

Usage: python scripts/collect_eval.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = list(range(10, 20))
ARMS = {"arm1_3ppo": "3ppo_221", "arm2_comm": "3ppo_221_comm", "arm3_reward": "3ppo_221_commrew", "arm4_frozen": "3ppo_221_commfrz"}
COMPARISONS = [("arm3_reward", "arm2_comm"), ("arm4_frozen", "arm2_comm"), ("arm2_comm", "arm1_3ppo")]
EXPS = Path("exps/simple_spread")

rows = []
for arm, prefix in ARMS.items():
    for seed in SEEDS:
        run = EXPS / f"{prefix}__a4_s{seed}" / "evaluations"
        for f in sorted(run.glob("eval_*/traces/mean_reward_reward_trace.csv"), key=lambda p: int(p.parts[-3].split("_")[1])):
            df = pd.read_csv(f)
            cols = [c for c in df.columns if c.startswith("rewards_agent_")]
            rows.append({"arm": arm, "seed": seed, "eval_episode": int(f.parts[-3].split("_")[1]),
                         "team_reward_per_step": float(df[cols].sum(axis=1).iloc[0])})
eps = pd.DataFrame(rows)
if eps.empty:
    raise SystemExit("No evaluation files found under exps/simple_spread (run this on the machine that holds exps/).")
Path("results/raw").mkdir(parents=True, exist_ok=True)
eps.to_csv("results/raw/eval_episodes.csv", index=False)
final = eps.groupby(["arm", "seed"]).agg(eval_mean=("team_reward_per_step", "mean"), n_eval_episodes=("eval_episode", "count")).reset_index()
final.to_csv("results/raw/eval_final.csv", index=False)
print("Evaluation episodes per run (should all be 10):", sorted(final.n_eval_episodes.unique()))


def ci95(x):
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


print("\nFinal evaluation (greedy actions): mean of the per-seed means +/- 95% CI over seeds")
vals = {}
for arm in ARMS:
    v = final[final.arm == arm].set_index("seed").eval_mean
    vals[arm] = v
    if len(v) > 1:
        print(f"  {arm:12s} n={len(v):2d}  {v.mean():6.3f} +/- {ci95(v):.3f} (SD {v.std(ddof=1):.3f})   per-seed: "
              + ", ".join(f"{s}:{x:.2f}" for s, x in v.items()))
print("\nComparisons (first minus second; Welch; 95% CI of the difference):")
for x, y in COMPARISONS:
    if x in vals and y in vals and len(vals[x]) > 1 and len(vals[y]) > 1:
        res = stats.ttest_ind(vals[x], vals[y], equal_var=False)
        ci = res.confidence_interval(0.95)
        tag = "PRIMARY" if y == "arm2_comm" else "reproduction"
        print(f"  [{tag}] {x} - {y}: diff {vals[x].mean() - vals[y].mean():+.3f}  95% CI [{ci.low:+.3f}, {ci.high:+.3f}]  Welch p = {res.pvalue:.3f}")