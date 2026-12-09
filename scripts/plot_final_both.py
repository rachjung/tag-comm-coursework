"""Final performance per arm, two panels: left = TRAINING reward (per-seed mean over episodes 19,900-19,999,
sampled actions); right = final EVALUATION reward (per-seed mean of 10 greedy evaluation episodes).
Dots are seeds; black = mean +/- 95% t-interval over seeds. Unit: team reward per step (sum over 4 agents).
Reads results/raw/<arm>__a4_s<seed>.csv (training) and results/raw/eval_final.csv (from collect_eval.py).
Usage: python scripts/plot_final_both.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEEDS = list(range(10, 20))
ARMS = {"arm1_3ppo": "3ppo_221", "arm2_comm": "3ppo_221_comm", "arm3_reward": "3ppo_221_commrew", "arm4_frozen": "3ppo_221_commfrz"}
COL = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


def ci95(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


ev = pd.read_csv("results/raw/eval_final.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, title in zip(axes, ["Training (last 100 episodes, sampled actions)", "Final evaluation (10 episodes, greedy)"]):
    ax.set_title(title, fontsize=9); ax.grid(alpha=0.3)
    ax.set_xticks(range(4)); ax.set_xticklabels(list(ARMS), fontsize=7, rotation=15)
for i, (arm, prefix) in enumerate(ARMS.items()):
    tr = [pd.read_csv(f"results/raw/{prefix}__a4_s{s}.csv").set_index("episode")["sum_over_agents"].loc[19900:19999].mean()
          for s in SEEDS if Path(f"results/raw/{prefix}__a4_s{s}.csv").exists()]
    evs = ev[ev.arm == arm].eval_mean.values
    for ax, v in zip(axes, [tr, evs]):
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, alpha=0.7, color=COL[i])
        ax.errorbar(i + 0.3, np.mean(v), yerr=ci95(v), fmt="o", color="k", capsize=3)
axes[0].set_ylabel("Team reward per step (sum over 4 agents)")
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig("figures/final_reward_training_vs_evaluation.png", dpi=150); fig.savefig("figures/final_reward_training_vs_evaluation.pdf")
print("Saved figures/final_reward_training_vs_evaluation.png and .pdf")