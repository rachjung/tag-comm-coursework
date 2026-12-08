"""Learning curves for all four arms: mean over seeds of the 100-episode moving average, 95% t-interval over seeds.
Left: full training. Right: zoom on the second half of training.
Unit: team reward per step (sum over 4 agents), training episodes (100 environment steps each).

Usage: python scripts/plot_all_arms.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEEDS = list(range(10, 20))
ARMS = [("arm 1: 3PPO (identity messages)", "3ppo_221", "tab:blue"),
        ("arm 2: 3PPO-comm (reconstruction)", "3ppo_221_comm", "tab:orange"),
        ("arm 3: + reward prediction", "3ppo_221_commrew", "tab:green"),
        ("arm 4: autoencoder frozen at 200k steps", "3ppo_221_commfrz", "tab:red")]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for label, prefix, colour in ARMS:
    runs = {s: pd.read_csv(f"results/raw/{prefix}__a4_s{s}.csv").set_index("episode")["sum_over_agents"]
            for s in SEEDS if Path(f"results/raw/{prefix}__a4_s{s}.csv").exists()}
    if not runs:
        continue
    d = pd.DataFrame(runs).rolling(100, min_periods=1).mean()
    n = d.shape[1]
    m = d.mean(axis=1)
    h = stats.t.ppf(0.975, n - 1) * d.std(axis=1) / np.sqrt(n)
    for ax in axes:
        ax.plot(m.index, m.values, color=colour, lw=1.3, label=f"{label} (n={n})")
        ax.fill_between(m.index, m - h, m + h, color=colour, alpha=0.15)
axes[0].set_title("Full training", fontsize=9)
axes[1].set_title("Zoom: second half of training", fontsize=9)
axes[1].set_xlim(10000, 20000); axes[1].set_ylim(-3.6, -1.6)
for ax in axes:
    ax.set_xlabel("Training episode (100 environment steps each)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Team reward per step (sum over 4 agents)")
axes[0].legend(fontsize=6.5, loc="lower right")
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig("figures/learning_curves_all_arms.png", dpi=150); fig.savefig("figures/learning_curves_all_arms.pdf")
print("Saved figures/learning_curves_all_arms.png and .pdf")