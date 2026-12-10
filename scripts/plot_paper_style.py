"""Draw the learning curves the way the repository's own plotter does (src/tame/plotting/reward_plotter.py):
per-EPISODE mean over seeds, 95% t-interval over seeds (std / sqrt(n)), then Savitzky-Golay smoothing
(window 101, order 3) of the mean and of the interval bounds. Also prints the interval half-width.

Usage: python scripts/plot_paper_style.py 3ppo_221 [3ppo_221_comm ...]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter

import os
SEEDS = list(range(10, 10 + int(os.environ.get("N_SEEDS", 10))))  # N_SEEDS=5 -> seeds 10-14
PAPER = {"3ppo_221": "results/paper_fig3a_3ppo.csv", "3ppo_221_comm": "results/paper_fig3a_3ppo-comm.csv"}

fig, ax = plt.subplots(figsize=(7, 3.6))
for prefix in sys.argv[1:]:
    d = pd.concat([pd.read_csv(f"results/raw/{prefix}__a4_s{s}.csv").set_index("episode")["sum_over_agents"]
                   for s in SEEDS if Path(f"results/raw/{prefix}__a4_s{s}.csv").exists()], axis=1)
    n = d.shape[1]
    mean, std = d.mean(axis=1), d.std(axis=1)
    half = stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)
    m_s = savgol_filter(mean, 101, 3)
    lo_s = savgol_filter(mean - half, 101, 3)
    hi_s = savgol_filter(mean + half, 101, 3)
    print(f"{prefix}: n={n} seeds; smoothed mean at ep 19999 = {m_s[-1]:.2f}; "
          f"interval half-width (smoothed) at ep 19999 = {(hi_s[-1] - lo_s[-1]) / 2:.2f}; "
          f"mean half-width over eps 19900-19999 (unsmoothed) = {half.loc[19900:19999].mean():.2f}")
    (line,) = ax.plot(d.index, m_s, label=prefix)
    ax.fill_between(d.index, lo_s, hi_s, alpha=0.2, color=line.get_color())
    if prefix in PAPER and Path(PAPER[prefix]).exists():
        p = pd.read_csv(PAPER[prefix])
        ax.plot(p.episode, p.reward, ":", lw=1.5, color=line.get_color(), label=f"paper {prefix} (digitised, approx.)")
ax.set_xlabel("Training episode (100 environment steps each)")
ax.set_ylabel("Team reward per step (sum over 4 agents)")
ax.grid(alpha=0.3); ax.legend(fontsize=7)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig(f"figures/learning_curves_paper_style_n{len(SEEDS)}.png", dpi=150)
print(f"Saved figures/learning_curves_paper_style_n{len(SEEDS)}.png")