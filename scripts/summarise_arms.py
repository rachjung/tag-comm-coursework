"""Summarise aggregated runs: window means with 95% CI across seeds, and learning curves.

Usage:
    python scripts/summarise_arms.py 3ppo_221 [3ppo_221_comm ...]
Each argument is a run prefix; files read are results/raw/<prefix>__a4_s<seed>.csv for seeds 10-14.
The unit is the team reward: per-step reward summed over the four agents ('sum_over_agents').
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEEDS = [10, 11, 12, 13, 14]
COL = "sum_over_agents"
# episode windows (100 steps per episode): start, end (inclusive)
WINDOWS = {"ep 0-9": (0, 9), "ep 1900-1999 (~200k steps)": (1900, 1999),
           "ep 9900-9999 (~1M steps)": (9900, 9999), "ep 19900-19999 (2M steps)": (19900, 19999)}


def load(prefix):
    runs = {}
    for s in SEEDS:
        f = Path(f"results/raw/{prefix}__a4_s{s}.csv")
        if f.exists():
            runs[s] = pd.read_csv(f).set_index("episode")[COL]
    return runs


def ci95(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return np.nan
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def main(prefixes):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for prefix in prefixes:
        runs = load(prefix)
        if not runs:
            print(f"{prefix}: no files found"); continue
        print(f"\n{prefix}: {len(runs)} seeds {sorted(runs)}")
        for name, (a, b) in WINDOWS.items():
            vals = [r.loc[a:b].mean() for r in runs.values() if r.index.max() >= b]
            if len(vals) == len(runs):
                print(f"  {name:30s} mean {np.mean(vals):7.3f}  +/- {ci95(vals):.3f} (95% CI over seeds)  per-seed: "
                      + ", ".join(f"{v:.2f}" for v in vals))
        df = pd.DataFrame(runs).rolling(100, min_periods=1).mean()
        m = df.mean(axis=1)
        h = df.apply(lambda row: ci95(row.dropna()), axis=1)
        ax.plot(m.index, m.values, label=prefix)
        ax.fill_between(m.index, m - h, m + h, alpha=0.2)
    paper = Path("results/paper_fig3a_3ppo.csv")  # approximate curve read off the paper's Fig. 3(a)
    if paper.exists():
        pp = pd.read_csv(paper)
        ax.plot(pp.episode, pp.reward, "k:", lw=1.5, label="paper 3PPO (digitised, approx.)")
    ax.set_xlabel("Training episode (100 environment steps each)")
    ax.set_ylabel("Team reward per step (sum over 4 agents)")
    ax.grid(alpha=0.3); ax.legend()
    Path("figures").mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig("figures/learning_curves.pdf"); fig.savefig("figures/learning_curves.png", dpi=150)
    print("\nSaved figures/learning_curves.pdf and .png")


if __name__ == "__main__":
    main(sys.argv[1:])