"""Summarise aggregated runs: window means with 95% CI across seeds, and learning curves.

Usage:
    python scripts/summarise_arms.py 3ppo_221 3ppo_221_comm [...]
Each argument is a run prefix; files read are results/raw/<prefix>__a4_s<seed>.csv for seeds 10-14.
The unit is the team reward: per-step reward summed over the four agents ('sum_over_agents').
For arms with a matching curve digitised from the paper's Fig. 3(a) (see digitise_fig3a.py) the
paper's approximate value in the same window is printed and the curve is drawn dotted.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import os
SEEDS = list(range(10, 10 + int(os.environ.get("N_SEEDS", 10))))  # N_SEEDS=5 -> seeds 10-14
COL = "sum_over_agents"
# episode windows (100 steps per episode): start, end (inclusive)
WINDOWS = {"ep 0-9": (0, 9), "ep 1900-1999 (~200k steps)": (1900, 1999),
           "ep 9900-9999 (~1M steps)": (9900, 9999), "ep 19900-19999 (2M steps)": (19900, 19999)}
PAPER = {"3ppo_221": "results/paper_fig3a_3ppo.csv", "3ppo_221_comm": "results/paper_fig3a_3ppo-comm.csv"}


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
        paper = pd.read_csv(PAPER[prefix]) if prefix in PAPER and Path(PAPER[prefix]).exists() else None
        print(f"\n{prefix}: {len(runs)} seeds {sorted(runs)}")
        for name, (a, b) in WINDOWS.items():
            vals = [r.loc[a:b].mean() for r in runs.values() if r.index.max() >= b]
            if len(vals) == len(runs):
                line = (f"  {name:30s} mean {np.mean(vals):7.3f}  +/- {ci95(vals):.3f} (95% CI over seeds)  per-seed: "
                        + ", ".join(f"{v:.2f}" for v in vals))
                if paper is not None:
                    pw = paper[(paper.episode >= a - 50) & (paper.episode <= b + 50)].reward
                    if len(pw):
                        line += f"   | paper (digitised, approx.): {pw.median():.2f}"
                print(line)
        df = pd.DataFrame(runs).rolling(100, min_periods=1).mean()
        m = df.mean(axis=1)
        h = df.apply(lambda row: ci95(row.dropna()), axis=1)
        (line_,) = ax.plot(m.index, m.values, label=prefix)
        ax.fill_between(m.index, m - h, m + h, alpha=0.2, color=line_.get_color())
        if paper is not None:
            ax.plot(paper.episode, paper.reward, ":", lw=1.5, color=line_.get_color(), label=f"paper {prefix} (digitised, approx.)")
    ax.set_xlabel("Training episode (100 environment steps each)")
    ax.set_ylabel("Team reward per step (sum over 4 agents)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    Path("figures").mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(f"figures/learning_curves_n{len(SEEDS)}.pdf"); fig.savefig(f"figures/learning_curves_n{len(SEEDS)}.png", dpi=150)
    print(f"\nSaved figures/learning_curves_n{len(SEEDS)}.pdf and .png")


if __name__ == "__main__":
    main(sys.argv[1:])