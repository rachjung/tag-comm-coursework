"""Mechanism analysis from the autoencoder losses logged to TensorBoard (no new runs needed).

Logged per update (one update = one full PPO buffer = 50 autoencoder epochs); we keep the LAST epoch of each update:
  arm 2 and arm 4: <agent>/ae_loss                      (reconstruction loss)
  arm 3:           <agent>/ae_rec_loss, <agent>/ae_reward_loss   (reconstruction and standardised reward-prediction loss)
All are losses on the training buffer (no held-out data). Bottom = agent_0..3, middle = middle_ppo_1..2.
The reward target is standardised, so reward loss ~1.0 means "no better than the average"; 1 - loss is roughly the fraction explained.

Usage: python scripts/mechanism_analysis.py            (reads results/raw/ae_losses.csv.gz if present, else exps/ event files)
       python scripts/mechanism_analysis.py --recollect (re-read the event files)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEEDS = list(range(10, 20))
ARMS = {"arm2_comm": "3ppo_221_comm", "arm3_reward": "3ppo_221_commrew", "arm4_frozen": "3ppo_221_commfrz"}
TRAIN_PREFIX = {"arm3_reward": "3ppo_221_commrew"}
CACHE = Path("results/raw/ae_losses.csv.gz")
EXPS = Path("exps/simple_spread")
FREEZE_STEP = 200_000


def level_of(agent):
    return "bottom" if agent.startswith("agent_") else "middle" if agent.startswith("middle_") else None


def collect():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    rows = []
    for arm, prefix in ARMS.items():
        for seed in SEEDS:
            run = EXPS / f"{prefix}__a4_s{seed}"
            seen = set()  # a run can contain duplicate event files; take each tag from the first file that has it
            for f in sorted(run.rglob("events.out.tfevents*")):
                ea = EventAccumulator(str(f), size_guidance={"scalars": 0}); ea.Reload()
                for tag in ea.Tags()["scalars"]:
                    agent, _, name = tag.partition("/")
                    if name not in ("ae_loss", "ae_rec_loss", "ae_reward_loss") or level_of(agent) is None or tag in seen:
                        continue
                    seen.add(tag)
                    d = pd.DataFrame([(e.step, e.value) for e in ea.Scalars(tag)], columns=["step", "value"])
                    last = d.groupby("step", sort=True).value.last().reset_index()   # last epoch of each update
                    last["k"] = np.arange(len(last))
                    last["arm"], last["seed"], last["agent"], last["level"] = arm, seed, agent, level_of(agent)
                    last["metric"] = "reward" if name == "ae_reward_loss" else "rec"
                    rows.append(last)
            if not seen:
                print(f"  warning: no autoencoder logs found for {arm} seed {seed} ({run})")
    df = pd.concat(rows, ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    print(f"Wrote {len(df):,} rows to {CACHE}")
    return df


def ci95(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


df = collect() if ("--recollect" in sys.argv or not CACHE.exists()) else pd.read_csv(CACHE)
# per run and level: mean over agents of each update (aligned by update index k)
per = df.groupby(["arm", "seed", "level", "metric", "k"]).agg(value=("value", "mean"), step=("step", "mean")).reset_index()


def point(arm, seed, level, metric, upto=None, last_n=1):
    d = per[(per.arm == arm) & (per.seed == seed) & (per.level == level) & (per.metric == metric)].sort_values("k")
    if upto is not None:
        d = d[d.step <= upto]
    return d.value.tail(last_n).mean() if len(d) else np.nan


print("\n1) Reconstruction loss (mean over agents in the level; mean +/- 95% CI over seeds)")
for level in ["bottom", "middle"]:
    for label, upto, n in [("at freeze point (last update <= 200k steps)", FREEZE_STEP, 1), ("end of training (mean of last 10 updates)", None, 10)]:
        out = []
        for arm in ARMS:
            v = [point(arm, s, level, "rec", upto, n) for s in SEEDS]
            out.append(f"{arm}: {np.nanmean(v):.4f} +/- {ci95(v):.4f} (n={int(np.sum(~np.isnan(v)))})")
        print(f"  {level:6s} {label}: " + " | ".join(out))

print("\n2) Arm 3 reward-prediction loss (standardised; 1.0 = no better than the average; 1 - loss ~ fraction explained)")
for level in ["bottom", "middle"]:
    v = np.array([point("arm3_reward", s, level, "reward", None, 10) for s in SEEDS])
    print(f"  {level:6s} end of training (mean of last 10 updates): {np.nanmean(v):.3f} +/- {ci95(v):.3f}; "
          f"per-seed: " + ", ".join(f"{s}:{x:.2f}" for s, x in zip(SEEDS, v)) + f"; seeds with loss < 0.9: {int(np.sum(v < 0.9))}/{int(np.sum(~np.isnan(v)))}")

print("\n3) Arm 4: where did the autoencoder stop?")
for level in ["bottom", "middle"]:
    d = per[(per.arm == "arm4_frozen") & (per.level == level) & (per.metric == "rec")]
    print(f"  {level:6s} last logged update at step {d.step.max():,.0f} (freeze at {FREEZE_STEP:,}); "
          f"reconstruction loss there {np.nanmean([point('arm4_frozen', s, level, 'rec') for s in SEEDS]):.4f}; "
          f"arm 2 at the same point {np.nanmean([point('arm2_comm', s, level, 'rec', FREEZE_STEP) for s in SEEDS]):.4f}, "
          f"arm 2 at the end {np.nanmean([point('arm2_comm', s, level, 'rec', None, 10) for s in SEEDS]):.4f}")

print("\n4) Exploratory (n=10, not pre-registered): arm 3, does a better reward fit go with better final reward?")
for level in ["bottom", "middle"]:
    x, y = [], []
    for s in SEEDS:
        f = Path(f"results/raw/{TRAIN_PREFIX['arm3_reward']}__a4_s{s}.csv")
        if f.exists():
            x.append(point("arm3_reward", s, level, "reward", None, 10))
            y.append(pd.read_csv(f).set_index("episode")["sum_over_agents"].loc[19900:19999].mean())
    if len(x) > 3:
        rho, p = stats.spearmanr(x, y)
        print(f"  {level:6s} Spearman rho (reward-head loss vs final reward) = {rho:+.2f}, p = {p:.2f}, n = {len(x)}")

# Figure: rows = level, columns = reconstruction loss (arms 2-4) and reward loss (arm 3)
fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True)
col = {"arm2_comm": "tab:orange", "arm3_reward": "tab:green", "arm4_frozen": "tab:red"}
for r, level in enumerate(["bottom", "middle"]):
    for c, (metric, arms) in enumerate([("rec", list(ARMS)), ("reward", ["arm3_reward"])]):
        ax = axes[r, c]
        for arm in arms:
            d = per[(per.arm == arm) & (per.level == level) & (per.metric == metric)]
            g = d.groupby("k").agg(step=("step", "mean"), m=("value", "mean"), n=("value", "count"), sd=("value", "std"))
            g = g[g.n > 1]
            h = stats.t.ppf(0.975, g.n - 1) * g.sd / np.sqrt(g.n)
            ax.plot(g.step, g.m, color=col[arm], label=arm); ax.fill_between(g.step, g.m - h, g.m + h, color=col[arm], alpha=0.2)
        ax.set_title(f"{level}: " + ("reconstruction loss" if metric == "rec" else "reward-prediction loss (standardised)"), fontsize=9)
        if metric == "rec": ax.set_yscale("log")
        if metric == "reward": ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax.axvline(FREEZE_STEP, color="gray", ls="--", lw=0.8); ax.grid(alpha=0.3)
        if r == 1: ax.set_xlabel("Environment steps")
        if c == 0 and r == 0: ax.legend(fontsize=7)
fig.tight_layout(); Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/mechanism_autoencoder_losses.png", dpi=150); fig.savefig("figures/mechanism_autoencoder_losses.pdf")
print("\nSaved figures/mechanism_autoencoder_losses.png and .pdf (last epoch of each update; dashed line = arm 4 freeze at 200k)")