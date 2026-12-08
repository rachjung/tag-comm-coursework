"""Pre-registered comparison of the four arms (see PLAN.md). Reads results/raw/<arm>__a4_s<seed>.csv.

Unit: team reward per step (sum over the 4 agents), training episodes (100 environment steps each).
Primary metric: per-seed mean over episodes 19,900-19,999. Primary comparisons: arm 3 vs arm 2 and arm 4 vs arm 2.
Uses Welch's t-test and a 95% CI for the difference of means on per-seed values (unpaired).
Secondary metrics: area under the learning curve (mean over all episodes) and steps to reach THRESHOLD
(first episode where the 100-episode moving average reaches it; runs that never do are counted as censored).

Usage: python scripts/compare_arms.py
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
COMPARISONS = [("arm3_reward", "arm2_comm"), ("arm4_frozen", "arm2_comm"), ("arm2_comm", "arm1_3ppo")]
FINAL = (19900, 19999)
THRESHOLD = -3.0  # fixed before looking at arm 3/4 results; between arm 2's value at 1M steps and at 2M steps


def load(prefix):
    out = {}
    for s in SEEDS:
        f = Path(f"results/raw/{prefix}__a4_s{s}.csv")
        if f.exists():
            out[s] = pd.read_csv(f).set_index("episode")["sum_over_agents"]
    return out


def ci95(x):
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def steps_to(series, thr):
    ma = series.rolling(100).mean()
    hit = ma[ma >= thr]
    return (hit.index[0] + 1) * 100 if len(hit) else np.nan


data = {a: load(p) for a, p in ARMS.items()}
metrics = {}
print("Per-arm summary (mean +/- 95% CI over seeds):")
for a, runs in data.items():
    if not runs:
        print(f"  {a}: no data"); continue
    final = pd.Series({s: r.loc[FINAL[0]:FINAL[1]].mean() for s, r in runs.items()})
    auc = pd.Series({s: r.mean() for s, r in runs.items()})
    st = pd.Series({s: steps_to(r, THRESHOLD) for s, r in runs.items()})
    metrics[a] = {"final": final, "auc": auc, "steps": st}
    print(f"  {a:12s} n={len(final):2d}  final {final.mean():6.3f} +/- {ci95(final):.3f} (SD {final.std(ddof=1):.3f})"
          f" | AUC {auc.mean():6.3f} +/- {ci95(auc):.3f}"
          f" | steps to {THRESHOLD}: median {st.median():,.0f} ({int(st.isna().sum())} of {len(st)} never reached)")
    print("               per-seed final:", ", ".join(f"{s}:{v:.2f}" for s, v in final.items()))

print("\nComparisons (difference of means, first minus second; Welch; 95% CI of the difference):")
for x, y in COMPARISONS:
    if x not in metrics or y not in metrics:
        continue
    tag = "PRIMARY" if y == "arm2_comm" else "reproduction"
    for name in ["final", "auc"]:
        a, b = metrics[x][name], metrics[y][name]
        res = stats.ttest_ind(a, b, equal_var=False)
        ci = res.confidence_interval(0.95)
        print(f"  [{tag}] {x} - {y} | {name:5s}: diff {a.mean() - b.mean():+.3f}  95% CI [{ci.low:+.3f}, {ci.high:+.3f}]  Welch p = {res.pvalue:.3f}")

# Dot plot of per-seed final performance
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for i, (a, m) in enumerate(metrics.items()):
    v = m["final"].values
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, alpha=0.7)
    ax.errorbar(i + 0.3, v.mean(), yerr=ci95(v), fmt="o", color="k", capsize=3)
ax.set_xticks(range(len(metrics))); ax.set_xticklabels(list(metrics), fontsize=7, rotation=15)
ax.set_ylabel("Final team reward per step\n(episodes 19,900-19,999)"); ax.grid(alpha=0.3)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig("figures/final_reward_by_arm.png", dpi=150); fig.savefig("figures/final_reward_by_arm.pdf")
print("\nSaved figures/final_reward_by_arm.png and .pdf (dots = seeds, black = mean +/- 95% CI)")