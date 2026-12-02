"""Combine the per-episode training reward files of one run into one CSV.

Usage:
    python scripts/aggregate_run.py exps/simple_spread/3ppo_221__a4_s12 results/raw/3ppo_221__a4_s12.csv
"""
import re
import sys
from pathlib import Path

import pandas as pd


def aggregate(run_dir: Path, out_csv: Path) -> pd.DataFrame:
    trace_dir = run_dir / "training" / "bottom" / "traces"
    files = list(trace_dir.glob("mean_reward_reward_trace_ep_*.csv"))
    if not files:
        raise SystemExit(f"No per-episode files found in {trace_dir}")
    frames = []
    for f in files:
        ep = int(re.search(r"_ep_(\d+)\.csv$", f.name).group(1))
        df = pd.read_csv(f)
        df["episode"] = ep
        frames.append(df)
    data = pd.concat(frames).sort_values("episode").set_index("episode")
    agent_cols = [c for c in data.columns if c.startswith("rewards_agent_")]
    data["mean_over_agents"] = data[agent_cols].mean(axis=1)
    data["sum_over_agents"] = data[agent_cols].sum(axis=1)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_csv)
    return data


if __name__ == "__main__":
    out = aggregate(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Wrote {len(out)} episodes. Last episode:")
    print(out.tail(1).T)