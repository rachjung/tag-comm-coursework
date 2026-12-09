"""Random-policy baseline for Simple Spread (4 agents, local_ratio 0.5, 100 steps), in the same unit as my results.

Unit: team reward per step, summed over the 4 agents (= episode total reward summed over agents / 100),
i.e. the 'sum_over_agents' column in results/raw/*.csv.

Usage: python scripts/random_baseline.py [--lib mpe2|pettingzoo] [--episodes 200]
--lib pettingzoo uses the ORIGINAL pettingzoo.mpe (needs an old PettingZoo, e.g. pettingzoo==1.24.3,
in a separate environment) so the two implementations can be compared.
"""
import argparse
import importlib.metadata as md

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--lib", default="mpe2", choices=["mpe2", "pettingzoo"])
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13, 14])
args = p.parse_args()

if args.lib == "mpe2":
    from mpe2 import simple_spread_v3
else:
    from pettingzoo.mpe import simple_spread_v3
print(f"library: {args.lib}, version {md.version(args.lib)}, numpy {np.__version__}")

per_seed = []
for seed in args.seeds:
    env = simple_spread_v3.parallel_env(N=4, local_ratio=0.5, max_cycles=100, continuous_actions=False)
    obs, _ = env.reset(seed=seed)
    if seed == args.seeds[0]:
        print(f"observation length per agent: {len(next(iter(obs.values())))}; agents: {len(env.agents)}")
    for i, a in enumerate(env.possible_agents):
        env.action_space(a).seed(seed * 100 + i)
    rets, lens = [], []
    for ep in range(args.episodes):
        if ep > 0:
            obs, _ = env.reset()
        total, steps = 0.0, 0
        while env.agents:
            acts = {a: env.action_space(a).sample() for a in env.agents}
            obs, rew, term, trunc, _ = env.step(acts)
            total += sum(rew.values()); steps += 1
        rets.append(total / steps); lens.append(steps)
    per_seed.append(np.mean(rets))
    print(f"seed {seed}: mean team reward/step {np.mean(rets):.3f}  (episode length {np.mean(lens):.0f})")
print(f"[{args.lib}] random policy, mean over seeds: {np.mean(per_seed):.3f} (SD over seeds {np.std(per_seed, ddof=1):.3f})")