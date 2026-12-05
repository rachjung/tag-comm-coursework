# Lab notes

## Setup (2026-12-02)
- Hardware: MacBook Pro, Apple M4, 24 GB, macOS [your version]
- Environment: conda env `tag-arm` (Miniforge, arm64), Python 3.10, torch 2.14.1, CPU only
- Source repo: https://github.com/GPaolo/TAG_Framework, commit 9807bb3 (Initial commit, 11 June 2025)
- My repo: https://github.com/rachjung/tag-comm-coursework, first commit on top: d0acb8e

## Changes to inherited code
- `from pettingzoo.mpe import simple_spread_v3` -> `from mpe2 import simple_spread_v3` in `env.py` and `mappo_trainer.py`
- `ppo3.py`: added `else: self.device = torch.device("cpu")` (fixes crash when `--cuda -1`)
- Removed `.github/workflows/docs.yml` (documentation job, not needed)
- Installed Box2D from conda-forge (needed because the package imports every environment at start-up)
- `scripts/run_experiment.py` (line 118): evaluation environment `max_ts=1000` changed to `max_ts=config.MAX_TS` (100), so evaluation episodes have the same length as training episodes.
- `exp_configs/mpe_simple_spread/cfg_3ppo_221.py`: `EVAL_RUNS` changed from 1 to 10, to average over 10 evaluation episodes instead of one.
- `env.py`: added `Env.seed()` and pass the stored seed to the environment's `reset()` (the original never seeded the environment, so runs with the same seed were not repeatable: max difference 10.29 in summed per-episode reward between two seed-11 runs).
- `scripts/run_experiment.py`: call `env.seed(seed)` for training and `eval_env.seed(seed + 1000)` for evaluation.
- Repeatability check: after seeding the environment, two runs of seed 11 (20,000 steps) gave identical training curves (max abs difference 0.0). Before the fix, two seed-11 runs differed by up to 10.29.

## Run script and parallel execution

- `scripts/run_arm.sh <config-name> <seed> [steps]` (my own script, not inherited): runs one seed of one arm on CPU (`--cuda -1`), default 2,000,000 steps, and saves the console output to `logs/<config>_s<seed>.log`. `logs/` is git-ignored; the raw logs will be copied into the supplementary folder.
- Several seeds are run in parallel with `xargs -P`, wrapped in `caffeinate -i` to stop the Mac sleeping.
- Parallel test (2026-12-02): 3 runs of cfg_3ppo_221 at 20,000 steps (seeds 21-23) took 75.6 s total vs about 64 s for one run alone, so parallel runs slow each one by only about 18%. Each job uses about one CPU core. These test runs are not used in any results.
- Arm 1 launch command: `caffeinate -i bash -c 'printf "%s\n" 10 11 12 13 14 | xargs -P 5 -I{} bash scripts/run_arm.sh cfg_3ppo_221 {}'` (5 parallel jobs, not yet tested at 5; speed to be checked).

## Run log
| Date | Run ID | Command summary | Seed | Steps | Time | Result / notes |
|---|---|---|---|---|---|---|
| 2026-12-02 | 3ppo_221__a4_s10 | cfg_3ppo_221, --cuda -1 | 10 | 2,000 | ~1 s | Smoke test passed. No PPO update yet (buffer is 2,048). Eval reward about -90,000 per agent (untrained, 1,000-step eval). |
| 2026-12-02 | 3ppo_221__a4_s11 | cfg_3ppo_221, --cuda -1 | 11 | 20,000 | 20 s training, 1m04s total | Eval reward about -1,383 per agent. Speed about 968 steps/s. |
| 2026-12-02 | 3ppo_221__a4_s12 | cfg_3ppo_221, --cuda -1 | 12 | 200,000 | 3m33s training | Eval reward about -474 per agent (1,000-step eval). About 940 steps/s. Learning visible vs 20k run. |
| 2026-12-02 | 3ppo_221__a4_s13 | cfg_3ppo_221, --cuda -1 | 13 | 2,000 | ~1 s | Test of the evaluation change: 10 eval episodes, TS=100 each. Untrained, rewards very variable (about -64 to -1,720 per agent). |
| 2026-12-02 | 3ppo_221_comm__a4_s11 | cfg_3ppo_221_comm, --cuda -1 | 11 | 40,000 | 1m03s training, 1m46s total | Arm-2 test (comm_size=8, ae_epochs=50). About 630 steps/s vs about 960 for arm 1. Runs OK. |


## Things that did not work
- Intel conda was active at first (x86_64). Fixed by creating a new env with Miniforge.
- Box2D missing at first run. Fixed with `conda install -c conda-forge box2d-py`.

## Open questions
- Eval episode length is 1,000 steps but training episodes are 100. Must match before reporting numbers.
- Is `mpe2` equivalent to the old `pettingzoo.mpe`? Not yet checked.

## Code version for arm 1 and arm 2 runs: commit 406e038

## My own code changes (contribution, separate from inherited code)

- `ppo3.py` Args: new settings `ae_reward_coef` (default 0.0) and `ae_freeze_after` (default 0).
- `monolithic_ppo.py`: new method `_update_phi_reward` (autoencoder loss = reconstruction + coef x reward-prediction MSE on a standardised reward, invalid rows masked); reward head created in `init_phi` only if coef > 0; `update_phi` returns early once `global_step >= ae_freeze_after`.
- Configs: `cfg_3ppo_221_commrew.py` (arm 3, coef = 1.0), `cfg_3ppo_221_commfrz.py` (arm 4, freeze after 200,000 steps). Both values were fixed in advance and not tuned.
- Check: with both settings off, the patched code reproduced the pre-patch arm-2 run exactly (40,000 steps, seed 11, max abs difference 0.0).

## Arm 1 (cfg_3ppo_221, seeds 10-14, 2,000,000 steps each)

- Launched [date, time] with 5 parallel jobs (`xargs -P 5`, `caffeinate -i`), code version [commit hash].
- Training time per run: 48:13, 48:16, 48:06, 48:00, 47:48 (min:sec), about 690-697 steps/s each.
- Total: about 48 minutes of wall-clock time and about 4 hours of CPU time (5 jobs x 48 min), on MacBook Pro M4, 24 GB, CPU only.
- Results: not yet analysed.

## Arm 1 results (cfg_3ppo_221, seeds 10-14, 2,000,000 steps)

Metric: per-step team reward summed over the 4 agents (`sum_over_agents`), mean over the stated episode window, then mean and 95% CI (t-distribution, n=5) over seeds. Script: `scripts/summarise_arms.py`.

| Window | Mean +/- 95% CI | Per-seed values | Paper 3PPO (digitised, approx.) |
|---|---|---|---|
| Episodes 0-9 | -6.33 +/- 0.50 | -5.73, -6.14, -6.68, -6.69, -6.39 | about -6.1 to -6.5 |
| Episodes 1900-1999 (~200k steps) | -4.04 +/- 0.17 | -3.95, -4.10, -4.01, -3.89, -4.24 | -3.9 |
| Episodes 9900-9999 (~1M steps) | -2.66 +/- 0.50 | -2.69, -2.39, -2.22, -2.69, -3.28 | -2.8 |
| Episodes 19900-19999 (2M steps) | -2.20 +/- 0.54 | -2.21, -2.19, -1.49, -2.56, -2.54 | -2.2 |

Reading: arm 1 agrees with the paper's 3PPO curve at all four checkpoints, within my 95% CI. The paper's heuristic line (about -2.3) is near my final value.

## How the paper's curve was obtained

The paper (Fig. 3a, page 7) gives no table. `scripts/digitise_fig3a.py` renders the page at 500 dpi, picks out the pink 3PPO line by colour, and converts pixels to episode/reward using the gridlines. Estimated reading uncertainty about +/-0.2 (line thickness, overlap with other curves). Whether the authors smoothed their curve is unknown. The paper does not state the unit of its y-axis; I assume the per-step reward summed over the 4 agents, because it agrees with my results at the start, at 200k steps and at 2M steps. This is an assumption, not confirmed.

## Caveats so far

- Training-episode rewards (with exploration), not evaluation rewards.
- The paper's shaded band (about +/-1) is wider than my 95% CI (about +/-0.5); unknown how they computed it.
- mpe2 (version [run pip show mpe2]) vs the original pettingzoo.mpe not yet compared.
- Repo at commit 9807bb3 may not be exactly the code that produced the paper's figure.