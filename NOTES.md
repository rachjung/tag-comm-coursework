# Lab notes
- mpe2 version: 1.1.1 (pip show mpe2). Reward per agent = 0.5 x shared distance term + 0.5 x own collision penalty (local_ratio = 0.5); the curriculum option exists but was off (collision penalties were active in my runs: agent rewards differ in steps of 0.5). Not yet compared against the original pettingzoo.mpe.

## Setup (2026-12-02)
- Hardware: MacBook Pro, Apple M4, 24 GB, macOS version 27.2.1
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

## Code version for arm 1 runs: commit 406e038

## My own code changes (contribution, separate from inherited code)

- `ppo3.py` Args: new settings `ae_reward_coef` (default 0.0) and `ae_freeze_after` (default 0).
- `monolithic_ppo.py`: new method `_update_phi_reward` (autoencoder loss = reconstruction + coef x reward-prediction MSE on a standardised reward, invalid rows masked); reward head created in `init_phi` only if coef > 0; `update_phi` returns early once `global_step >= ae_freeze_after`.
- Configs: `cfg_3ppo_221_commrew.py` (arm 3, coef = 1.0), `cfg_3ppo_221_commfrz.py` (arm 4, freeze after 200,000 steps). Both values were fixed in advance and not tuned.
- Check: with both settings off, the patched code reproduced the pre-patch arm-2 run exactly (40,000 steps, seed 11, max abs difference 0.0).

## Arm 1 (cfg_3ppo_221, seeds 10-14, 2,000,000 steps each)

- Launched 2026-12-02 with 5 parallel jobs (`xargs -P 5`, `caffeinate -i`), code version 406e038.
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

The paper (Fig. 3a, page 7) gives no table. `scripts/digitise_fig3a.py` renders the page at 500 dpi, picks out the pink 3PPO line by colour, and converts pixels to episode/reward using the gridlines. Estimated reading uncertainty about +/-0.2 (line thickness, overlap with other curves). Whether the authors smoothed their curve is unknown. 

Unit: the repository's own plotting code (`src/tame/plotting/reward_plotter.py`, commit 9807bb3) builds the "Mean Reward by Episode" curve by summing the per-step mean reward over the agent columns for each seed, then taking the mean and a t-based 95% CI over seeds (std/sqrt(n)), then smoothing with a Savitzky-Golay filter (window 101, order 3 by default). My `sum_over_agents` is the same quantity. The exact call that produced the paper's figure is not in the repo, so smoothing settings and trace type are assumed to be the defaults. Consistent with: random-policy start (about -6.4) and the digitised curve.

## Caveats so far

- Training-episode rewards (with exploration), not evaluation rewards.
- The paper's shaded band (about +/-1) is wider than my 95% CI (about +/-0.5); unknown how they computed it.
- mpe2 (version [run pip show mpe2]) vs the original pettingzoo.mpe not yet compared.
- Repo at commit 9807bb3 may not be exactly the code that produced the paper's figure.

## Arm 2 (cfg_3ppo_221_comm, comm_size=8, ae_epochs=50, seeds 10-14, 2,000,000 steps)
- Launched 2026-12-05 with 5 parallel jobs (`xargs -P 5`, `caffeinate -i`), code version 04e26ba.
- Time per run: 6409, 6423, 6470, 6471, 6481 s (about 107-108 min each, 5 in parallel); about 9 CPU-hours in total.
## Reproduction results: arms 1 and 2 (seeds 10-14, 2,000,000 steps each)

Metric: team reward per step (sum over the 4 agents), mean over the stated episode window, then mean and 95% CI (t-distribution, n=5) across seeds. Regenerate with `python scripts/summarise_arms.py 3ppo_221 3ppo_221_comm` (reads `results/raw/`). Paper values are approximate, read off Fig. 3(a) with `scripts/digitise_fig3a.py` (reading uncertainty about +/-0.2; the grey 3PPO-comm line is partly hidden before episode ~5000).

### Arm 1: 3PPO, identity messages (cfg_3ppo_221)

| Window | Mean +/- 95% CI | Per-seed values (10, 11, 12, 13, 14) | Paper (approx.) |
|---|---|---|---|
| Episodes 0-9 | -6.33 +/- 0.50 | -5.73, -6.14, -6.68, -6.69, -6.39 | -6.42 |
| Episodes 1900-1999 (~200k steps) | -4.04 +/- 0.17 | -3.95, -4.10, -4.01, -3.89, -4.24 | -3.92 |
| Episodes 9900-9999 (~1M steps) | -2.66 +/- 0.50 | -2.69, -2.39, -2.22, -2.69, -3.28 | -2.83 |
| Episodes 19900-19999 (2M steps) | -2.20 +/- 0.54 | -2.21, -2.19, -1.49, -2.56, -2.54 | -2.25 |

### Arm 2: 3PPO-comm, reconstruction autoencoder, comm_size=8, ae_epochs=50 (cfg_3ppo_221_comm)

| Window | Mean +/- 95% CI | Per-seed values (10, 11, 12, 13, 14) | Paper (approx.) |
|---|---|---|---|
| Episodes 0-9 | -6.66 +/- 0.52 | -6.00, -6.76, -6.54, -6.91, -7.08 | -6.25 |
| Episodes 1900-1999 (~200k steps) | -4.05 +/- 0.19 | -3.90, -4.31, -3.97, -4.01, -4.03 | -4.10 |
| Episodes 9900-9999 (~1M steps) | -3.24 +/- 0.24 | -3.54, -3.18, -3.14, -3.04, -3.29 | -3.07 |
| Episodes 19900-19999 (2M steps) | -2.78 +/- 0.44 | -3.22, -2.87, -2.33, -2.96, -2.52 | -2.68 |

### Reading (what the evidence does and does not show)

- All eight paper values fall inside my 95% intervals. Both arms start near the random-policy level (about -6.4) and rise as in the paper.
- Arm 2 lies below arm 1 from about episode 5,000, as in the paper. At 2M steps the intervals overlap (-2.20 +/- 0.54 vs -2.78 +/- 0.44), so with 5 seeds the gap of about 0.6 is not clearly established. No significance test run yet.
- Training-episode rewards (with exploration noise), not evaluation rewards.
- Not yet checked: mpe2 (1.1.1) vs the original pettingzoo.mpe; whether commit 9807bb3 is exactly the code that produced the paper's figure.

### Compute (arm 2)

- Time per run: 6409, 6423, 6470, 6471, 6481 s (about 107-108 min each, 5 in parallel on MacBook Pro M4, CPU only); about 9 CPU-hours in total.

### Figures

- `figures/learning_curves.png`: my intervals (window-averaged), paper curves dotted.
- `figures/learning_curves_paper_style.png`: intervals computed the repo-plotter way (single-episode values, then Savitzky-Golay smoothing).

## Band-width check (arm 1)
- Across-seed 95% CI half-width of single-episode team reward at episodes 19,900-19,999: 0.83 (paper's band about +/-1 by eye). Similar in size, which is consistent with, but does not prove, the paper's band being built from single-episode values; mine are narrower because I average over 100-episode windows first.

## Band width vs the paper
My main figure uses the t-interval across seeds of 100-episode moving averages (half-width about 0.5 at 2M steps). The repo's plotter uses the t-interval across seeds of single-episode values, then smooths the bounds. Computed that way (`scripts/plot_paper_style.py`), my half-widths at episode 19,999 are 0.90 (arm 1) and 0.77 (arm 2) after smoothing, and 0.83 / 0.82 unsmoothed over episodes 19,900-19,999. The paper's band is about +/-1 by eye. Similar size, consistent with the paper's band being built from single-episode values; not proven, and with n=5 the width of any such band is itself uncertain.

## Pre-launch checks for arms 3 and 4

- Arm 3 (reward head), seed 11, 40,000 steps: standardised reward-prediction loss fell from about 1.0 to 0.18-0.20 for the bottom agents and from 1.1-1.3 to about 0.60 for the middle agents; reconstruction loss fell as in arm 2 (bottom about 1.5 -> 0.12, middle about 0.65 -> 0.009). Training-set losses, one seed; shows the head learns, not that it helps PPO.
- Arm 4 freeze test: with ae_freeze_after=10000, the run matched arm 2 (same seed) exactly for episodes 0-100 and first differed at episode 101, so global_step counts environment steps and the freeze acts at the intended step.
- Hyperparameters for arms 3 and 4 fixed before running: ae_reward_coef=1.0 (on standardised reward), ae_freeze_after=200000 (10% of the budget). Not tuned.

## Second Batch of Seeds Launch: 6c04037

## Arms 3 and 4 (seeds 10-14, 2,000,000 steps)

- Arm 3 (cfg_3ppo_221_commrew, ae_reward_coef=1.0): 5949, 5980, 5980, 6007, 6010 s (about 99-100 min each); about 8.3 CPU-hours in total.
- Arm 4 (cfg_3ppo_221_commfrz, ae_freeze_after=200000): 4861, 4867, 4906, 4909, 4929 s (about 81-82 min each); about 6.8 CPU-hours in total.

## Second batch: seeds 15-19, all four arms

- Launched [date, time], code version [hash]; 5 jobs in parallel per arm, arms run in sequence (arm 1, 2, 3, 4).
- Extension decided in advance (see PLAN.md), not in response to results.

## Contribution results (n=10 seeds per arm, seeds 10-19; script: scripts/compare_arms.py)

Final = per-seed mean team reward per step over episodes 19,900-19,999; mean +/- 95% CI over seeds.

| Arm | Final | AUC | Median steps to -3.0 (runs never reaching it) |
|---|---|---|---|
| 1: 3PPO identity | -2.251 +/- 0.326 | -3.023 +/- 0.214 | 742,400 (0/10) |
| 2: 3PPO-comm | -2.697 +/- 0.235 | -3.322 +/- 0.102 | 1,070,800 (1/10) |
| 3: + reward prediction | -2.465 +/- 0.369 | -3.145 +/- 0.209 | 804,400 (0/10) |
| 4: frozen autoencoder | -2.436 +/- 0.346 | -3.174 +/- 0.160 | 968,850 (0/10) |

Welch, difference of means [95% CI], p:
- Arm 3 - arm 2: final +0.232 [-0.179, +0.644] p=0.248; AUC +0.177 [-0.045, +0.400] p=0.108.
- Arm 4 - arm 2: final +0.261 [-0.131, +0.653] p=0.176; AUC +0.149 [-0.030, +0.327] p=0.096.
- Arm 2 - arm 1 (reproduction): final -0.446 [-0.822, -0.070] p=0.023; AUC -0.299 [-0.525, -0.073] p=0.013.

Reading: the paper's finding (3PPO-comm worse than 3PPO) is reproduced. Neither arm 3 nor arm 4 is distinguishable from arm 2 under the pre-registered criterion. Point estimates are positive and arms order consistently (1 > 3, 4 > 2) on all metrics, but that is exploratory. Rough detectable gap at n=10 (80% power) about 0.5-0.6; effects of about 0.25 are below it. Threshold -3.0 was chosen from the first batch of arm 1/2 data before arms 3/4 were run.

## Final evaluation (greedy actions, 10 episodes per run, n=10 seeds; script: scripts/collect_eval.py)

| Arm | Mean +/- 95% CI | Per-seed (10-19) |
|---|---|---|
| 1: 3PPO identity | -2.132 +/- 0.369 | -2.28, -2.11, -1.24, -2.37, -2.49, -2.10, -2.14, -2.74, -2.60, -1.24 |
| 2: 3PPO-comm | -2.579 +/- 0.263 | -2.85, -2.99, -2.19, -2.87, -2.13, -2.10, -3.01, -2.42, -2.39, -2.83 |
| 3: + reward prediction | -2.302 +/- 0.344 | -2.55, -2.08, -2.02, -1.67, -2.96, -1.82, -2.97, -2.80, -1.95, -2.20 |
| 4: frozen autoencoder | -2.347 +/- 0.427 | -1.96, -3.16, -1.89, -2.99, -2.09, -1.82, -3.02, -1.43, -2.71, -2.41 |

Welch, difference of means [95% CI], p: arm 3 - arm 2 +0.277 [-0.127, +0.681] p=0.166; arm 4 - arm 2 +0.232 [-0.241, +0.705] p=0.312; arm 2 - arm 1 -0.447 [-0.871, -0.024] p=0.040.
Reading: same conclusions as the training-based comparison; the arm 2 vs arm 1 gap only just excludes zero here (10 evaluation episodes per run are noisier). Evaluation uses greedy actions (act()), training samples (act_train()), so absolute values are not comparable between the two.