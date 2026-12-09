# Lab notes

## Overview
- Research Question: Why does learned communication (autoencoder messages) hinder 3PPO performance in SimpleSpread, and can training the agents to share more useful information (reward predition) improve their performance? (see `PLAN.md`)
- Experimental Overview: 4 arms, 10 seeds each (seeds 10-19), 2,000,000 steps per run, CPU only
    - Arm 1: 3PPO, identity messages
    - Arm 2: 3PPO-comm, reconstruction autoencoder
    - Arm 3: 3PPO-commrew, reward-prediction head
    - Arm 4: 3PPO-commfrz, autoencoder frozen after 200,000 steps.
- Reproduction (Arms 1 and 2): Both arms match the digitized Fig. 3(a) of the paper at four checkpoints. With n=10 (10 seeds tested), 3PPO-comm is shown to perform worse than 3PPO (final difference -0.446 [-0.822, -0.070], p=0.023).
- Contribution (Arms 3 and 4): The mean results for Arms 3 and 4 were slightly better than Arm 2 (point estimates are positive), however the differences were not statistically clear. Not distinguishable from arm 2 (95% CI of the difference includes 0).

## 1. Hardware and Software
- MacBook Pro, Apple M4, 24 GB, macOS 27.2.1; CPU only (TAG’s launcher does not support Apple MPS).
- Conda env `tag-arm` (Miniforge, arm64), Python 3.10, torch 2.14.1, mpe2 1.1.1, pettingzoo 1.27.0, gymnasium 1.4.0, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, matplotlib 3.10.9. Full list: `requirements.txt`.
- Box2D installed from conda-forge (`box2d-py`); the package imports every environment at start-up.
- Source repo: https://github.com/GPaolo/TAG_Framework, commit 9807bb3 (Initial commit, 11 June 2025). MIT licence (`LICENSE.md`).  
    - Paolo, G., Benechehab, A., Cherkaoui, H., Thomas, A. and Kégl, B. (2025). TAG: A Decentralized Framework for Multi-Agent Hierarchical Reinforcement Learning. arXiv:2502.15425.
    - The original TAG implementation is based on this paper (https://arxiv.org/abs/2502.15425).
- My repository: https://github.com/rachjung/tag-comm-coursework. First commit on top of the source: d0acb8e.
- mpe2 version: 1.1.1 (pip show mpe2). SimpleSpread reward function is based on both team performance and individual behaviour. Half of the reward comes from how close the team is to the landmarks, and the other half comes from the agent's own collision penalties (local_ratio = 0.5). The optional curriculum setting was disabled during the experiments. This means agents were rewarded for working together to reach landmarks while avoiding collisions.Reward per agent = 0.5 x shared distance term + 0.5 x own collision penalty (local_ratio = 0.5).

## 2. Changes to Inherited Code
### 2.1 Compatibility Fixes (No Algorithm Change)
- `from pettingzoo.mpe import simple_spread_v3` -> `from mpe2 import simple_spread_v3` in `env.py` and `mappo_trainer.py` (the MPE environments moved to the separate `mpe2` package). May introduce differences from the original environment.
- `ppo3.py`: added `else: self.device = torch.device("cpu")` (fixes crash when `--cuda -1`)
- Removed `.github/workflows/docs.yml` (failing documentation job, not needed)

### 2.2 Changes to How Experiments Run
- `scripts/run_experiment.py` line 118: evaluation environment `max_ts=1000` -> `max_ts=config.MAX_TS` (100), so evaluation episodes have the training length.
- `exp_configs/mpe_simple_spread/cfg_3ppo_221.py`: `EVAL_RUNS` 1 -> 10, to average over 10 evaluation episodes instead of one.
- Environment seeding: added `Env.seed()` in `env.py` (stores a seed used at the next `reset()`), and `scripts/run_experiment.py` calls `env.seed(seed)` for training and `eval_env.seed(seed + 1000)` for evaluation. The original never seeded the environment, so runs with the same seed were not repeatable.
    - Repeatability check: after seeding the environment, two runs of seed 11 (20,000 steps) gave identical training curves (max abs difference 0.0). Before the fix, two seed-11 runs differed by up to 10.29.
- Command-line settings: `--cuda -1` (CPU), `--seed`, `--training-steps` (default 2,000,000 via `scripts/run_arm.sh`).

### 2.3 Code Contribution
- `ppo3.py` `Args`: new settings `ae_reward_coef` (default 0.0 = off) and `ae_freeze_after` (default 0 = never).
- `monolithic_ppo.py`:
    - `init_phi`: if `ae_reward_coef > 0` (reward prediction is enabled, 3ppo_commrew), creates `reward_head` (input: 8-dimension compressed message -> output: 1 predicted reward value) and an optimiser is also updated so it can train both the autoencoder and the reward prediction component.
    - `update_phi`: This controls when and how the autoencoder is updated. Three cases: if `ae_freeze_after` > 0, returns early once `global_step >= ae_freeze_after` (stops updating); if `ae_reward_coef` > 0, routes to `_update_phi_reward`; otherwise runs the original reconstruction-only code.
    - `_update_phi_reward`: New training method for reward-based communication to try to predict rewards. New loss function: Total loss = reconstruction MSE + coeff x reward-prediction MSE; reward standardised per buffer; rows without an action (placeholder reward -1000, `valid_mask` False) masked out of the reward term. The head’s output is never used for messages, actions or PPO: it only shapes the encoder through gradients.
- Configs: `cfg_3ppo_221_comm.py` (arm 2: `learn_comm=True, comm_size=8, ae_epochs=50`), `cfg_3ppo_221_commrew.py` (arm 3: + `ae_reward_coef=1.0`), `cfg_3ppo_221_commfrz.py` (arm 4: + `ae_freeze_after=200000`). All other settings are identical across arms.
- Not changed: PPO code, hierarchy/LevelEnv, rewards, PPO hyperparameters. Messages in arm 1 are the identity function (concatenated observations).
- Scripts for Analysis: `aggregate_run.py`, `run_arm.sh`, `summarise_arms.py`, `plot_paper_style.py`, `digitise_fig3a.py`, `compare_arms.py`, `collect_eval.py`, `plot_all_arms.py`, `check_ae_logs.py`, [random_baseline.py once created].
- Paper-config differences to report: repo defaults are `comm_size=16, ae_epochs=100`; Manually set `comm_size=8` and `ae_epochs=50` for arms 2-4 to match the parameters of the paper (discrepency between paper and repo defaults).

## 3. Running Experiments
- `scripts/run_arm.sh <config-name> <seed> [steps]`: one seed of one arm on CPU, console output to `logs/<config>_s<seed>.log`, finish time appended to `logs/timing.log`. `logs/` is git-ignored (copy into the supplementary folder).
- Seeds run in parallel (5 at a time): `caffeinate -i bash -c 'printf "%s\n" 10 11 12 13 14 | xargs -P 5 -I{} bash scripts/run_arm.sh <config> {}'`.
- Parallel scaling test: 3 runs x 20,000 steps in parallel took 75.6 s vs about 64 s for one alone; each job uses about one core. Test runs are not used in results.
- Aggregation: `python scripts/aggregate_run.py exps/simple_spread/<run> results/raw/<run>.csv` (one row per training episode). `results/raw` is about 95 MB. Per-run evaluation: `python scripts/collect_eval.py` -> `results/raw/eval_episodes.csv`, `eval_final.csv`.

## 4. Run log
### 4.1 Main runs (all 2,000,000 steps, MacBook Pro M4)
| Arm | Config | Seed | Code Version | Launched | Time | CPU-hours (Total) |
|---|---|---|---|---|---|---|
| 1 | cfg_3ppo_221 | 10-14 | 04e26ba | 2026-12-05 | 2893, 2896, 2886, 2880, 2868 s (about 48 min) | ~4.0 |
| 2 | cfg_3ppo_221_comm | 10-14 | f243393 | 2026-12-05 | 6409, 6423, 6470, 6471, 6481 s (about 107-108 min) | ~9.0 |
| 3 | cfg_3ppo_221_commrew | 10-14 | 6ec59f7 | 2026-12-07 | 5949, 5980, 5980, 6007, 6010 s (about 99-100 min) | ~8.3 |
| 4 | cfg_3ppo_221_commfrz | 10-14 | 6ec59f7 | 2026-12-07 | 4861, 4867, 4906, 4909, 4929 s (about 81-82 min) | ~6.8 |
| 1 | cfg_3ppo_221 | 15-19 | 2f66b8f | 2026-12-08 | 3513, 3501, 3556, 3485, 3521 s (58–59 min) | ~4.9 |
| 2 | cfg_3ppo_221_comm | 15-19 | 2f66b8f | 2026-12-08 | 5580, 5574, 5598, 5598, 5655 s (93–94 min) | ~7.8 |
| 3 | cfg_3ppo_221_commrew | 15-19 | 2f66b8f | 2026-12-08 | 11876, 11945, 11897, 11888, 11805 s (197–199 min) | ~16.5 |
| 4 | cfg_3ppo_221_commfrz | 15-19 | 2f66b8f | 2026-12-08 | 7018, 7051, 7056, 7004, 7024 s (117 min) | ~9.8 |

## 5. Checks
- Repeatability. Before seeding the environment, two seed-11 runs (20,000 steps) differed by up to 10.29 in summed per-episode reward. After the fix, two seed-11 runs gave max absolute difference 0.0.
- With both new settings off (`ae_reward_coef = 0.0` and `ae_freeze_after = 0`), the patched code reproduced the pre-patch arm 2 run exactly (40,000 steps, seed 11, max abs difference 0.0).
- Arm 3 reward head (`scripts/check_ae_logs.py`, seed 11, 40,000 steps). Standardised reward-prediction loss fell from about 1.0 to 0.18-0.20 for bottom agents and from 1.1-1.3 to about 0.60 for middle agents; reconstruction loss fell as in arm 2 (bottom about 1.5 -> 0.12, middle about 0.65 -> 0.009). Training-set losses, one seed: shows the head learns, not that it helps PPO.
- Arm 4 freeze. With ae_freeze_after=10000 the run matched arm 2 (same seed) exactly for episodes 0-100 and first differed at episode 101, so global_step counts environment steps and the freeze acts at the intended step.

## 6. Reproduction of the Paper's Results (Arms 1 and 2)
Metric: team reward per step (sum over the 4 agents) in training episodes (100 steps each, sampled actions), mean over the stated episode window, then mean and 95% CI (t-distribution) across seeds. Regenerate: `python scripts/summarise_arms.py 3ppo_221 3ppo_221_comm` (reads `results/raw/`).

### 6.1 Method notes
- Paper curves: The paper (Fig. 3a, page 7) gives no table. `scripts/digitise_fig3a.py` renders the page at 500 dpi, picks out the 3PPO (pink) or 3PPO-comm (grey) line by legend colour, and converts pixels to episode/reward using the gridlines. Reading uncertainty about +/-0.2 (line thickness, overlap with other curves; the grey line is partly hidden before episode ~5,000).
- - Random-policy baseline:`scripts/random_baseline.py`, 200 episodes x seeds 10-14, uniform random actions, same unit
  - mpe2 1.1.1: -6.376 (SD over seeds 0.084)
  - original pettingzoo.mpe (pettingzoo 1.24.3, separate env `pz-old`): -6.376 (SD over seeds 0.084)
  - Reading: Identical. Arm 1 starts at -6.33 +/- 0.50 (episodes 0-9). Tests only random-play average reward, not every environment detail; 1.24.3 is the last PettingZoo version I found that still ships MPE, not necessarily the authors' version.

### 6.2 Baseline Reproduction Results (n=5, seeds 10-14)
#### Arm 1: 3PPO, identity messages (cfg_3ppo_221)
| Window | Mean +/- 95% CI | Per-seed values (10, 11, 12, 13, 14) | Paper (approx.) |
|---|---|---|---|
| Episodes 0-9 | -6.33 +/- 0.50 | -5.73, -6.14, -6.68, -6.69, -6.39 | -6.42 |
| Episodes 1900-1999 (~200k steps) | -4.04 +/- 0.17 | -3.95, -4.10, -4.01, -3.89, -4.24 | -3.92 |
| Episodes 9900-9999 (~1M steps) | -2.66 +/- 0.50 | -2.69, -2.39, -2.22, -2.69, -3.28 | -2.83 |
| Episodes 19900-19999 (2M steps) | -2.20 +/- 0.54 | -2.21, -2.19, -1.49, -2.56, -2.54 | -2.25 |

#### Arm 2: 3PPO-comm, reconstruction autoencoder (cfg_3ppo_221_comm)
| Window | Mean +/- 95% CI | Per-seed values (10, 11, 12, 13, 14) | Paper (approx.) |
|---|---|---|---|
| Episodes 0-9 | -6.66 +/- 0.52 | -6.00, -6.76, -6.54, -6.91, -7.08 | -6.25 |
| Episodes 1900-1999 (~200k steps) | -4.05 +/- 0.19 | -3.90, -4.31, -3.97, -4.01, -4.03 | -4.10 |
| Episodes 9900-9999 (~1M steps) | -3.24 +/- 0.24 | -3.54, -3.18, -3.14, -3.04, -3.29 | -3.07 |
| Episodes 19900-19999 (2M steps) | -2.78 +/- 0.44 | -3.22, -2.87, -2.33, -2.96, -2.52 | -2.68 |

Reading (n=5): all eight paper values fall inside my 95% intervals. Arm 2 lies below arm 1 from about episode 5,000, as in the paper. At 2M steps the n=5 intervals overlap (-2.20 +/- 0.54 vs -2.78 +/- 0.44). So with 5 seeds the gap of about 0.6 is not clearly established. The paper's heuristic line (about -2.3, by eye) is near my arm 1 final value.

### 6.3 With n=10 (seeds 10-19), arm 2 vs arm 1
- Final (training): -0.446 [-0.822, -0.070], Welch p=0.023. AUC: -0.299 [-0.525, -0.073], p=0.013. 
- Final evaluation (greedy): -0.447 [-0.871, -0.024], p=0.040 

Only just excludes 0; 10 evaluation episodes per run are noisier. The paper’s finding (3PPO-comm worse than 3PPO) is reproduced with moderate evidence.

### 6.3 Figures
- `figures/learning_curves.png`: my intervals (window-averaged), paper curves dotted.
- `figures/learning_curves_paper_style.png`: intervals computed the repo-plotter way.
- `figures/learning_curves_all_arms.png`: all four arms, full training and zoom.
- `figures/final_reward_by_arm.png`: per-seed final reward with mean +/- 95% CI.

## 7. Contribution (Arms 3 and 4)

### 7.1 Contribution Results (n=10 per arm; seeds 10-19; scripts/compare_arms.py).

Final = per-seed mean team reward per step over episodes 19,900-19,999; mean +/- 95% CI over seeds.

| Arm | Final | AUC | Median steps to -3.0 (runs never reaching it) |
|---|---|---|---|
| 1: 3PPO identity | -2.251 +/- 0.326 | -3.023 +/- 0.214 | 742,400 (0/10) |
| 2: 3PPO-comm | -2.697 +/- 0.235 | -3.322 +/- 0.102 | 1,070,800 (1/10) |
| 3: + reward prediction | -2.465 +/- 0.369 | -3.145 +/- 0.209 | 804,400 (0/10) |
| 4: frozen autoencoder | -2.436 +/- 0.346 | -3.174 +/- 0.160 | 968,850 (0/10) |

Statistical comparisons between experimental arms

Welch's t-test: Difference in means [95% confidence interval], p-value.
| Comparison | Final Reward: difference [95% CI] | p-value | AUC: difference [95% CI] | p-value |
|---|---|---|---|---|
| Arm 3 - Arm 2 | +0.232 [-0.179, +0.644] | 0.248 | +0.177 [-0.045, +0.400] | 0.108 |
| Arm 4 - Arm 2 | +0.261 [-0.131, +0.653] | 0.176 | +0.149 [-0.030, +0.327] | 0.096 |
| Arm 2 - Arm 1 (reproduction) | -0.446 [-0.822, -0.070] | 0.023 | -0.299 [-0.525, -0.073] | 0.013 |

### 7.2 Final evaluation (greedy actions, 10 episodes per run, `scripts/collect_eval.py`):

| Arm | Mean +/- 95% CI | Per-seed (10-19) |
|---|---|---|
| 1: 3PPO identity | -2.132 +/- 0.369 | -2.28, -2.11, -1.24, -2.37, -2.49, -2.10, -2.14, -2.74, -2.60, -1.24 |
| 2: 3PPO-comm | -2.579 +/- 0.263 | -2.85, -2.99, -2.19, -2.87, -2.13, -2.10, -3.01, -2.42, -2.39, -2.83 |
| 3: + reward prediction | -2.302 +/- 0.344 | -2.55, -2.08, -2.02, -1.67, -2.96, -1.82, -2.97, -2.80, -1.95, -2.20 |
| 4: frozen autoencoder | -2.347 +/- 0.427 | -1.96, -3.16, -1.89, -2.99, -2.09, -1.82, -3.02, -1.43, -2.71, -2.41 |

Welch's t-test: Difference in means [95% confidence interval], p-value.
| Comparison | Final Reward: difference [95% CI] | p-value |
|---|---|---|
| Arm 3 - Arm 2 | +0.277 [-0.127, +0.681] | 0.166 |
| Arm 4 - Arm 2 | +0.232 [-0.241, +0.705] | 0.312 |
| Arm 2 - Arm 1 | -0.447 [-0.871, -0.024] | 0.040 |

### 7.3 Interpretation
Neither arm 3 nor arm 4 is distinguishable from arm 2, on training or evaluation reward. Point estimates are positive and the arms order consistently on every metric (arm 1 best, then arms 3 and 4, arm 2 worst), but that ordering is exploratory and cannot be told apart from chance. 

Evaluation uses greedy actions (`act()` takes the argmax; checked in `base_ppo.py`), training samples actions (`act_train()`), so absolute values are not comparable between the two. The -3.0 threshold was chosen from the first-batch values of arms 1 and 2.

### 8. Open Items
- Run `scripts/random_baseline.py` with mpe2 and with the original PettingZoo (separate env, `pettingzoo==1.24.3`), and record both outputs here.
- Mechanism analysis: final `ae_reward_loss` and `ae_rec_loss` for all arm 3 runs; autoencoder fit at 200,000 steps in arm 4.
- Verify the mpe2 reward formula in my installed copy (section 1).
- `requirements.txt`: remove local-path lines; add install notes (editable install `pip install -e . --no-deps`, Box2D via conda).
- README (task, source and commit, inherited vs own code, install, commands, runtime and hardware, regenerate every figure, limitations, AI-use statement).
- Supplementary zip: check Canvas size limit for `results/raw` (about 95 MB); `.csv.gz` is readable by pandas if needed.
- Paper outline, then writing.
