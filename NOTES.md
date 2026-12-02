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
| 2026-12-02 | 3ppo_221_comm__a4_s11 | cfg_3ppo_221_comm | 11 | 40,000 | 1m03s training | Arm-2 test. About 630 steps/s vs about 960 for arm 1. |

## Things that did not work
- Intel conda was active at first (x86_64). Fixed by creating a new env with Miniforge.
- Box2D missing at first run. Fixed with `conda install -c conda-forge box2d-py`.

## Open questions
- Eval episode length is 1,000 steps but training episodes are 100. Must match before reporting numbers.
- Is `mpe2` equivalent to the old `pettingzoo.mpe`? Not yet checked.

## Code version for arm 1 and arm 2 runs: commit 406e038