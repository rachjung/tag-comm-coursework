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

## Run log
|    Date    |      Run ID      |     Command summary     | Seed |  Steps  |            Time            |
|------------|------------------|-------------------------|------|---------|----------------------------|
| 2026-12-02 | 3ppo_221__a4_s10 | cfg_3ppo_221, --cuda -1 |  10  |  2,000  |            ~1 s            |
| 2026-12-02 | 3ppo_221__a4_s11 | cfg_3ppo_221, --cuda -1 |  11  |  20,000 | 20 s training, 1m04s total | 

|      Run ID      |   Results/Notes
|------------------|-----------------------------------------------------------------------------------------------------------------------|
| 3ppo_221__a4_s10 | Smoke test passed. No PPO update (buffer is 2,048). Eval reward about -90,000 per agent (untrained, 1,000-step eval). |
| 3ppo_221__a4_s11 | Eval reward about -1,383 per agent. Speed about 968 steps/s.                                                          |

## Things that did not work
- Intel conda was active at first (x86_64). Fixed by creating a new env with Miniforge.
- Box2D missing at first run. Fixed with `conda install -c conda-forge box2d-py`.

## Open questions
- Eval episode length is 1,000 steps but training episodes are 100. Must match before reporting numbers.
- Is `mpe2` equivalent to the old `pettingzoo.mpe`? Not yet checked.