# AGENTS.md

FB / soft FB, ANFIS, BLS, and latent adaptation (LoLA, ReLA, CEM, CMA-ES, OpTI-BFM, OpTI-BFM-TS) on top of the authors' zero-shot RL codebase (`enjeeneer/zero-shot-rl`). Code removed in the restructure (other baselines, REINFORCE, `tasks/`) is in the git tag `archive/pre-restructure`.

## Environment & Running

Run everything from the repo root with `uv`, e.g.:
- `uv run python -m zero_shot_rl.train exorl fb walker rnd --eval_tasks stand walk run flip`
- `uv run python -m zero_shot_rl.finetune anfis_z --config configs/adapt/lola_z_quadruped.yaml ...`

In a git worktree, point `UV_PROJECT_ENVIRONMENT` at the main checkout's `.venv` (handled automatically by `./scripts/verify.sh`).

## Verify

Run before every commit:
- Default suite (ruff + `tests/`): `./scripts/verify.sh`
- Specific test file(s): `./scripts/verify.sh tests/test_foo.py`

## Code & Research Rules

- New agents go in new modules (e.g. `zero_shot_rl/agents/<name>/`) rather than editing existing agents; changes to upstream code that can alter training or evaluation go behind a new flag/config key keeping the original default.
- Aggregate trained-agent scores over seeds with `zero_shot_rl.analysis.table6_aggregate` (Table 6 of Jeen et al. 2024).

## Data Rules

- Save checkpoints with `AbstractAgent.save` (class, constructor arguments, and `state_dict`) and load with `load_agent`; never pickle whole objects (enforced by `tests/test_no_pickle.py`).
- `.gitignore` covers `artifacts/` (training runs go to `artifacts/runs/<algo>/<run_name>/`: `run.json`, `metrics.jsonl`, `checkpoints/<step>.pt`; see `zero_shot_rl/runs.py`) and `datasets/`.

## Docs Convention

Docs live in `docs/` (`index.md` topic overview table, `log.md` chronological log, and `docs/<topic>/` with `index.md`, `<exp>.md`, `figures/`) and build via `./scripts/docs.sh build|serve`. Experiment configs live in `configs/<topic>/`.
