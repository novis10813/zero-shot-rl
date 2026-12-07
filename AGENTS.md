# AGENTS.md

Baselines, modified RL functions, and FB latent experiments on top of the authors' zero-shot RL codebase (`enjeeneer/zero-shot-rl`).

## Environment & Running

Run everything from the repo root with `uv`, e.g.:
- `uv run python -m zero_shot_rl.train.main_exorl fb walker rnd`
- `PYTHONPATH=. uv run python -m zero_shot_rl.latent.infer`

In a git worktree, point `UV_PROJECT_ENVIRONMENT` at the main checkout's `.venv` (handled automatically by `./scripts/verify.sh`).

## Verify

Run before every commit:
- Default suite (ruff + `tests/`): `./scripts/verify.sh`
- Specific test file(s): `./scripts/verify.sh tests/test_foo.py`
- Single legacy task / all frozen legacy tasks: `./scripts/verify.sh --task <task>` or `./scripts/verify.sh --legacy-tasks`

## Code & Research Rules

- New baselines go in new modules (e.g. `agents/<name>/`) rather than editing existing agents; changes to upstream code that can alter training or evaluation go behind a new flag/config key keeping the original default.
- Aggregate trained-agent scores over seeds with `analysis.table6_aggregate` (Table 6 of Jeen et al. 2024).

## Data Rules

- Save checkpoints with `AbstractAgent.save` (class, constructor arguments, and `state_dict`) and load with `load_agent`; never pickle whole objects (enforced by `tests/test_no_pickle.py`).
- `.gitignore` covers `artifacts/`, `datasets/`, and `agents/*/saved_models/`.

## Docs Convention

Docs live in `docs/` (`index.md` task overview table, `log.md` chronological log, and `docs/<task-slug>/` with `index.md`, `<exp>.md`, `figures/`) and build via `./scripts/docs.sh build|serve` (which also stages frozen `tasks/*/REPORT.md` + `figures/`). Do not modify or move existing `tasks/` directories.
