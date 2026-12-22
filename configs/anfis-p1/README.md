# Priority 1: IF-THEN tables and rule editing

Code: `zero_shot_rl/analysis/anfis_p1/`. Constants are frozen in its `config.py`. Plan: `docs/anfis-semantic-viz/p1-explainability-editing-plan.md`.

Each command is `uv run python -m zero_shot_rl.analysis.anfis_p1.<module>`. Rollout commands need `MUJOCO_GL=egl`.

| Step | Command | Device |
|---|---|---|
| Stage 0 (Task 1.2) | `align_o1` | CPU |
| Check inputs | `run_editing --domain walker --dry-run` | CPU |
| Task 1.1 states | `run_rollouts --domain walker` | GPU |
| Task 1.1 tables | `if_then --domain walker` | CPU |
| Task 1.3 | `run_editing --domain walker` | GPU |
| Task 1.4 | `selection_criterion` | CPU |

For `point_mass_maze`, `run_editing` needs a staged reference set (`--reference-set`): an `.npz` with `sensors` and either `backward` or `obs`.
