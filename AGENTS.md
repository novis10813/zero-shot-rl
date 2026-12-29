# AGENTS.md

Offline zero-shot RL with Forward-Backward (FB) representations on ExORL / DMC (walker, quadruped,
point_mass_maze): FB and soft FB training, ANFIS and BLS task latents, and latent adaptation of a
frozen FB agent (LoLA, ReLA, CEM, CMA-ES, OpTI-BFM, OpTI-BFM-TS). Built on `enjeeneer/zero-shot-rl`;
code removed in the 2026-12 restructure (other baselines, REINFORCE, `tasks/`) is in the git tag
`archive/pre-restructure`.

## Run

`uv sync` once; the package is installed, so no `PYTHONPATH`. Entry points (`--help` lists commands):

- `uv run python -m zero_shot_rl.train exorl fb walker rnd --eval_tasks stand walk run flip`
- `uv run python -m zero_shot_rl.eval {checkpoint,bls_z,latents,record_episode,video} ...`
- `uv run python -m zero_shot_rl.finetune {anfis_z,online_inference} ...` (configs in `configs/adapt/`)
- Rendering needs `MUJOCO_GL=egl`.
- Datasets live at `datasets/<domain>/<exploration>/dataset.npz`. From the repo root,
  `uv run python -m zero_shot_rl.data.exorl_reformatter walker_rnd` downloads one with `download.sh` and
  packs it into that file, deleting the downloaded episode files.
- W&B logging is off by default; pass `--wandb_logging True` to training to turn it on.

## Verify

`./scripts/verify.sh` (ruff + `tests/`) before every commit; `./scripts/verify.sh tests/test_x.py` for
one file. In a git worktree it reuses the main checkout's `.venv`.

## Where code goes

Packages are layered; each imports only lower layers (`tests/test_layout.py`):

| Layer | Package | Holds |
|---|---|---|
| 0 | `utils`, `provenance` | seeding, `BASE_DIR`; sha256, `no_clobber` |
| 1 | `envs`, `runs`, `cli` | DMC tasks, rewards, sensors, shifted dynamics; `RunDir`; CLI dispatch |
| 2 | `inference` | the only environment loops (below) and `metrics.iqm` |
| 3 | `agents` | FB, soft FB, replay buffer, training workspace |
| 4 | `latent`, `data` | ANFIS, BLS, latent geometry, task z; the dataset reference set |
| 5 | `adapt` | one module per adaptation algorithm, shared `common`, `latents`, `candidates` |
| 6 | `train`, `eval`, `finetune`, `analysis` | CLIs and per-topic analyses; nothing imports them |

- Reuse `zero_shot_rl.inference` instead of writing an environment loop, an IQM or an ffmpeg call:
  `rollout(agent, envs, z, reward_fn=, probes=, record=, max_steps=) -> Episode`, `make_envs`,
  `policy`, `replay` / `restore_state` (stored physics states), `render` / `write_video`,
  `save_episode` / `load_episode`, `iqm`. If it lacks something, extend it there.
- Only online learners that update between environment steps keep their own loops; they are listed,
  with the reason, in `ENV_LOOP_EXCEPTIONS` of `tests/test_layout.py`.
- An analysis for a research topic goes in `zero_shot_rl/analysis/<topic>/`, named after `docs/<topic>`
  or `configs/<topic>` (dashes become underscores).
- New agents go in new modules (`zero_shot_rl/agents/<name>/`); new adaptation algorithms in
  `zero_shot_rl/adapt/<name>.py`, registered in `build_updater` and covered by `tests/test_adapt_golden.py`.

## Numbers

- Evaluation episode `i` runs in an environment seeded with `eval_seed + i` (default 0), with the
  deterministic clipped actor mean; reported scores are IQMs. Aggregate seeds with
  `zero_shot_rl.analysis.table6_aggregate` (Table 6 of Jeen et al. 2024), which reads run directories.
- `tests/golden/` pins the outputs of every adaptation algorithm and the `anfis_z` CLI. A refactor must
  leave them unchanged. Regenerate (`GOLDEN_UPDATE=1`) only for an intended behaviour change.
- A change that alters reported numbers gets a `docs/log.md` entry with before/after values on a named
  checkpoint; numbers from before it are not compared with numbers after it.

## Data

- Training writes `artifacts/runs/<algo>/<run_name>/` (`zero_shot_rl/runs.py`): `run.json` (command,
  git commit and dirty flag, config), `metrics.jsonl`, `checkpoints/<step>.pt`. FB runs migrated from
  the old experiment folders are there too; `artifacts/runs/MIGRATION.json` maps their old paths.
- A saved model is a dict of its constructor arguments and `state_dict`, loaded with
  `weights_only=True`; nothing pickles whole objects (`tests/test_no_pickle.py`). Agents use
  `AbstractAgent.save` / `load_agent`, ANFIS `ANFIS.save` / `load_anfis`, adaptation latents
  `LatentParam.save_checkpoint` / `load_latent_checkpoint`.
- Publish generated files with `provenance.no_clobber`; never overwrite earlier results.
- `artifacts/` and `datasets/` are git-ignored. `artifacts/T6*` hold the T6.x experiment records that
  configs and docs reference; keep them.
- `exorl_reformatter.py` packs episodes in unsorted `os.listdir` order, so the same episodes can give a
  different `dataset.npz` SHA256 (idlab1 quadruped `rnd`: `/home/sam/zsrl-datasets` `ccba6436...` and
  `datasets/` `7660cb64...` hold the same 10,000 episode CRCs; $z_r$ cos 0.9967-0.9968). Compare zip member
  sets and per-member CRCs before treating a SHA256 mismatch as a different dataset.

## Docs

`docs/index.md` lists topics, `docs/log.md` is the dated log (append an entry for each finished piece of
work), and `docs/<topic>/` holds plans, reports and figures. Experiment configs live in
`configs/<topic>/`. Build with `./scripts/docs.sh build|serve`.
