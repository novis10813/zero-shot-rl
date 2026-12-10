---
name: verify
description: Drive the zero-shot-rl command-line tools (FB / soft FB training, checkpoint evaluation, latent adaptation with anfis_z, episode recording) on real datasets and checkpoints, and capture evidence that a change works. Use after changing training, evaluation, adaptation, inference or data loading code, before claiming the change works.
---

# Verify zero-shot-rl

The product is a set of Python CLIs run from the repository root. There is no server: each check is one
short command run with a small budget, writing into its own evidence directory. Unit tests and goldens
(`./scripts/verify.sh`) are a separate gate; this skill runs the real commands on real data.

## Launch

1. Once per checkout: `uv sync`. In a git worktree without its own `.venv`, either run `uv sync` there or
   `export UV_PROJECT_ENVIRONMENT=<main checkout>/.venv` (what `scripts/verify.sh` does).
2. Every command below needs `MUJOCO_GL=egl` (headless rendering) and runs from the repo root.
3. Pick a GPU that is not busy (`nvidia-smi`), and prefix commands with `CUDA_VISIBLE_DEVICES=<i>`.
   Without a GPU the commands run on CPU, much slower.
4. Make the evidence directory for this run and use it for every output:

   ```bash
   EV=artifacts/verify/$(date -u +%Y%m%dT%H%M%SZ)-<short-change-name>; mkdir -p "$EV"
   ```

   `artifacts/` is git-ignored and kept. Never write into `artifacts/runs/` or `artifacts/T6*`: those are
   research records.

Ready means `scripts/doctor.sh` exits 0.

## Doctor

```bash
.claude/skills/verify/scripts/doctor.sh
```

Read-only. Checks the venv, that the package imports and egl renders a walker frame, which datasets and
FB checkpoints exist, and prints GPU memory. Run it first, and again whenever a command fails strangely.
Only `datasets/walker/rnd` may exist locally; features that need another domain report that as a failure.

## Drive

One file per feature in `features/` (index in `features/README.md`), each with the exact command at a
budget that finishes in minutes. Always:

- run the command through `tee "$EV/<feature>.log"` so the full output is kept;
- keep budgets small with the flags each feature names, never by editing configs in `configs/`;
- compare against a known value when the feature gives one (for example the walker checkpoint IQM).

Isolation: every command writes only where its flags point (`--runs_dir`, `--out_dir`, `--out`,
`--video_dir`), so two runs with different `$EV` can run side by side on different GPUs. `anfis_z`
refuses to overwrite an existing `table6.csv`; use a fresh `$EV` rather than deleting.

## Evidence

A proof is:

- the command line and its log (`$EV/<feature>.log`), including the printed metrics;
- the files the command wrote, listed with `ls -la` into `$EV/files.txt`, and the key values read back
  from them (for example `run.json`'s `git.commit` matches `git rev-parse HEAD`, or a checkpoint loads with
  `load_agent`);
- `git rev-parse HEAD` and `git status --short` in `$EV/git.txt`, so the proof names the code it ran.

Exercise the CLI as a user would. Do not call internal functions to stand in for a command, and do not
lower a budget below what the feature file gives, which is chosen so that every stage (data load, z
inference, update, evaluation, write) still runs.

## Cleanup

The commands exit by themselves. If you started one in the background, stop it by its PID (`kill <pid>`),
never by process name: other people's training jobs run on the same GPUs. Leave `$EV` in place: it is the
evidence. Scratch you created outside `$EV` (none of the recipes create any) is yours to remove.

## Helpers

- `.claude/skills/verify/scripts/doctor.sh`: the doctor above; exit 0 means ready.
