# zero-shot-rl

Offline zero-shot RL with Forward-Backward (FB) representations on ExORL / DeepMind Control
(walker, quadruped, point_mass_maze). The repository trains FB and soft FB agents, infers task
latents with ANFIS and BLS, and adapts the latent of a frozen FB agent at test time with LoLA, ReLA,
CEM, CMA-ES, OpTI-BFM and OpTI-BFM-TS.

It started from [enjeeneer/zero-shot-rl](https://github.com/enjeeneer/zero-shot-rl), the code for
[Zero-Shot Reinforcement Learning from Low Quality Data](https://arxiv.org/abs/2309.15178) (Jeen,
Bewley and Cullen, NeurIPS 2024). Its other baselines (CQL, TD3, GC-IQL, SF, VC-FB, MC-FB) and D4RL
support were removed; they are in the git tag `archive/pre-restructure`.

## Setup

Python 3.9 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

Rendering (videos, headless servers) needs `MUJOCO_GL=egl`.

## Data

Datasets come from [ExORL](https://github.com/denisyarats/exorl). To download one and pack it into
`datasets/<domain>/<exploration>/dataset.npz`:

```bash
uv run python -m zero_shot_rl.data.exorl_reformatter walker_rnd
```

The argument is `<domain>_<exploration>`, for example `quadruped_rnd` or `point_mass_maze_rnd`. The
downloaded episode files are deleted once `dataset.npz` is written.

## Train

```bash
uv run python -m zero_shot_rl.train exorl fb walker rnd --eval_tasks stand walk run flip
```

`soft_fb` in place of `fb` trains soft FB; `scripts/train.sh` wraps the same command with defaults.
Each run writes `artifacts/runs/<algo>/<run_name>/` with `run.json` (command, commit, config),
`metrics.jsonl` and `checkpoints/<step>.pt`. W&B logging is off unless `--wandb_logging True`.

## Evaluate

```bash
uv run python -m zero_shot_rl.eval checkpoint <checkpoint.pt> walker \
  --dataset_path datasets/walker/rnd/dataset.npz --eval_tasks stand walk run flip
```

Episode `i` runs in an environment seeded with `--eval_seed + i`, and scores are reported as IQMs.
`python -m zero_shot_rl.eval --help` lists the other commands (BLS latents, stored latents, videos).

## Adapt a task latent

```bash
uv run python -m zero_shot_rl.finetune anfis_z \
  --config configs/adapt/lola_z_quadruped.yaml --checkpoint <checkpoint.pt> \
  --dataset_path datasets/quadruped/rnd/dataset.npz --out_dir <out_dir>
```

`configs/adapt/` holds a config per method and domain; each sets `algo` (`lola`, `rela`, `cem`, `cmaes`,
`optibfm`, `optibfm_ts`) and `param` (`z` adapts the latent directly, `anfis` adapts ANFIS rule
parameters). `--algo` and `--param` override them.

## Development

- `AGENTS.md`: where code goes, which rules protect reported numbers, and how runs are stored.
- `./scripts/verify.sh` runs ruff and the tests.
- `docs/` holds experiment plans, reports and the dated log; `./scripts/docs.sh serve` builds the site.

## Citation

The FB baseline and the ExORL protocol follow:

```bibtex
@article{jeen2024,
  url = {https://arxiv.org/abs/2309.15178},
  author = {Jeen, Scott and Bewley, Tom and Cullen, Jonathan M.},
  title = {Zero-Shot Reinforcement Learning from Low Quality Data},
  journal = {Advances in Neural Information Processing Systems 38},
  year = {2024},
}
```

## License

MIT, see `LICENSE`.
