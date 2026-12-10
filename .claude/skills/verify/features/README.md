# Feature map

One file per user-facing command. Each gives the path a user takes, the exact command at a budget that
runs every stage in under a minute on one GPU (walker, `datasets/walker/rnd`), and the end state that
proves it worked. Values below were observed at commit `3b0a6e4`.

| Feature | Command | File |
|---|---|---|
| Train FB / soft FB | `python -m zero_shot_rl.train exorl ...` | [train.md](train.md) |
| Evaluate a checkpoint | `python -m zero_shot_rl.eval checkpoint ...` | [evaluate.md](evaluate.md) |
| Adapt a task latent | `python -m zero_shot_rl.finetune anfis_z ...` | [adapt.md](adapt.md) |
| Record episodes and videos | `python -m zero_shot_rl.eval record_episode ...` | [record.md](record.md) |

Not mapped yet: `eval bls_z`, `eval latents`, `eval video`, `finetune online_inference`, and
`data.exorl_reformatter` (downloads from the network and deletes the downloaded files; do not drive it
against `datasets/` that already exist).
