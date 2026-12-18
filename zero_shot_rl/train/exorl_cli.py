"""Argument parsing for zero_shot_rl.train.main_exorl, importable without side effects."""

from argparse import ArgumentParser

from zero_shot_rl.utils import BASE_DIR

# Hyperparameters that fall back to config.yaml unless given on the command line.
CONFIG_OVERRIDES = ("batch_size", "q_aggregation", "z_radius_dist", "eval_z_norm")


def build_parser():
    parser = ArgumentParser()
    parser.add_argument("algorithm", type=str, choices=["fb", "soft_fb"])
    parser.add_argument("domain_name", type=str)
    parser.add_argument("exploration_algorithm", type=str)
    parser.add_argument("--wandb_logging", type=str, default="False")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_seed", type=int, default=0,
                        help="evaluation episode i runs in an environment seeded with eval_seed + i")
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--z_dimension", type=int, default=50)
    parser.add_argument("--train_task", type=str)
    parser.add_argument("--dataset_transitions", type=int, default=100000)
    parser.add_argument("--eval_tasks", nargs="+", required=True)
    parser.add_argument("--learning_steps", type=int, default=1000000)
    parser.add_argument("--z_inference_steps", type=int, default=10000)
    parser.add_argument("--run_name", type=str, default=None,
                        help="run directory name (default: <domain>-<dataset>-seed<seed>-<UTC time>)")
    parser.add_argument("--runs_dir", type=str, default=str(BASE_DIR / "artifacts" / "runs"),
                        help="runs go to <runs_dir>/<algorithm>/<run_name>")
    parser.add_argument("--action_condition_index", type=int)
    parser.add_argument("--action_condition_value", type=float)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="override config.yaml batch_size")
    parser.add_argument("--q_aggregation", type=str, default=None, choices=["mean", "min"],
                        help="soft_fb only: override config.yaml q_aggregation")
    parser.add_argument("--z_radius_dist", type=str, default=None,
                        choices=["uniform_volume", "uniform_radius"],
                        help="soft_fb only: override config.yaml z_radius_dist")
    parser.add_argument("--eval_z_norm", type=float, default=None,
                        help="soft_fb only: override config.yaml eval_z_norm")
    return parser


def apply_cli_overrides(config, args):
    """Merge parsed args into config; CONFIG_OVERRIDES left as None keep their config.yaml value."""
    config.update(
        {k: v for k, v in vars(args).items() if k not in CONFIG_OVERRIDES or v is not None}
    )
    return config
