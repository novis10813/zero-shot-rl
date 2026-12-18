import unittest
from contextlib import redirect_stderr
from io import StringIO

import yaml

from zero_shot_rl.train.exorl_cli import CONFIG_OVERRIDES, apply_cli_overrides, build_parser
from zero_shot_rl.utils import BASE_DIR

BASE_ARGV = ["walker", "rnd", "--eval_tasks", "walker_walk"]


def load_config(algo):
    with open(BASE_DIR / "zero_shot_rl" / "agents" / algo / "config.yaml", "rb") as f:
        return yaml.safe_load(f)


def merged(algo, *flags):
    args = build_parser().parse_args([algo, *BASE_ARGV, *flags])
    return apply_cli_overrides(load_config(algo), args)


class MainExorlCliTests(unittest.TestCase):
    def test_omitting_flags_keeps_config_yaml_defaults(self):
        for algo in ("fb", "soft_fb"):
            with self.subTest(algo=algo):
                base = load_config(algo)
                config = merged(algo)
                for key in CONFIG_OVERRIDES:
                    self.assertEqual(config.get(key), base.get(key), key)
                    self.assertEqual("q_aggregation" in config, "q_aggregation" in base)

    def test_each_flag_overrides_config_with_exact_value(self):
        cases = [
            ("--batch_size", "256", "batch_size", 256),
            ("--q_aggregation", "min", "q_aggregation", "min"),
            ("--z_radius_dist", "uniform_radius", "z_radius_dist", "uniform_radius"),
            ("--eval_z_norm", "0.5", "eval_z_norm", 0.5),
        ]
        for flag, raw, key, expected in cases:
            with self.subTest(flag=flag):
                config = merged("soft_fb", flag, raw)
                self.assertEqual(config[key], expected)
                self.assertIs(type(config[key]), type(expected))

    def test_existing_none_defaults_still_written_to_config(self):
        config = merged("soft_fb")
        for key in ("train_task", "run_name", "action_condition_index",
                    "action_condition_value", "dataset_path"):
            self.assertIn(key, config)
            self.assertIsNone(config[key])

    def test_invalid_choices_rejected(self):
        for flag, bad in (("--q_aggregation", "max"), ("--z_radius_dist", "gaussian")):
            with self.subTest(flag=flag), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    build_parser().parse_args(["soft_fb", *BASE_ARGV, flag, bad])
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
