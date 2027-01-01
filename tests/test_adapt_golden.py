"""Golden outputs of every latent-adaptation algorithm on a tiny FB and the real walker env.

Each case runs ``train_task`` with a small budget and compares the evaluation IQMs, the
training rows and the final latent against ``tests/golden/adapt/<case>.json``. The goldens
were generated before the restructure of the adaptation code, so any refactor that changes a
number fails here.

Regenerate (only for an intended behaviour change):
    GOLDEN_UPDATE=1 uv run python -m unittest tests/test_adapt_golden.py
"""

import copy
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.adapt.latents import load_latent_checkpoint
from zero_shot_rl.finetune.anfis_z import DEFAULT_CONFIG, train_task
from zero_shot_rl.adapt.optibfm.fb import FBModel

GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "adapt"
UPDATE = os.environ.get("GOLDEN_UPDATE") == "1"
BUDGET = 60
EVAL_EVERY = 30

CASES = {
    "lola_anfis_bootstrap": ("lola", "anfis", {"horizon": 5, "num_start_states": 2, "num_latents": 3, "bootstrap": True, "init_state_prob": 0.5}),
    "lola_z_no_bootstrap": ("lola", "z", {"horizon": 5, "num_start_states": 2, "num_latents": 3, "bootstrap": False, "init_state_prob": 0.5}),
    "rela_anfis_residual": ("rela", "anfis", {"use_residual": True, "residual_hidden_dim": 16, "scratch_hidden_dim": 16, "batch_size": 8, "warmup_steps": 10, "utd": 2, "actor_update_freq": 2, "log_every_env_steps": 30}),
    "rela_z_scratch": ("rela", "z", {"use_residual": False, "residual_hidden_dim": 16, "scratch_hidden_dim": 16, "batch_size": 8, "warmup_steps": 10, "utd": 2, "actor_update_freq": 2, "log_every_env_steps": 30}),
    "cem_anfis_episode": ("cem", "anfis", {"horizon": None, "episode_steps": 15, "pop_size": 2, "num_elites": 1, "param_scope": "all"}),
    "cem_z_lookahead": ("cem", "z", {"horizon": 5, "num_start_states": 1, "pop_size": 6, "num_elites": 2, "bootstrap": True}),
    "cmaes_anfis_lookahead": ("cmaes", "anfis", {"horizon": 5, "num_start_states": 1, "pop_size": 6, "bootstrap": True, "diagonal": True, "param_scope": "consequent"}),
    "cmaes_z_episode": ("cmaes", "z", {"horizon": None, "episode_steps": 5, "pop_size": 6, "diagonal": False}),
    "optibfm_z": ("optibfm", "z", {"episode_steps": 15, "candidates": 16}),
    "optibfm_ts_z": ("optibfm_ts", "z", {"episode_steps": 15}),
}


def _tiny_fb() -> FB:
    torch.manual_seed(0)
    agent = FB(
        observation_length=24,
        action_length=6,
        preprocessor_hidden_dimension=16,
        preprocessor_output_dimension=8,
        preprocessor_hidden_layers=1,
        preprocessor_activation="relu",
        z_dimension=12,
        forward_hidden_dimension=16,
        forward_hidden_layers=1,
        forward_number_of_features=2,
        backward_hidden_dimension=16,
        backward_hidden_layers=1,
        actor_hidden_dimension=16,
        actor_hidden_layers=1,
        forward_activation="relu",
        backward_activation="relu",
        actor_activation="relu",
        actor_learning_rate=1e-4,
        critic_learning_rate=1e-4,
        learning_rate_coefficient=1.0,
        orthonormalisation_coefficient=1.0,
        discount=0.98,
        batch_size=16,
        z_mix_ratio=0.5,
        gaussian_actor=False,
        std_dev_clip=0.3,
        std_dev_schedule="0.2",
        tau=0.01,
        device=torch.device("cpu"),
        name="fb",
    )
    agent.eval()
    return agent


def _cfg(algo: str, param: str, overrides: dict) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["anfis"]["sensors"] = {
        "torso_height": {"enabled": True, "num_terms": 2},
        "torso_upright": {"enabled": True, "num_terms": 2},
    }
    cfg["warmstart"]["steps"] = 10
    cfg["eval"]["eval_episodes"] = 1
    cfg["eval"]["eval_seed_start"] = 0
    cfg["algo"] = algo
    cfg["param"] = param
    cfg["budget"]["max_env_steps"] = BUDGET
    cfg["budget"]["eval_every_env_steps"] = EVAL_EVERY
    cfg[algo].update(overrides)
    return cfg


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().double().reshape(-1).tolist()
    if isinstance(value, np.ndarray):
        return value.astype(np.float64).reshape(-1).tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _run(algo: str, param: str, overrides: dict) -> dict:
    agent = _tiny_fb()
    torch.manual_seed(0)
    obs = torch.randn(32, 24)
    feats = torch.randn(32, 2)
    rewards = torch.rand(32, 1)
    with torch.no_grad():
        backward = agent.FB.backward_representation(obs).detach()
    with tempfile.TemporaryDirectory() as tmp:
        res = train_task(
            task="stand",
            task_index=0,
            domain="walker",
            agent=agent,
            features=feats if param == "anfis" else None,
            backward_repr=backward,
            target_rewards=rewards,
            reward_fn=lambda physics: float(physics.torso_upright()),
            cfg=_cfg(algo, param, overrides),
            dynamics=None,
            out_dir=Path(tmp),
            device=torch.device("cpu"),
            fb_model=FBModel(agent, obs) if algo.startswith("optibfm") else None,
        )
        _, final = load_latent_checkpoint(Path(tmp) / "models" / "stand_final.pt")
    rows = [{k: v for k, v in row.items() if "time" not in k and "sec" not in k} for row in res["train_rows"]]
    return _plain({"iqm_by_step": res["iqm_by_step"], "train_rows": rows, "final_z": final["z"]})


def _assert_close(test: unittest.TestCase, got, want, path="") -> None:
    if isinstance(want, dict):
        test.assertEqual(sorted(got), sorted(want), path)
        for k in want:
            _assert_close(test, got[k], want[k], f"{path}.{k}")
    elif isinstance(want, list):
        test.assertEqual(len(got), len(want), path)
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_close(test, g, w, f"{path}[{i}]")
    elif isinstance(want, float):
        if math.isnan(want):
            test.assertTrue(math.isnan(got), path)
        else:
            test.assertTrue(math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-6), f"{path}: {got} != {want}")
    else:
        test.assertEqual(got, want, path)


class ZeroUpdateBestTest(unittest.TestCase):
    def test_rela_eval_before_the_first_actor_update_cannot_become_best(self):
        agent = _tiny_fb()
        obs = torch.randn(32, 24)
        with torch.no_grad():
            backward = agent.FB.backward_representation(obs).detach()
        overrides = {**CASES["rela_z_scratch"][2], "actor_warmup_steps": 45}
        # baseline, step 0, step 30 (no actor update yet), step 60: the un-updated latent scores higher
        scores = iter([5.0, 100.0, 90.0, 1.0])
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "zero_shot_rl.finetune.anfis_z.evaluate_zs",
            lambda agent, zs, seeds, reward_fn, **kw: np.full((zs.shape[0], len(seeds)), next(scores)),
        ):
            train_task(
                task="stand", task_index=0, domain="walker", agent=agent, features=None, backward_repr=backward,
                target_rewards=torch.rand(32, 1), reward_fn=lambda physics: float(physics.torso_upright()),
                cfg=_cfg("rela", "z", overrides), dynamics=None, out_dir=Path(tmp), device=torch.device("cpu"),
            )
            _, best = load_latent_checkpoint(Path(tmp) / "models" / "stand_best.pt")
        self.assertEqual(best["best_iqm"], 1.0)
        self.assertEqual(best["best_step"], 60)


class AdaptGoldenTest(unittest.TestCase):
    def setUp(self):
        # Goldens are single-threaded: thread count changes float reduction order.
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_cases_match_golden(self):
        for name, (algo, param, overrides) in CASES.items():
            with self.subTest(case=name):
                got = _run(algo, param, overrides)
                path = GOLDEN_DIR / f"{name}.json"
                if UPDATE:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
                    continue
                _assert_close(self, got, json.loads(path.read_text()))


if __name__ == "__main__":
    unittest.main()
