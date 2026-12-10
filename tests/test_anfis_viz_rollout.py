"""Checks for the ANFIS semantic-viz rollout logger on the real seed-1000 `stand` checkpoint and FB agent."""

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.paths import DOMAIN, FB_CKPT, SENSORS, anfis_ckpt
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import latent_manifest, rollout_latent
from zero_shot_rl.inference.episodes import load_episode, save_episode

TASK = "stand"
FT_SEED = 1000
ENV_SEEDS = [25, 26]
STEPS = 20
DEVICE = torch.device("cpu")
ARTIFACTS_PRESENT = FB_CKPT.exists() and anfis_ckpt(TASK, FT_SEED).exists()


@unittest.skipUnless(ARTIFACTS_PRESENT, "real FB or ANFIS checkpoint missing")
class AnfisVizRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from zero_shot_rl.agents.base import load_agent
        from zero_shot_rl.envs.rewards import RewardFunctionConstructor
        from zero_shot_rl.latent.anfis import load_anfis

        cls.agent = load_agent(FB_CKPT, DEVICE)
        cls.anfis, cls.meta = load_anfis(anfis_ckpt(TASK, FT_SEED), DEVICE)
        cls.z = cls.meta["z"].to(DEVICE, torch.float32)
        cls.reward_fn = RewardFunctionConstructor(
            domain_name=DOMAIN, task_names=[TASK], seed=FT_SEED, device=DEVICE
        ).reward_functions[TASK]
        t0 = time.perf_counter()
        cls.arrays = rollout_latent(
            cls.agent, cls.z, cls.anfis, DOMAIN, SENSORS, cls.reward_fn, ENV_SEEDS, steps=STEPS
        )
        elapsed = time.perf_counter() - t0
        n_steps = len(ENV_SEEDS) * STEPS
        print(f"\nrollout: {n_steps} env steps in {elapsed:.2f}s = {n_steps / elapsed:.1f} steps/s")

    def test_shapes_and_finite(self):
        a = self.arrays
        for key in ("obs_next", "sensors", "w_bar", "r_hat", "r_true", "action"):
            self.assertEqual(a[key].shape[:2], (len(ENV_SEEDS), STEPS), key)
            self.assertTrue(np.isfinite(a[key]).all(), key)
        self.assertEqual(a["sensors"].shape[2], len(SENSORS))
        self.assertEqual(a["w_bar"].shape[2], 36)
        np.testing.assert_array_equal(a["env_seeds"], np.array(ENV_SEEDS))

    def test_firing_weights_sum_to_one(self):
        np.testing.assert_allclose(self.arrays["w_bar"].sum(-1), 1.0, atol=1e-5)

    def test_r_hat_matches_offline_recompute(self):
        sensors = torch.as_tensor(self.arrays["sensors"].reshape(-1, len(SENSORS)))
        with torch.no_grad():
            offline = self.anfis(sensors).reshape(len(ENV_SEEDS), STEPS).numpy()
        np.testing.assert_allclose(self.arrays["r_hat"], offline, atol=1e-5)

    def test_step_zero_is_post_step_by_hand(self):
        from zero_shot_rl.envs.sensors import extract_sensors, make_domain_env
        from zero_shot_rl.inference.rollout import policy

        # Same batch shape as rollout_latent: a batch of 1 differs by ~5e-6 in float32 actions.
        envs = [make_domain_env(DOMAIN, seed) for seed in ENV_SEEDS]
        try:
            obs0 = np.stack([env.reset().observation["observations"] for env in envs]).astype(np.float32)
            with torch.no_grad():
                actions = policy(
                    self.agent,
                    torch.as_tensor(obs0, dtype=torch.float32),
                    self.z[None].repeat(len(ENV_SEEDS), 1),
                ).cpu().numpy()
            action = actions[0]
            ts = envs[0].step(action)
            sensors = extract_sensors(envs[0].physics, DOMAIN, SENSORS)
            reward = float(self.reward_fn(envs[0].physics))
            obs1 = ts.observation["observations"]
        finally:
            for env in envs:
                env.close()
        obs0 = obs0[0]

        a = self.arrays
        np.testing.assert_allclose(a["sensors"][0, 0], sensors, atol=1e-6)
        np.testing.assert_allclose(a["obs_next"][0, 0], obs1, atol=1e-6)
        np.testing.assert_allclose(a["action"][0, 0], action, atol=1e-6)
        np.testing.assert_allclose(a["r_true"][0, 0], reward, atol=1e-6)
        self.assertFalse(np.allclose(a["obs_next"][0, 0], obs0))

    def test_save_load_roundtrip(self):
        manifest = {
            "task": TASK,
            "ft_seed": FT_SEED,
            "env_seeds": ENV_SEEDS,
            "latent": latent_manifest(self.z, "meta.z"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout.npz"
            save_episode(path, self.arrays, manifest)
            arrays, loaded_manifest = load_episode(path)
        self.assertEqual(set(arrays), set(self.arrays))
        for key, value in self.arrays.items():
            np.testing.assert_array_equal(arrays[key], value, err_msg=key)
        self.assertEqual(loaded_manifest, manifest)

    def test_latent_manifest_hash_tracks_latent(self):
        base = latent_manifest(self.z, "meta.z")
        self.assertEqual(base, latent_manifest(self.z.clone(), "meta.z"))
        changed = self.z.clone()
        changed[0] += 1e-3
        self.assertNotEqual(base["latent_sha256"], latent_manifest(changed, "meta.z")["latent_sha256"])
        with self.assertRaises(ValueError):
            latent_manifest(self.z, "meta.other")


if __name__ == "__main__":
    unittest.main()
