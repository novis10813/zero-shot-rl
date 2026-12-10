"""CPU unit tests for OpTI-BFM (optibfm / optibfm_ts) in zero_shot_rl.finetune.anfis_z."""

import csv
import importlib.util
import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import zero_shot_rl.finetune.anfis_updaters as updaters
import zero_shot_rl.finetune.anfis_z as anfis_z
import zero_shot_rl.online.fb as online_fb
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.envs.sensors import DOMAIN_TASKS
from zero_shot_rl.envs.walker import policy as walker_policy
from zero_shot_rl.finetune.anfis_updaters import TRAIN_FIELDS, DirectZLatent, build_updater, project_sphere
from zero_shot_rl.finetune.anfis_z import load_config, main as anfis_z_main, train_task
from zero_shot_rl.online.fb import FBModel, deterministic_policy


class _FakeFBModule:
    def __init__(self, obs_dim: int, z_dim: int):
        self.obs_dim = obs_dim
        self.z_dim = z_dim
        g = torch.Generator().manual_seed(12345 + obs_dim + z_dim)
        self.proj = torch.randn(obs_dim, z_dim, generator=g, dtype=torch.float32)
        self.bias = torch.linspace(0.0, 3.14, z_dim, dtype=torch.float32)

    def backward_representation(self, obs: torch.Tensor) -> torch.Tensor:
        raw = torch.sin(obs @ self.proj.to(device=obs.device, dtype=obs.dtype) + self.bias.to(device=obs.device, dtype=obs.dtype))
        return np.sqrt(self.z_dim) * torch.nn.functional.normalize(raw, dim=-1)

    def forward_representation(self, observation: torch.Tensor, action: torch.Tensor, z: torch.Tensor):
        n = observation.shape[0]
        base = z.double() + 0.01 * observation[:, :1].double() + 0.02 * action[:, :1].double()
        return base, base - 0.05 * torch.ones(n, self.z_dim, dtype=torch.float64, device=z.device)


class _FakeFBAgent(FB):
    """Minimal FB subclass for CPU tests without loading a real checkpoint."""

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int):
        torch.nn.Module.__init__(self)
        self.FB = _FakeFBModule(obs_dim, z_dim)
        self._obs_dim = obs_dim
        self._act_dim = act_dim
        self._z_dimension = z_dim

    def eval(self):
        return self

    def actor(self, obs: torch.Tensor, z: torch.Tensor, std: float, sample: bool = False):
        raw = torch.tanh(z[:, : self._act_dim].float())
        return raw, None


class _FakeEnv:
    def __init__(self, obs_dim: int, seed: int):
        self.obs_dim = obs_dim
        self.seed = seed
        self.physics = SimpleNamespace(seed=seed, step_count=0)

    def reset(self):
        self.physics.step_count = 0
        obs = np.full(self.obs_dim, float(self.seed % 17 + 1), dtype=np.float32)
        return SimpleNamespace(observation={"observations": obs}, last=lambda: False)

    def step(self, action):
        self.physics.step_count += 1
        obs = np.full(
            self.obs_dim,
            float(self.seed % 17 + 1) + 0.01 * self.physics.step_count + 0.1 * float(action[0]),
            dtype=np.float32,
        )
        return SimpleNamespace(observation={"observations": obs}, last=lambda: self.physics.step_count >= 5)

    def close(self):
        pass


class TestOptiBfmConfigParsing(unittest.TestCase):
    def test_all_six_yaml_configs_parse(self):
        for domain in ("walker", "quadruped", "point_mass_maze"):
            for algo in ("optibfm", "optibfm_ts"):
                path = f"configs/adapt/{algo}_z_{domain}.yaml"
                cfg = load_config(path)
                self.assertEqual(cfg["algo"], algo)
                self.assertEqual(cfg["param"], "z")
                self.assertTrue(cfg["zero_shot_init"])
                self.assertEqual(cfg["anfis"]["domain"], domain)
                self.assertEqual(cfg["budget"]["max_env_steps"], 800000)
                self.assertEqual(cfg["budget"]["eval_every_env_steps"], 40000)
                self.assertEqual(cfg["eval"]["tasks"], list(DOMAIN_TASKS[domain]))
                self.assertEqual(cfg["eval"]["eval_episodes"], 20)
                self.assertEqual(cfg["eval"]["eval_seed_start"], 5)
                self.assertEqual(cfg[algo]["init"], "prior")
                self.assertEqual(cfg[algo]["lam"], 1.0)
                if algo == "optibfm":
                    self.assertEqual(cfg[algo]["beta"], 0.001)
                    self.assertEqual(cfg[algo]["sigma"], 1.0)
                    self.assertEqual(cfg[algo]["candidates"], 128)
                else:
                    self.assertEqual(cfg[algo]["sigma"], 0.1)


class TestFBModelNoWalkerDep(unittest.TestCase):
    def test_no_walker_dep_and_shapes_d50_d100(self):
        self.assertNotIn("zero_shot_rl.envs.walker", inspect.getsource(online_fb))
        for obs_dim, act_dim, z_dim in ((24, 6, 50), (78, 12, 50), (4, 2, 100)):
            agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
            model = FBModel(agent, torch.randn(64, obs_dim))
            self.assertEqual(model.d, z_dim)
            obs = torch.randn(2, obs_dim)
            w = torch.randn(2, z_dim, dtype=torch.float64)
            w_cand = torch.randn(2, 4, z_dim, dtype=torch.float64)
            self.assertEqual(model.phi(obs).shape, (2, z_dim))
            self.assertEqual(model.policy(obs, w).shape, (2, act_dim))
            self.assertEqual(model.psi(obs, w_cand).shape, (2, 4, 2, z_dim))

    def test_deterministic_policy_matches_walker_policy(self):
        class _UnclampedActorAgent:
            def actor(self, obs, z, std, sample=False):
                # Return values both inside and outside [-1, 1] to verify identical clamping
                return (obs[:, :4] * 2.0 + z[:, :4] * 0.5), (std, sample)

        agent = _UnclampedActorAgent()
        obs = torch.tensor([[0.1, -0.8, 1.2, -0.3], [0.9, 0.2, -1.5, 0.0]], dtype=torch.float32)
        z = torch.tensor([[0.5, 0.5, -1.0, 2.0], [-2.0, 0.1, 0.4, -0.5]], dtype=torch.float32)
        torch.testing.assert_close(deterministic_policy(agent, obs, z), walker_policy(agent, obs, z))


class TestOptiBfmUpdaterAndAnfisZ(unittest.TestCase):
    def _cfg(self, algo="optibfm", domain="walker", init="prior", max_steps=15, eval_every=5, ep_steps=6):
        cfg = load_config(f"configs/adapt/{algo}_z_{domain}.yaml")
        cfg["budget"]["max_env_steps"] = max_steps
        cfg["budget"]["eval_every_env_steps"] = eval_every
        cfg[algo]["init"] = init
        cfg[algo]["episode_steps"] = ep_steps
        cfg[algo]["candidates"] = 8 if algo == "optibfm" else cfg[algo].get("candidates", 8)
        cfg["eval"]["eval_episodes"] = 2
        cfg["eval"]["eval_seed_start"] = 5
        cfg["eval"]["tasks"] = [DOMAIN_TASKS[domain][0]]
        return cfg

    def test_budget_accounting_and_milestone_eval_uses_posterior_mean(self):
        for domain, obs_dim, act_dim, z_dim in (
            ("walker", 24, 6, 50),
            ("quadruped", 78, 12, 50),
            ("point_mass_maze", 4, 2, 100),
        ):
            for algo in ("optibfm", "optibfm_ts"):
                agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
                fb_model = FBModel(agent, torch.randn(256, obs_dim))
                cfg = self._cfg(algo=algo, domain=domain, max_steps=15, eval_every=5, ep_steps=6)
                backward_repr = agent.FB.backward_representation(torch.randn(16, obs_dim))
                target_rewards = torch.ones(16, 1)
                reward_fn = lambda p: float(p.step_count)  # noqa: E731

                seen_eval_zs = []
                captured_selectors = []
                expected_milestone_zs = []

                orig_ucb = updaters.UCB
                orig_ts = updaters.TS

                def spy_selector(cls):
                    def _factory(*args, **kwargs):
                        inst = cls(*args, **kwargs)
                        captured_selectors.append(inst)
                        return inst
                    return _factory

                def fake_eval_zs(ag, zs, env_seeds, rfn, domain="walker", dynamics=None, steps=None):
                    seen_eval_zs.append(zs[0].detach().clone())
                    if len(seen_eval_zs) >= 3:
                        # For milestones > 0 (calls 2, 3, 4 after baseline & step 0), record sqrt(d)*mean/||mean||
                        mean = captured_selectors[0].belief.mean[0].float()
                        expected_milestone_zs.append(project_sphere(mean).detach().clone())
                    return np.full((zs.shape[0], len(env_seeds)), 10.0)

                with (
                    tempfile.TemporaryDirectory() as tmp,
                    patch.object(updaters, "UCB", side_effect=spy_selector(orig_ucb)),
                    patch.object(updaters, "TS", side_effect=spy_selector(orig_ts)),
                    patch.object(anfis_z, "evaluate_zs", side_effect=fake_eval_zs),
                    patch.object(updaters, "make_domain_env", side_effect=lambda d, s, dynamics=None: _FakeEnv(obs_dim, s)),
                ):
                    res = train_task(
                        task=DOMAIN_TASKS[domain][0],
                        task_index=0,
                        domain=domain,
                        agent=agent,
                        features=None,
                        backward_repr=backward_repr,
                        target_rewards=target_rewards,
                        reward_fn=reward_fn,
                        cfg=cfg,
                        dynamics=None,
                        out_dir=Path(tmp),
                        device=torch.device("cpu"),
                        fb_model=fb_model,
                    )

                # Step counts: step 0 + episodes 6, 12, 15
                self.assertEqual([r["env_steps"] for r in res["train_rows"]], [0, 6, 12, 15])
                self.assertEqual([r["eval_z_source"] for r in res["train_rows"]], ["z_r", "mean", "mean", "mean"])
                self.assertEqual(sorted(res["iqm_by_step"].keys()), [0, 5, 10, 15])
                # baseline_zs + 4 milestones (0, 5, 10, 15) = 5 calls; step 0 == z_r, steps 5..15 == sqrt(d)*mean/||mean||
                self.assertEqual(len(seen_eval_zs), 5)
                torch.testing.assert_close(seen_eval_zs[1], seen_eval_zs[0])
                for got_z, exp_z in zip(seen_eval_zs[2:], expected_milestone_zs):
                    torch.testing.assert_close(got_z, exp_z, atol=1e-5, rtol=1e-5)

    def test_dynamics_reaches_training_and_eval_envs(self):
        dynamics = {"base": {"geom_friction": {"all": 0.5}}, "events": []}
        for domain, obs_dim, act_dim, z_dim in (("quadruped", 78, 12, 50), ("point_mass_maze", 4, 2, 100)):
            agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
            fb_model = FBModel(agent, torch.randn(256, obs_dim))
            cfg = self._cfg(algo="optibfm", domain=domain, max_steps=10, eval_every=5, ep_steps=5)
            built, evaluated = [], []

            def fake_make_env(d, s, dynamics=None, obs_dim=obs_dim):
                built.append((d, dynamics))
                return _FakeEnv(obs_dim, s)

            def fake_eval_zs(ag, zs, env_seeds, rfn, domain="walker", dynamics=None, steps=None):
                evaluated.append((domain, dynamics))
                return np.full((zs.shape[0], len(env_seeds)), 1.0)

            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(anfis_z, "evaluate_zs", side_effect=fake_eval_zs),
                patch.object(updaters, "make_domain_env", side_effect=fake_make_env),
            ):
                train_task(
                    task=DOMAIN_TASKS[domain][0],
                    task_index=0,
                    domain=domain,
                    agent=agent,
                    features=None,
                    backward_repr=agent.FB.backward_representation(torch.randn(16, obs_dim)),
                    target_rewards=torch.ones(16, 1),
                    reward_fn=lambda p: 0.0,
                    cfg=cfg,
                    dynamics=dynamics,
                    out_dir=Path(tmp),
                    device=torch.device("cpu"),
                    fb_model=fb_model,
                )
            self.assertTrue(built)
            self.assertTrue(evaluated)
            for d, dyn in built + evaluated:
                self.assertEqual(d, domain)
                self.assertIs(dyn, dynamics)

    def test_zero_rewards_prior_evaluates_acting_w_and_records_source(self):
        obs_dim, act_dim, z_dim = 24, 6, 50
        for algo in ("optibfm", "optibfm_ts"):
            agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
            fb_model = FBModel(agent, torch.randn(256, obs_dim))
            cfg = self._cfg(algo=algo, domain="walker", init="prior", max_steps=10, eval_every=5, ep_steps=5)
            backward_repr = agent.FB.backward_representation(torch.randn(16, obs_dim))
            target_rewards = torch.ones(16, 1)

            seen_eval_zs = []
            chosen_ws = []

            orig_cls = updaters.UCB if algo == "optibfm" else updaters.TS

            def spy_selector(*args, **kwargs):
                inst = orig_cls(*args, **kwargs)
                orig_choose = inst.choose

                def wrapped_choose(obs):
                    w = orig_choose(obs)
                    chosen_ws.append(w[0].detach().clone())
                    return w

                inst.choose = wrapped_choose
                return inst

            expected_acting_zs = []

            def fake_eval_zs(ag, zs, env_seeds, rfn, domain="walker", dynamics=None, steps=None):
                seen_eval_zs.append(zs[0].detach().clone())
                if len(seen_eval_zs) >= 3:
                    expected_acting_zs.append(project_sphere(chosen_ws[-1].float()).detach().clone())
                return np.full((zs.shape[0], len(env_seeds)), 1.0)

            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(updaters, "UCB" if algo == "optibfm" else "TS", side_effect=spy_selector),
                patch.object(anfis_z, "evaluate_zs", side_effect=fake_eval_zs),
                patch.object(updaters, "make_domain_env", side_effect=lambda d, s, dynamics=None: _FakeEnv(obs_dim, s)),
            ):
                res = train_task(
                    task="stand",
                    task_index=0,
                    domain="walker",
                    agent=agent,
                    features=None,
                    backward_repr=backward_repr,
                    target_rewards=target_rewards,
                    reward_fn=lambda p: 0.0,
                    cfg=cfg,
                    dynamics=None,
                    out_dir=Path(tmp),
                    device=torch.device("cpu"),
                    fb_model=fb_model,
                )

            self.assertEqual([r["eval_z_source"] for r in res["train_rows"]], ["z_r", "acting_w", "acting_w"])
            self.assertEqual(len(seen_eval_zs), 4)
            torch.testing.assert_close(seen_eval_zs[1], seen_eval_zs[0])  # step 0 == z_r
            for got_z, exp_z in zip(seen_eval_zs[2:], expected_acting_zs):
                torch.testing.assert_close(got_z, exp_z, atol=1e-5, rtol=1e-5)
                self.assertFalse(torch.allclose(got_z, seen_eval_zs[0]))

    def test_s_s_prime_r_alignment(self):
        obs_dim, act_dim, z_dim = 24, 6, 50
        agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
        fb_model = FBModel(agent, torch.randn(256, obs_dim))
        z_r = torch.nn.functional.normalize(torch.randn(z_dim), dim=-1) * np.sqrt(z_dim)

        class _SequenceEnv:
            def __init__(self):
                self.physics = SimpleNamespace(step_count=0)

            def reset(self):
                self.physics.step_count = 0
                obs = np.full(obs_dim, 0.0, dtype=np.float32)
                return SimpleNamespace(observation={"observations": obs}, last=lambda: False)

            def step(self, action):
                self.physics.step_count += 1
                obs = np.full(obs_dim, float(self.physics.step_count), dtype=np.float32)
                return SimpleNamespace(observation={"observations": obs}, last=lambda: False)

            def close(self):
                pass

        chosen_obs, observed_phis, observed_rs = [], [], []
        orig_ucb = updaters.UCB

        def spy_ucb(*args, **kwargs):
            inst = orig_ucb(*args, **kwargs)
            orig_choose, orig_observe = inst.choose, inst.observe

            def wrapped_choose(obs):
                chosen_obs.append(obs.detach().clone())
                return orig_choose(obs)

            def wrapped_observe(phi, r):
                observed_phis.append(phi.detach().clone())
                observed_rs.append(float(r[0].item()))
                return orig_observe(phi, r)

            inst.choose = wrapped_choose
            inst.observe = wrapped_observe
            return inst

        cfg = self._cfg(algo="optibfm", domain="walker", max_steps=5, eval_every=5, ep_steps=5)
        updater = build_updater("optibfm", cfg)
        with (
            patch.object(updaters, "UCB", side_effect=spy_ucb),
            patch.object(updaters, "make_domain_env", return_value=_SequenceEnv()),
        ):
            updater.run(
                task="stand",
                domain="walker",
                agent=agent,
                latent_param=DirectZLatent(z_dim=z_dim, init_z=z_r),
                z_r=z_r,
                w_r=z_r,
                reward_fn=lambda p: float(p.step_count * 10),
                dynamics=None,
                seed=0,
                eval_callback=lambda steps: None,
                budget_cfg={"max_env_steps": 5, "eval_every_env_steps": 5},
                device=torch.device("cpu"),
                fb_model=fb_model,
            )

        for k in range(5):
            # Step k+1 acts on s_k (= k) and observes (phi(s_{k+1}), r(s_{k+1}))
            torch.testing.assert_close(chosen_obs[k], torch.full((1, obs_dim), float(k)))
            expected_phi = fb_model.phi(torch.full((1, obs_dim), float(k + 1)))
            torch.testing.assert_close(observed_phis[k], expected_phi)
            self.assertEqual(observed_rs[k], float((k + 1) * 10))

    def test_init_prior_vs_zr(self):
        obs_dim, act_dim, z_dim = 24, 6, 50
        agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
        fb_model = FBModel(agent, torch.randn(256, obs_dim))
        z_r = torch.nn.functional.normalize(torch.randn(z_dim), dim=-1) * np.sqrt(z_dim)

        means_by_init = {}
        for init_mode in ("prior", "z_r"):
            cfg = self._cfg(algo="optibfm", domain="walker", init=init_mode, max_steps=1, eval_every=1, ep_steps=1)
            updater = build_updater("optibfm", cfg)
            latent = DirectZLatent(z_dim=z_dim, init_z=z_r)
            captured = []

            orig_ucb = updaters.UCB

            def spy_ucb(*args, **kwargs):
                inst = orig_ucb(*args, **kwargs)
                captured.append(inst)
                return inst

            def capture_step0(steps):
                if 0 in steps:
                    means_by_init[init_mode] = captured[0].belief.mean[0].detach().clone()

            with (
                patch.object(updaters, "UCB", side_effect=spy_ucb),
                patch.object(updaters, "make_domain_env", side_effect=lambda d, s, dynamics=None: _FakeEnv(obs_dim, s)),
            ):
                updater.run(
                    task="stand",
                    domain="walker",
                    agent=agent,
                    latent_param=latent,
                    z_r=z_r,
                    w_r=z_r,
                    reward_fn=lambda p: 0.0,
                    dynamics=None,
                    seed=1000,
                    eval_callback=capture_step0,
                    budget_cfg={"max_env_steps": 1, "eval_every_env_steps": 1},
                    device=torch.device("cpu"),
                    fb_model=fb_model,
                )

        torch.testing.assert_close(means_by_init["prior"], torch.zeros(z_dim, dtype=torch.float64))
        expected_mu0 = torch.nn.functional.normalize(z_r.double(), dim=-1)
        torch.testing.assert_close(means_by_init["z_r"], expected_mu0, atol=1e-6, rtol=1e-6)

    def test_end_to_end_outputs_match_cmaes_format_and_cmaes_unchanged(self):
        obs_dim, act_dim, z_dim = 24, 6, 50
        agent = _FakeFBAgent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
        obs_ref = torch.randn(256, obs_dim)
        rew_ref = {"stand": torch.ones(256, 1)}
        reward_fns = {"stand": lambda p: float(p.step_count)}

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "fake.pt"
            ckpt.write_bytes(b"fake")
            dset = Path(tmp) / "data.npz"
            dset.write_bytes(b"fake")

            out_opti = Path(tmp) / "out_opti"
            out_cma1 = Path(tmp) / "out_cma1"

            def run_cli(algo_name, out_dir):
                argv = [
                    "anfis_z",
                    "--algo", algo_name,
                    "--param", "z",
                    "--config", "configs/adapt/cmaes_z_quadruped.yaml"
                    if algo_name == "cmaes"
                    else f"configs/adapt/{algo_name}_z_walker.yaml",
                    "--checkpoint", str(ckpt),
                    "--dataset_path", str(dset),
                    "--tasks", "stand",
                    "--max_env_steps", "10",
                    "--eval_every_env_steps", "5",
                    "--out_dir", str(out_dir),
                    "--device", "cpu",
                ]
                with (
                    patch("sys.argv", argv),
                    patch.object(anfis_z, "load_agent", return_value=agent),
                    patch.object(anfis_z, "collect_reference_set", return_value=(obs_ref, None, rew_ref, reward_fns)),
                    patch.object(anfis_z, "_load_cov_observations", return_value=obs_ref),
                    patch.object(anfis_z, "evaluate_zs", return_value=np.ones((1, 20))),
                    patch.object(
                        updaters,
                        "evaluate_zs_with_steps",
                        side_effect=lambda ag, zs, *a, **kw: (np.ones((zs.shape[0], 1)), 5),
                    ),
                    patch.object(updaters, "make_domain_env", side_effect=lambda d, s, dynamics=None: _FakeEnv(obs_dim, s)),
                ):
                    anfis_z_main()

            run_cli("optibfm", out_opti)
            run_cli("cmaes", out_cma1)

            for fname in ("table6.csv", "baseline_table6.csv", "train.csv", "eval_episodes.csv", "config_resolved.yaml"):
                self.assertTrue((out_opti / fname).exists(), f"missing {fname}")
                self.assertTrue((out_cma1 / fname).exists(), f"missing {fname}")

            with open(out_opti / "table6.csv") as f1, open(out_cma1 / "table6.csv") as f2:
                r1, r2 = list(csv.DictReader(f1)), list(csv.DictReader(f2))
                self.assertEqual(r1[0].keys(), r2[0].keys())
                self.assertEqual([r["step"] for r in r1], ["0", "5", "10"])

            with open(out_opti / "train.csv") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, [*TRAIN_FIELDS, "eval_z_source"])

            self.assertTrue((out_opti / "models" / "stand_final.pt").exists())
            self.assertTrue((out_opti / "models" / "stand_best.pt").exists())

            # Compare cmaes outputs (table6.csv and train.csv) value-for-value against pre-OpTI-BFM commit 1bbbf36
            out_cma_base = Path(tmp) / "out_cma_1bbbf36"
            base_updaters_src = subprocess.check_output(
                ["git", "show", "1bbbf36:zero_shot_rl/finetune/anfis_updaters.py"], text=True
            )
            base_z_src = subprocess.check_output(
                ["git", "show", "1bbbf36:zero_shot_rl/finetune/anfis_z.py"], text=True
            )
            # 1bbbf36 predates the move of agents/, rewards/ and zero_shot_rl/env/ into the package.
            legacy_modules = {
                old: importlib.import_module(new)
                for old, new in {
                    "agents": "zero_shot_rl.agents",
                    "agents.base": "zero_shot_rl.agents.base",
                    "agents.fb": "zero_shot_rl.agents.fb",
                    "agents.fb.agent": "zero_shot_rl.agents.fb.agent",
                    "agents.fb.replay_buffer": "zero_shot_rl.agents.fb.replay_buffer",
                    "rewards": "zero_shot_rl.envs.rewards",
                    "zero_shot_rl.env": "zero_shot_rl.envs",
                    "zero_shot_rl.env.dynamics": "zero_shot_rl.envs.dynamics",
                    "zero_shot_rl.env.sensors": "zero_shot_rl.envs.sensors",
                    "zero_shot_rl.env.walker": "zero_shot_rl.envs.walker",
                }.items()
            }
            legacy_patch = patch.dict(sys.modules, legacy_modules)
            legacy_patch.start()
            self.addCleanup(legacy_patch.stop)
            spec_u = importlib.util.spec_from_loader("base_anfis_updaters_1bbbf36", loader=None)
            base_u = importlib.util.module_from_spec(spec_u)
            exec(compile(base_updaters_src, "1bbbf36:anfis_updaters.py", "exec"), base_u.__dict__)

            spec_z = importlib.util.spec_from_loader("base_anfis_z_1bbbf36", loader=None)
            base_z = importlib.util.module_from_spec(spec_z)
            with patch.dict(sys.modules, {"zero_shot_rl.finetune.anfis_updaters": base_u}):
                exec(compile(base_z_src, "1bbbf36:anfis_z.py", "exec"), base_z.__dict__)

            argv_base = [
                "anfis_z",
                "--algo", "cmaes",
                "--param", "z",
                "--config", "configs/adapt/cmaes_z_quadruped.yaml",
                "--checkpoint", str(ckpt),
                "--dataset_path", str(dset),
                "--tasks", "stand",
                "--max_env_steps", "10",
                "--eval_every_env_steps", "5",
                "--out_dir", str(out_cma_base),
                "--device", "cpu",
            ]
            with (
                patch("sys.argv", argv_base),
                patch.object(base_z, "load_agent", return_value=agent),
                patch.object(base_z, "collect_reference_set", return_value=(obs_ref, None, rew_ref, reward_fns)),
                patch.object(base_z, "evaluate_zs", return_value=np.ones((1, 20))),
                patch.object(base_u, "evaluate_zs_with_steps", side_effect=lambda ag, zs, *a, **kw: (np.ones((zs.shape[0], 1)), 5)),
                patch.object(base_u, "make_domain_env", side_effect=lambda d, s, dynamics=None: _FakeEnv(obs_dim, s)),
            ):
                base_z.main()

            for csv_name in ("table6.csv", "baseline_table6.csv", "train.csv", "eval_episodes.csv"):
                self.assertEqual(
                    (out_cma1 / csv_name).read_text(),
                    (out_cma_base / csv_name).read_text(),
                    f"cmaes {csv_name} changed vs 1bbbf36",
                )


if __name__ == "__main__":
    unittest.main()
