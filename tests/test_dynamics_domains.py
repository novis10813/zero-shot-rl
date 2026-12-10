"""Shifted dynamics of zero_shot_rl.envs.dynamics for quadruped and point_mass_maze."""

import unittest

import numpy as np
from dm_control.rl import control

from zero_shot_rl.envs.dynamics import ShiftedEnv
from zero_shot_rl.envs.sensors import make_domain_env

STEPS = 30
# point_mass_maze moves in the plane on slide joints, and in 30 steps it does not reach a wall
NO_EFFECT_IN_ROLLOUT = {("point_mass_maze", "geom_friction"), ("point_mass_maze", "opt.gravity")}
# (domain, fields that each change a different part of the model)
CASES = {
    "quadruped": {
        "geom_friction": {"floor": 0.3, "toe_front_left": [0.4, 0.01, 0.001]},
        "actuator_gear": {"yaw_front_left": 0.5, "lift_back_right": 0.7},
        "dof_damping": {"root": 2.0, "knee_back_left": 10.0},
        "opt.gravity": [0.0, 0.0, -5.0],
        "body_mass": {"torso": 100.0},
    },
    "point_mass_maze": {
        "geom_friction": {"all": 0.2},
        "actuator_gear": {"t1": 0.05},
        "dof_damping": {"root_y": 3.0},
        "opt.gravity": [0.0, 0.0, -1.0],
        "body_mass": {"pointmass": 0.9},
    },
}


def actions(env, steps=STEPS):
    spec = env.action_spec()
    return np.random.default_rng(0).uniform(spec.minimum, spec.maximum, (steps, spec.shape[0]))


def rollout(env, steps=STEPS):
    # point_mass_maze draws its initial position from the global numpy RNG
    np.random.seed(0)
    obs = [env.reset().observation["observations"]]
    for a in actions(env, steps):
        obs.append(env.step(a).observation["observations"])
    return np.stack(obs)


def model_values(env):
    m = env.physics.model
    return {
        "geom_friction": m.geom_friction.copy(),
        "actuator_gear": m.actuator_gear.copy(),
        "dof_damping": m.dof_damping.copy(),
        "opt.gravity": m.opt.gravity.copy(),
        "body_mass": m.body_mass.copy(),
        "body_inertia": m.body_inertia.copy(),
    }


def expected_change(env, field, value):
    """Model values the stock `env` should have after setting `field` to `value`."""
    m, named = env.physics.model, env.physics.named.model
    expected = model_values(env)
    if field == "opt.gravity":
        expected[field][:] = value
        return expected
    for name, v in value.items():
        if field == "geom_friction":
            if name == "all":
                expected[field][:, 0] = v
            elif np.ndim(v):
                expected[field][m.name2id(name, "geom")] = v
            else:
                expected[field][m.name2id(name, "geom"), 0] = v
        elif field == "actuator_gear":
            expected[field][m.name2id(name, "actuator"), 0] = v
        elif field == "dof_damping":
            expected[field][named.dof_damping.axes.row.convert_key_item(name)] = v
        else:
            b = m.name2id(name, "body")
            expected["body_inertia"][b] = expected["body_inertia"][b] * v / expected[field][b]
            expected[field][b] = v
    return expected


class DomainDynamicsTests(unittest.TestCase):
    def test_none_is_the_stock_env_and_empty_config_matches_it(self):
        for domain in CASES:
            with self.subTest(domain=domain):
                stock = make_domain_env(domain, 3)
                self.assertIs(type(stock), control.Environment)
                shifted = make_domain_env(domain, 3, dynamics={})
                self.assertIsInstance(shifted, ShiftedEnv)
                self.assertIs(type(shifted.task), type(stock.task))
                self.assertEqual(shifted.control_timestep(), stock.control_timestep())
                self.assertEqual(shifted._step_limit, stock._step_limit)  # pylint: disable=protected-access
                self.assertEqual(shifted.observation_spec(), stock.observation_spec())
                np.testing.assert_array_equal(rollout(shifted), rollout(stock))
                for k, v in model_values(stock).items():
                    np.testing.assert_array_equal(model_values(shifted)[k], v)

    def test_full_episode_length_matches(self):
        stock, shifted = make_domain_env("point_mass_maze", 3), make_domain_env("point_mass_maze", 3, dynamics={})
        for env in (stock, shifted):
            env.reset()
            n = 0
            while not env.step(np.zeros(2)).last():
                n += 1
            self.assertEqual(n + 1, 1000)

    def test_each_field_sets_model_and_reset_restores_base(self):
        for domain, fields in CASES.items():
            stock = make_domain_env(domain, 3)
            nominal = model_values(stock)
            for field, value in fields.items():
                with self.subTest(domain=domain, field=field):
                    expected = expected_change(stock, field, value)
                    env = make_domain_env(domain, 3, dynamics={"base": {field: value}})
                    env.reset()
                    for k, v in expected.items():
                        np.testing.assert_allclose(model_values(env)[k], v, err_msg=k)
                    if (domain, field) not in NO_EFFECT_IN_ROLLOUT:
                        self.assertFalse(np.array_equal(rollout(env), rollout(stock)))

                    env = make_domain_env(domain, 3, dynamics={"events": [{"step": 2, "set": {field: value}}]})
                    rollout(env, 5)
                    for k, v in expected.items():
                        np.testing.assert_allclose(model_values(env)[k], v, err_msg=k)
                    env.reset()
                    for k, v in nominal.items():
                        np.testing.assert_array_equal(model_values(env)[k], v, err_msg=k)

    def test_actuator_gain_scales_servo_and_reset_restores(self):
        stock = make_domain_env("quadruped", 3)
        gain0 = stock.physics.model.actuator_gainprm.copy()
        bias0 = stock.physics.model.actuator_biasprm.copy()
        for value, k in (
            (0.76, np.full(12, 0.76)),
            ([0.5] * 6 + [1.0] * 6, np.r_[np.full(6, 0.5), np.ones(6)]),
            ({"yaw_front_left": 0.6, "lift_back_right": 0.9}, np.r_[0.6, np.ones(6), 0.9, np.ones(4)]),
        ):
            with self.subTest(value=value):
                env = make_domain_env("quadruped", 3, dynamics={"base": {"actuator_gain": value}})
                env.reset()
                m = env.physics.model
                np.testing.assert_allclose(m.actuator_gainprm[:, 0], gain0[:, 0] * k)
                np.testing.assert_allclose(m.actuator_biasprm[:, 1:3], bias0[:, 1:3] * k[:, None])
                np.testing.assert_array_equal(m.actuator_gainprm[:, 1:], gain0[:, 1:])
                np.testing.assert_array_equal(m.actuator_biasprm[:, [0, *range(3, bias0.shape[1])]],
                                              bias0[:, [0, *range(3, bias0.shape[1])]])
                # position servo: force = k * 1000 * (ctrl - length), so the target ctrl = length is unchanged
                np.testing.assert_allclose(m.actuator_biasprm[:, 1] / m.actuator_gainprm[:, 0],
                                           bias0[:, 1] / gain0[:, 0])
                np.testing.assert_array_equal(m.actuator_gear, stock.physics.model.actuator_gear)
                self.assertFalse(np.array_equal(rollout(env), rollout(stock)))

        env = make_domain_env("quadruped", 3, dynamics={"events": [{"step": 2, "set": {"actuator_gain": 0.6}}]})
        rollout(env, 5)
        np.testing.assert_allclose(env.physics.model.actuator_gainprm[:, 0], gain0[:, 0] * 0.6)
        env.reset()
        np.testing.assert_array_equal(env.physics.model.actuator_gainprm, gain0)
        np.testing.assert_array_equal(env.physics.model.actuator_biasprm, bias0)

    def test_actuator_gain_scales_motor_force(self):
        stock = make_domain_env("point_mass_maze", 3)
        env = make_domain_env("point_mass_maze", 3, dynamics={"base": {"actuator_gain": {"t1": 0.5}}})
        env.reset()
        np.testing.assert_allclose(env.physics.model.actuator_gainprm[:, 0], [0.5, 1.0])
        np.testing.assert_array_equal(env.physics.model.actuator_biasprm, stock.physics.model.actuator_biasprm)
        self.assertFalse(np.array_equal(rollout(env), rollout(stock)))

    def test_free_joint_damping_covers_its_dofs(self):
        env = make_domain_env("quadruped", 0, dynamics={"base": {"dof_damping": {"root": 2.0}}})
        np.testing.assert_array_equal(env.physics.model.dof_damping[:6], 2.0)
        np.testing.assert_array_equal(env.physics.model.dof_damping[6:], 30.0)

    def test_event_applies_at_its_step(self):
        k = 10
        # quadruped runs 4 physics steps per control step, so the event changes observation k + 1.
        # point_mass_maze runs 1: MuJoCo uses gear, damping and mass in mj_step1, which the
        # legacy dm_control step runs at the end of a step, so the change shows one step later.
        for domain, gear, lag in (("quadruped", {"actuator_gear": 0.3}, 0), ("point_mass_maze", {"actuator_gear": 0.01}, 1)):
            with self.subTest(domain=domain):
                shifted = rollout(make_domain_env(domain, 3, dynamics={"events": [{"step": k, "set": gear}]}))
                stock = rollout(make_domain_env(domain, 3))
                # observation k is returned by step k-1, which still used the base dynamics
                np.testing.assert_array_equal(shifted[: k + 1 + lag], stock[: k + 1 + lag])
                self.assertFalse(np.array_equal(shifted[k + 1 + lag], stock[k + 1 + lag]))

    def test_unknown_names_and_shapes_raise(self):
        for domain, bad in (
            ("quadruped", {"base": {"geom_friction": {"nope": 0.5}}}),
            ("quadruped", {"base": {"actuator_gear": {"right_hip": 1}}}),
            ("quadruped", {"base": {"actuator_gear": [1] * 6}}),
            ("quadruped", {"base": {"actuator_gain": {"right_hip": 0.5}}}),
            ("quadruped", {"base": {"actuator_gain": [0.5] * 6}}),
            ("quadruped", {"base": {"actuator_gain": -0.5}}),
            ("point_mass_maze", {"events": [{"step": 1, "set": {"actuator_gain": {"t3": 0.5}}}]}),
            ("quadruped", {"base": {"dof_damping": [1] * 9}}),
            ("quadruped", {"events": [{"step": 1, "set": {"body_mass": {"pelvis": 1}}}]}),
            ("point_mass_maze", {"base": {"body_mass": {"torso": 1}}}),
            ("point_mass_maze", {"base": {"dof_damping": {"rootx": 1}}}),
            ("point_mass_maze", {"base": {"actuator_gear": [1, 2, 3]}}),
            ("point_mass_maze", {"events": [{"step": 1, "set": {"geom_friction": {"floor": 0.5}}}]}),
        ):
            with self.subTest(domain=domain, bad=bad), self.assertRaises(ValueError):
                make_domain_env(domain, 0, dynamics=bad)

    def test_unsupported_domain_raises(self):
        with self.assertRaises(ValueError):
            make_domain_env("cheetah", 0, dynamics={})


if __name__ == "__main__":
    unittest.main()
