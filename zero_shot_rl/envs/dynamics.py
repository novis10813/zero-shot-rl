"""DMC environments (walker, quadruped, point_mass_maze) with simulator parameters set from a config.

A config has a `base` mapping, loaded at construction and on every reset, and an `events`
list. Each event has a `step` and a `set` mapping, and `set` is applied right before the
`step`-th `env.step` call of the episode (control steps counted from 0 after reset). An event
overwrites only the fields it lists, so later events stack on earlier ones. A reset restores
every field to `base`, and fields that `base` does not list to the values of the XML model.
In point_mass_maze, which runs one physics step per control step, an event shows in the
observations one control step later than in walker and quadruped, because MuJoCo reads the
changed values in mj_step1, which the legacy dm_control step runs at the end of a step.

    base:
      geom_friction: {all: 0.7}
      actuator_gear: {right_hip: 100}
    events:
      - step: 400
        set:
          geom_friction: {all: 0.2}

Fields and the values they accept (a scalar, a full list, or a mapping from element name).
List sizes and element names come from the domain's compiled MuJoCo model (`model.nu`,
`model.nv`, `model.nbody`; walker: 6 actuators, 9 dofs; quadruped: 12 actuators, 22 dofs,
the free `root` joint has 6; point_mass_maze: 2 actuators, 2 dofs):

    geom_friction    sliding friction: scalar or {geom name | all: scalar}; a list of 3 or
                     {geom name | all: list of 3} sets sliding, torsional and rolling friction
    actuator_gear    scalar, list of model.nu, or {actuator name: scalar}; the first gear column
    actuator_gain    scalar, list of model.nu, or {actuator name: scalar}; a non-negative factor
                     k on the XML values of gainprm[0], biasprm[1] and biasprm[2]. For a
                     position servo (quadruped: gain 1000, bias 0 -1000 0) the servo target is
                     unchanged and its stiffness scales by k, while actuator_gear would move the
                     target and scale the stiffness by k^2. For a motor without bias it scales
                     the force like actuator_gear.
    dof_damping      scalar, list of model.nv, or {joint name: scalar}; a scalar covers the
                     root joint too, and a joint name sets every dof of that joint
    opt.gravity      list of 3
    body_mass        scalar, list of model.nbody, or {body name: scalar}; the inertia is
                     scaled with the mass

Unknown fields, names and shapes raise ValueError. `load_dynamics(path)` reads a yaml file
whose top level is such a config. `make_shifted_env(seed, dynamics)` builds the shifted
walker, `make_shifted_domain_env(domain, task, seed, dynamics)` the shifted environment of
any supported domain. The task reward is computed outside the environment from
`env.physics`, so these parameters cannot change it.
"""

import mujoco
import numpy as np
import yaml
from dm_control.rl import control
from dm_control.suite import common

import zero_shot_rl.envs.dmc_tasks.point_mass_maze as cpm
import zero_shot_rl.envs.dmc_tasks.quadruped as cq
import zero_shot_rl.envs.dmc_tasks.walker as cw

FIELDS = ("geom_friction", "actuator_gear", "actuator_gain", "dof_damping", "opt.gravity", "body_mass")
_NAME_TYPES = {
    "geom_friction": mujoco.mjtObj.mjOBJ_GEOM,
    "actuator_gear": mujoco.mjtObj.mjOBJ_ACTUATOR,
    "actuator_gain": mujoco.mjtObj.mjOBJ_ACTUATOR,
    "dof_damping": mujoco.mjtObj.mjOBJ_JOINT,
    "body_mass": mujoco.mjtObj.mjOBJ_BODY,
}

# dofs per joint type (free, ball, slide, hinge)
_JOINT_DOFS = {
    int(mujoco.mjtJoint.mjJNT_FREE): 6,
    int(mujoco.mjtJoint.mjJNT_BALL): 3,
    int(mujoco.mjtJoint.mjJNT_SLIDE): 1,
    int(mujoco.mjtJoint.mjJNT_HINGE): 1,
}
SHIFTED_DOMAINS = ("walker", "quadruped", "point_mass_maze")


def load_dynamics(path):
    with open(path) as f:
        return parse_dynamics(yaml.safe_load(f))


def parse_dynamics(config):
    """Check the shape of a config and return {"base": dict, "events": list sorted by step}."""
    config = config or {}
    extra = set(config) - {"base", "events"}
    if extra:
        raise ValueError(f"Unknown dynamics keys {sorted(extra)}")
    base = config.get("base") or {}
    _check_fields(base, "base")
    events = []
    for i, event in enumerate(config.get("events") or []):
        if set(event) != {"step", "set"}:
            raise ValueError(f"events[{i}] needs exactly `step` and `set`, got {sorted(event)}")
        if not isinstance(event["step"], int) or isinstance(event["step"], bool) or event["step"] < 0:
            raise ValueError(f"events[{i}].step must be a non-negative integer")
        _check_fields(event["set"], f"events[{i}].set")
        events.append({"step": event["step"], "set": event["set"]})
    return {"base": base, "events": sorted(events, key=lambda e: e["step"])}


def _check_fields(fields, where):
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"Unknown fields {sorted(unknown)} in {where}, expected {FIELDS}")


def _element_ids(model, field, mapping):
    """Resolve mapping keys to element ids of the field's object type."""
    ids = {}
    for name in mapping:
        if field == "geom_friction" and name == "all":
            ids[name] = slice(None)
            continue
        i = mujoco.mj_name2id(model.ptr, _NAME_TYPES[field], name)
        if i < 0:
            raise ValueError(f"{field}: no element named {name!r}")
        ids[name] = i
    return ids


def _values(value, size, field):
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return np.full(size, float(value))
    if value.shape != (size,):
        raise ValueError(f"{field}: expected {size} values, got shape {value.shape}")
    return value


def _apply_field(physics, field, value, nominal):
    model = physics.model
    if field == "opt.gravity":
        gravity = np.asarray(value, dtype=float)
        if gravity.shape != (3,):
            raise ValueError("opt.gravity: expected a list of 3 values")
        model.opt.gravity[:] = gravity
        return

    if field == "actuator_gain":
        if isinstance(value, dict):
            for name, i in _element_ids(model, field, value).items():
                _set_gains(model, np.array([i]), np.array([float(value[name])]), nominal)
        else:
            _set_gains(model, np.arange(model.nu), _values(value, model.nu, field), nominal)
        return

    if field == "geom_friction":
        target = model.geom_friction
    elif field == "actuator_gear":
        target = model.actuator_gear
    elif field == "dof_damping":
        target = model.dof_damping
    else:
        target = model.body_mass

    if isinstance(value, dict):
        for name, i in _element_ids(model, field, value).items():
            _set_element(model, field, target, i, value[name], nominal)
        return

    if field == "geom_friction":
        row = np.asarray(value, dtype=float)
        if row.ndim == 0:
            target[:, 0] = row
        elif row.shape == (3,):
            target[:] = row
        else:
            raise ValueError("geom_friction: expected a scalar, 3 values or a mapping")
    elif field == "actuator_gear":
        target[:, 0] = _values(value, model.nu, field)
    elif field == "dof_damping":
        target[:] = _values(value, model.nv, field)
    else:
        _set_masses(model, np.arange(model.nbody), _values(value, model.nbody, field), nominal)


def _set_element(model, field, target, i, value, nominal):
    if field == "geom_friction":
        row = np.asarray(value, dtype=float)
        if row.ndim == 0:
            target[i, 0] = row
        elif row.shape == (3,):
            target[i] = row
        else:
            raise ValueError("geom_friction: expected a scalar or 3 values per element")
    elif field == "actuator_gear":
        target[i, 0] = float(value)
    elif field == "dof_damping":
        start = model.jnt_dofadr[i]
        target[start : start + _JOINT_DOFS[int(model.jnt_type[i])]] = float(value)
    else:
        _set_masses(model, np.array([i]), np.array([float(value)]), nominal)


def _set_gains(model, actuators, factors, nominal):
    """Scale gainprm[0], biasprm[1] and biasprm[2] of each actuator by its factor over the XML values."""
    for a, k in zip(actuators, factors):
        if k < 0:
            raise ValueError("actuator_gain: factors must be non-negative")
        model.actuator_gainprm[a, 0] = nominal["actuator_gainprm"][a, 0] * k
        model.actuator_biasprm[a, 1:3] = nominal["actuator_biasprm"][a, 1:3] * k


def _set_masses(model, bodies, masses, nominal):
    """Scale each body's inertia by new mass over XML mass, and refresh derived constants."""
    for b, m in zip(bodies, masses):
        if m <= 0:
            raise ValueError("body_mass: masses must be positive")
        model.body_mass[b] = m
        model.body_inertia[b] = nominal["body_inertia"][b] * m / nominal["body_mass"][b]


class ShiftedEnv(control.Environment):
    """dm_control environment whose simulator parameters follow a dynamics config."""

    def __init__(self, physics, task, dynamics=None, **kwargs):
        super().__init__(physics, task, **kwargs)
        self._dynamics = parse_dynamics(dynamics)
        model = self.physics.model
        self._nominal = {
            "geom_friction": model.geom_friction.copy(),
            "actuator_gear": model.actuator_gear.copy(),
            "actuator_gainprm": model.actuator_gainprm.copy(),
            "actuator_biasprm": model.actuator_biasprm.copy(),
            "dof_damping": model.dof_damping.copy(),
            "opt.gravity": model.opt.gravity.copy(),
            "body_mass": model.body_mass.copy(),
            "body_inertia": model.body_inertia.copy(),
        }
        self._n_steps = 0
        # Validate names and shapes now instead of in the middle of an episode.
        self._load_base()
        for event in self._dynamics["events"]:
            self._apply(event["set"])
        self._load_base()

    def _apply(self, fields):
        for field, value in fields.items():
            _apply_field(self.physics, field, value, self._nominal)
        if "body_mass" in fields:
            self._refresh_constants()

    def _load_base(self):
        model = self.physics.model
        model.geom_friction[:] = self._nominal["geom_friction"]
        model.actuator_gear[:] = self._nominal["actuator_gear"]
        model.actuator_gainprm[:] = self._nominal["actuator_gainprm"]
        model.actuator_biasprm[:] = self._nominal["actuator_biasprm"]
        model.dof_damping[:] = self._nominal["dof_damping"]
        model.opt.gravity[:] = self._nominal["opt.gravity"]
        changed_mass = not np.array_equal(model.body_mass, self._nominal["body_mass"])
        model.body_mass[:] = self._nominal["body_mass"]
        model.body_inertia[:] = self._nominal["body_inertia"]
        self._apply(self._dynamics["base"])
        if changed_mass and "body_mass" not in self._dynamics["base"]:
            self._refresh_constants()

    def _refresh_constants(self):
        """Recompute mass-derived model constants on a scratch MjData, keeping the episode state."""
        model = self.physics.model.ptr
        mujoco.mj_setConst(model, mujoco.MjData(model))

    def reset(self):
        self._load_base()
        self._n_steps = 0
        return super().reset()

    def step(self, action):
        if not self._reset_next_step:
            for event in self._dynamics["events"]:
                if event["step"] == self._n_steps:
                    self._apply(event["set"])
            self._n_steps += 1
        return super().step(action)


def make_shifted_env(seed, dynamics):
    """The flip walker of cdmc.make("walker", "flip") with flat observations and `dynamics`."""
    physics = cw.Physics.from_xml_string(*cw.get_model_and_assets())
    task = cw.PlanarWalker(move_speed=cw._RUN_SPEED, flip=True, random=seed)  # pylint: disable=protected-access
    return ShiftedEnv(
        physics,
        task,
        dynamics=dynamics,
        time_limit=cw._DEFAULT_TIME_LIMIT,  # pylint: disable=protected-access
        control_timestep=cw._CONTROL_TIMESTEP,  # pylint: disable=protected-access
        flat_observation=True,
    )


def make_shifted_domain_env(domain, task, seed, dynamics):
    """The environment of cdmc.make(domain, task) with flat observations and `dynamics`.

    Builds the same physics, task, time limit and control timestep as the suite functions of
    custom_dmc_tasks. Supported: walker flip, quadruped jump and every point_mass_maze reach
    task (the four maze XMLs differ only in the non-colliding `target` geom)."""
    if domain == "walker" and task == "flip":
        return make_shifted_env(seed, dynamics)
    if domain == "quadruped" and task == "jump":
        xml = cq.make_model(floor_size=cq._DEFAULT_TIME_LIMIT * cq._WALK_SPEED)  # pylint: disable=protected-access
        return ShiftedEnv(
            cq.Physics.from_xml_string(xml, common.ASSETS),
            cq.Jump(desired_height=cq._JUMP_HEIGHT, random=seed),  # pylint: disable=protected-access
            dynamics=dynamics,
            time_limit=cq._DEFAULT_TIME_LIMIT,  # pylint: disable=protected-access
            control_timestep=cq._CONTROL_TIMESTEP,  # pylint: disable=protected-access
            flat_observation=True,
        )
    maze_tasks = [name for name, _ in cpm.TASKS]
    if domain == "point_mass_maze" and task in maze_tasks:
        return ShiftedEnv(
            cpm.Physics.from_xml_string(*cpm.get_model_and_assets(task)),
            cpm.MultiTaskPointMassMaze(target_id=maze_tasks.index(task), random=seed),
            dynamics=dynamics,
            time_limit=cpm._DEFAULT_TIME_LIMIT,  # pylint: disable=protected-access
            flat_observation=True,
        )
    raise ValueError(f"shifted dynamics are not supported for {domain!r} task {task!r}")
