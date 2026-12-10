"""Replay of stored states: restore a physics state, optionally take a stored action, read the result."""

from typing import Callable, Dict, Sequence, Tuple

import numpy as np


def replay(
    env, physics_states: Sequence[np.ndarray], actions: Sequence[np.ndarray], probes: Dict[str, Callable]
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """For every (physics state, action) pair, set ``env`` to the state and step it with the action.

    Returns the next observations [N, d_s] and, per probe, ``probe(physics)`` after each step [N, ...].
    """
    observations = []
    values: Dict[str, list] = {name: [] for name in probes}
    for state, action in zip(physics_states, actions):
        env.physics.set_state(state)
        if not (np.asarray(state) == env.physics.get_state()).all():
            raise ValueError("physics state did not round-trip through set_state")
        observations.append(env.step(action).observation["observations"])
        for name, probe in probes.items():
            values[name].append(probe(env.physics))
    return np.asarray(observations), {name: np.asarray(v) for name, v in values.items()}


def restore_state(env, physics_state: np.ndarray) -> None:
    """Reset ``env`` (keeping shifted dynamics) and restore an exact MuJoCo physics state.
    ``reset_context`` runs mj_forward, so position-derived quantities match the state."""
    env.reset()
    with env.physics.reset_context():
        env.physics.set_state(physics_state)
