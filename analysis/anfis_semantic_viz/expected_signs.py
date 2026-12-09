"""Expected direction of the ANFIS output per sensor, written from the reward code BEFORE any table was built.

Source: custom_dmc_tasks/walker.py `MultiTaskPlanarWalker.get_reward`.
  stand = (3 * tolerance(torso_height, >= stand height) + (1 + torso_upright) / 2) / 4
  walk  = stand * (5 * tolerance(horizontal_velocity, >= 1)  + 1) / 6
  run   = stand * (5 * tolerance(horizontal_velocity, >= 8)  + 1) / 6
  flip  = stand * (5 * tolerance(angmomentum, >= spin speed) + 1) / 6
Every term is non-decreasing in its sensor, so the reward does not decrease with torso_height and
torso_upright in any task, with horizontal_velocity for walk and run, and with angmomentum for flip.
The reward does not depend on the other sensors, so no direction is claimed for them.
"""

from typing import Dict, Tuple

EXPECTED_INCREASING: Dict[str, Tuple[str, ...]] = {
    "stand": ("torso_height", "torso_upright"),
    "walk": ("torso_height", "torso_upright", "horizontal_velocity"),
    "run": ("torso_height", "torso_upright", "horizontal_velocity"),
    "flip": ("torso_height", "torso_upright", "angmomentum"),
}
