"""The latent of the 4-sensor ANFIS on a state set (viz-plan.md section 2); per-rule contributions are
``zero_shot_rl.latent.anfis.rule_contributions``."""

from __future__ import annotations

import torch

from zero_shot_rl.analysis.anfis_semantic_viz.states import StateSet
from zero_shot_rl.latent.anfis import ANFIS, weighted_z


@torch.no_grad()
def latent_on(model: ANFIS, states: StateSet) -> torch.Tensor:
    sensors = torch.as_tensor(states.sensors, dtype=torch.float32)
    backward = torch.as_tensor(states.backward, dtype=torch.float32)
    return weighted_z(model(sensors), backward)
