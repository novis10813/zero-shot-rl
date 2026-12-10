"""Building an ANFIS state weighting: its YAML config, sensors and supervised warm start."""

import copy
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
import yaml

from zero_shot_rl.envs.sensors import validate_sensors
from zero_shot_rl.latent.anfis import ANFIS, parse_sensor_specs, weighted_z


def load_anfis_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a standalone ANFIS architecture/sensor YAML (``configs/anfis/<domain>.yaml``)."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"ANFIS config {path} must be a YAML mapping")
    if "anfis" in raw:
        anfis_block = raw["anfis"]
        if not isinstance(anfis_block, dict):
            raise ValueError(f"'anfis' section in {path} must be a mapping")
        return copy.deepcopy(anfis_block)
    return copy.deepcopy(raw)


def resolve_anfis_sensors(anfis_cfg: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Validate and resolve ``(domain, enabled_sensor_specs, enabled_sensor_names)`` from ``anfis:`` config."""
    domain = str(anfis_cfg.get("domain", "walker"))
    sensor_specs = parse_sensor_specs(anfis_cfg)
    sensor_names = validate_sensors(domain, [s["name"] for s in sensor_specs])
    return domain, sensor_specs, sensor_names


def warmstart_anfis(
    model: ANFIS,
    features: torch.Tensor,
    target_rewards: torch.Tensor,
    backward_repr: torch.Tensor,
    z_r: torch.Tensor,
    steps: int,
    lr: float,
    weight_decay: float = 0.0,
) -> Dict[str, float]:
    """Supervised warm-start fitting ANFIS(features) to true task rewards."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    mse = float("nan")
    for _ in range(steps):
        opt.zero_grad()
        pred = model(features)
        loss = F.mse_loss(pred, target_rewards)
        loss.backward()
        opt.step()
        mse = float(loss.item())
    model.eval()
    with torch.no_grad():
        mu_z = weighted_z(model(features), backward_repr)
        cos = float(F.cosine_similarity(mu_z.unsqueeze(0), z_r.unsqueeze(0)).item())
    return {"warmstart_mse": mse, "warmstart_cos": cos}
