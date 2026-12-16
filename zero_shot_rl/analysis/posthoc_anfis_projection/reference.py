"""Reference states, backward embeddings, stored latents and online ANFIS checkpoints for Stage A (§2.1, §4).

The 10k raw observations are regenerated from the RND dataset with the v2 reference settings (seed 42) and must
reproduce ``artifacts/anfis-semantic-viz/v2/reference_set.npz`` (sensors and standard FB ``B(s)``) to ``1e-6``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.agents.soft_fb.agent import SoftFB
from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.latent_z_stability import OnlineLatentSpec, load_latents_bundle, load_online_manifest_specs
from zero_shot_rl.analysis.posthoc_anfis_projection import config as C
from zero_shot_rl.analysis.posthoc_anfis_projection import solvers as S
from zero_shot_rl.data.reference import collect_reference_set
from zero_shot_rl.latent.anfis import ANFIS, get_consequent_theta, load_anfis
from zero_shot_rl.provenance import sha256

CPU = torch.device("cpu")


@dataclass
class Reference:
    """The 10k reference states: raw observations, sensors [N, 4] and both backward embeddings [N, 50] (float64)."""

    obs: np.ndarray
    sensors: np.ndarray
    backward: np.ndarray
    backward_soft: np.ndarray

    def save(self, path: Path) -> None:
        np.savez(path, obs=self.obs, sensors=self.sensors, backward=self.backward, backward_soft=self.backward_soft)

    @classmethod
    def load(cls, path: Path) -> "Reference":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["obs"], data["sensors"], data["backward"], data["backward_soft"])


def load_soft_agent(device: torch.device = CPU) -> SoftFB:
    agent = load_agent(C.SOFT_FB_CKPT, device)
    if not isinstance(agent, SoftFB):
        raise ValueError(f"expected a SoftFB checkpoint at {C.SOFT_FB_CKPT}, got {type(agent).__name__}")
    return agent.eval()


def regenerate_reference() -> Reference:
    """Regenerate obs and sensors, then compute ``B(s)`` (standard FB) and ``B_soft(s)`` on those same states."""
    obs, sensors, _, _ = collect_reference_set(
        dataset_path=C.RND_DATASET, domain=C.DOMAIN, sensor_names=list(C.SENSORS), tasks=list(C.TASKS), device=CPU, **C.REFERENCE
    )
    with torch.no_grad():
        backward = load_fb_agent(CPU).FB.backward_representation(obs)
        backward_soft = load_soft_agent(CPU).FB.backward_representation(obs)
    return Reference(obs.numpy(), sensors.numpy(), backward.double().numpy(), backward_soft.double().numpy())


def verify_against_v2(ref: Reference, path: Path = C.V2_REFERENCE, tol: float = C.REFERENCE_TOL) -> Dict[str, float]:
    """Max abs difference of sensors and ``B`` to the v2 reference set; raises above ``tol``."""
    with np.load(path, allow_pickle=False) as v2:
        diffs = {
            "sensors_max_abs_diff": float(np.abs(ref.sensors - v2["sensors"]).max()),
            "backward_max_abs_diff": float(np.abs(ref.backward - v2["backward"]).max()),
        }
    bad = {k: v for k, v in diffs.items() if not v < tol}
    if bad:
        raise ValueError(f"regenerated reference set differs from {path}: {bad} (tolerance {tol})")
    return diffs


def _id_key(latent_id: str) -> int:
    digits = re.sub(r"\D", "", latent_id)
    return int(digits) if digits else -1


@dataclass
class Latents:
    """``z [10, 50]`` of one (method, task), rows ordered by ``ids`` (``ref0..9`` or ``ft1000..1090``)."""

    ids: List[str]
    z: np.ndarray


def load_latents(directory: Path = C.LATENTS_DIR) -> Dict[Tuple[str, str], Latents]:
    """``{(method, task): Latents}`` for the 360 Walker latents of ``latents.npz``."""
    rows: Dict[Tuple[str, str], List[Tuple[str, np.ndarray]]] = {}
    for (domain, _, method, task, latent_id), z in load_latents_bundle(directory).items():
        if domain == C.DOMAIN:
            rows.setdefault((method, task), []).append((latent_id, np.asarray(z, dtype=np.float64)))
    out = {}
    for key, items in rows.items():
        items.sort(key=lambda item: _id_key(item[0]))
        out[key] = Latents([i for i, _ in items], np.stack([z for _, z in items]))
    missing = [(m, t) for m in C.METHODS for t in C.TASKS if (m, t) not in out]
    if missing:
        raise ValueError(f"latents.npz lacks {missing}")
    return out


def load_baseline_returns(csv_path: Path = C.EVAL_EPISODES_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df[(df["domain"] == C.DOMAIN) & df["eval_seed"].isin(C.EVAL_SEEDS)]


def baseline_matrix(df: pd.DataFrame, method: str, task: str, ids: List[str]) -> np.ndarray:
    """J(z_base) as ``[len(ids), 10]`` over latents and env seeds ``25..34``."""
    sub = df[(df["method"] == method) & (df["task"] == task)]
    wide = sub.pivot(index="latent_id", columns="eval_seed", values="episode_return")
    return wide.loc[ids, list(C.EVAL_SEEDS)].to_numpy(dtype=np.float64)


def online_anfis_specs(task: str) -> List[OnlineLatentSpec]:
    """The 10 online ANFIS checkpoints of ``task`` (latent_id ``ft1000..ft1090``) from the T6.5 manifests."""
    specs = load_online_manifest_specs(
        C.DOMAIN, repo_root=C.REPO_ROOT, manifest_paths=[C.REPO_ROOT / rel for rel in C.MANIFESTS], tasks=[task]
    )
    specs = sorted((s for s in specs if s.method == C.ANFIS_METHOD), key=lambda s: _id_key(s.latent_id))
    if len(specs) != C.N_LATENTS:
        raise ValueError(f"{task}: expected {C.N_LATENTS} online ANFIS checkpoints, found {len(specs)}")
    return specs


@dataclass
class LearnedBasis:
    """One online ANFIS seed in its own learned memberships: Phi_learned, M_learned and its scale-fixed theta~."""

    spec: OnlineLatentSpec
    model: ANFIS
    phi: np.ndarray
    m: np.ndarray
    theta: np.ndarray  # scale-fixed ||M theta|| = sqrt(50)

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.theta))

    @property
    def latent(self) -> np.ndarray:
        return S.latent_of(self.theta, self.m)


def load_learned_basis(spec: OnlineLatentSpec, ref: Reference) -> LearnedBasis:
    model, _ = load_anfis(spec.source_path)
    model = model.double().eval()
    if model.term_counts != C.TERM_COUNTS or tuple(model.sensor_names) != tuple(C.SENSORS):
        raise ValueError(f"{spec.source_path}: unexpected ANFIS structure {model.sensor_names} {model.term_counts}")
    phi = S.feature_matrix(model, torch.as_tensor(ref.sensors))
    m = S.mapping_matrix(ref.backward, phi)
    theta = get_consequent_theta(model).detach().double().numpy()
    return LearnedBasis(spec, model, phi, m, S.scale_fix(theta, m))


def checkpoint_hashes(paths: List[Path]) -> Dict[str, str]:
    return {str(p): sha256(p) for p in paths}
