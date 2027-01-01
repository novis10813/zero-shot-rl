"""Reference states, backward embeddings, stored latents and online ANFIS checkpoints of one domain (§2.1, §4).

The 10k raw observations are regenerated from the domain's RND dataset with the v2 reference settings (seed 42).
A domain with a ``v2_reference`` (Walker: ``artifacts/anfis-semantic-viz/v2/reference_set.npz``) must reproduce its
sensors and standard FB ``B(s)`` to ``1e-6``; one without it is only checked for shape, finiteness and norms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.agents.soft_fb.agent import SoftFB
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


def _verify_sha256(path: Path, expected: str) -> None:
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"{path}: sha256 mismatch, got {digest}, expected {expected}")


def load_fb_agent(spec: C.DomainSpec = C.DOMAIN_SPECS["walker"], device: torch.device = CPU) -> FB:
    if spec.fb_sha256:
        _verify_sha256(spec.fb_ckpt, spec.fb_sha256)
    agent = load_agent(spec.fb_ckpt, device)
    if not isinstance(agent, FB):
        raise ValueError(f"expected an FB checkpoint at {spec.fb_ckpt}, got {type(agent).__name__}")
    return agent.eval()


def load_soft_agent(device: torch.device = CPU, ckpt: Optional[Path] = None, expected_sha256: Optional[str] = None) -> SoftFB:
    path = ckpt or C.SOFT_FB_CKPT
    if expected_sha256:
        _verify_sha256(path, expected_sha256)
    agent = load_agent(path, device)
    if not isinstance(agent, SoftFB):
        raise ValueError(f"expected a SoftFB checkpoint at {path}, got {type(agent).__name__}")
    return agent.eval()


def regenerate_reference(spec: C.DomainSpec = C.DOMAIN_SPECS["walker"]) -> Reference:
    """Regenerate obs and sensors, then compute ``B(s)`` (standard FB) and ``B_soft(s)`` on those same states."""
    obs, sensors, _, _ = collect_reference_set(
        dataset_path=spec.rnd_dataset, domain=spec.domain, sensor_names=list(spec.sensors), tasks=list(spec.tasks), device=CPU, **C.REFERENCE
    )
    with torch.no_grad():
        backward = load_fb_agent(spec, CPU).FB.backward_representation(obs)
        backward_soft = load_soft_agent(CPU, spec.soft_fb_ckpt, spec.soft_fb_sha256).FB.backward_representation(obs)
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


def verify_reference(ref: Reference, spec: C.DomainSpec = C.DOMAIN_SPECS["walker"], tol: float = C.REFERENCE_TOL) -> Dict[str, Any]:
    """Check a regenerated reference set: against the v2 set if the domain has one, else its own integrity."""
    if spec.v2_reference is not None:
        return verify_against_v2(ref, spec.v2_reference, tol)
    n = len(ref.obs)
    shapes = {"sensors": (n, len(spec.sensors)), "backward": (n, C.Z_DIM), "backward_soft": (n, C.Z_DIM)}
    for name, shape in shapes.items():
        if getattr(ref, name).shape != shape:
            raise ValueError(f"reference {name} has shape {getattr(ref, name).shape}, expected {shape}")
    for name in ("obs", *shapes):
        if not np.isfinite(getattr(ref, name)).all():
            raise ValueError(f"reference {name} has non-finite values")
    summary: Dict[str, Any] = {"n_states": n}
    for name in ("backward", "backward_soft"):
        summary[f"{name}_min_row_norm"] = float(np.linalg.norm(getattr(ref, name), axis=1).min())
        if not summary[f"{name}_min_row_norm"] > 0:
            raise ValueError(f"reference {name} has a zero-norm row")
    return summary


def _id_key(latent_id: str) -> int:
    digits = re.sub(r"\D", "", latent_id)
    return int(digits) if digits else -1


@dataclass
class Latents:
    """``z [10, 50]`` of one (method, task), rows ordered by ``ids`` (``ref0..9`` or ``ft1000..1090``)."""

    ids: List[str]
    z: np.ndarray


def load_latents(directory: Optional[Path] = None, spec: C.DomainSpec = C.DOMAIN_SPECS["walker"]) -> Dict[Tuple[str, str], Latents]:
    """``{(method, task): Latents}`` for the 360 latents of the domain in ``latents.npz``."""
    rows: Dict[Tuple[str, str], List[Tuple[str, np.ndarray]]] = {}
    for (domain, _, method, task, latent_id), z in load_latents_bundle(directory or spec.latents_dir).items():
        if domain == spec.domain:
            rows.setdefault((method, task), []).append((latent_id, np.asarray(z, dtype=np.float64)))
    out = {}
    for key, items in rows.items():
        items.sort(key=lambda item: _id_key(item[0]))
        out[key] = Latents([i for i, _ in items], np.stack([z for _, z in items]))
    missing = [(m, t) for m in C.METHODS for t in spec.tasks if (m, t) not in out]
    if missing:
        raise ValueError(f"latents.npz lacks {missing}")
    return out


def load_baseline_returns(
    csv_path: Optional[Path] = None, spec: C.DomainSpec = C.DOMAIN_SPECS["walker"], eval_seeds: Sequence[int] = C.EVAL_SEEDS
) -> pd.DataFrame:
    path = csv_path or spec.eval_episodes_csv
    df = pd.read_csv(path)
    df = df[(df["domain"] == spec.domain) & df["eval_seed"].isin(eval_seeds)]
    missing = sorted(set(eval_seeds) - set(df["eval_seed"]))
    if missing:
        raise ValueError(f"{path} has no {spec.domain} episodes on env seeds {missing}; pass a --latents-dir evaluated on them")
    return df


def baseline_matrix(df: pd.DataFrame, method: str, task: str, ids: List[str], eval_seeds: Sequence[int] = C.EVAL_SEEDS) -> np.ndarray:
    """J(z_base) as ``[len(ids), len(eval_seeds)]``."""
    sub = df[(df["method"] == method) & (df["task"] == task)]
    wide = sub.pivot(index="latent_id", columns="eval_seed", values="episode_return")
    return wide.loc[ids, list(eval_seeds)].to_numpy(dtype=np.float64)


def online_anfis_specs(task: str, spec: C.DomainSpec = C.DOMAIN_SPECS["walker"]) -> List[OnlineLatentSpec]:
    """The 10 online ANFIS checkpoints of ``task`` (latent_id ``ft1000..ft1090``) from the T6.5 manifests."""
    specs = load_online_manifest_specs(
        spec.domain, repo_root=C.REPO_ROOT, manifest_paths=[C.REPO_ROOT / rel for rel in spec.manifests], tasks=[task]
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


def load_learned_basis(spec: OnlineLatentSpec, ref: Reference, domain_spec: C.DomainSpec = C.DOMAIN_SPECS["walker"]) -> LearnedBasis:
    model, _ = load_anfis(spec.source_path)
    model = model.double().eval()
    if model.term_counts != domain_spec.term_counts or tuple(model.sensor_names) != domain_spec.sensors:
        raise ValueError(f"{spec.source_path}: unexpected ANFIS structure {model.sensor_names} {model.term_counts}")
    phi = S.feature_matrix(model, torch.as_tensor(ref.sensors))
    m = S.mapping_matrix(ref.backward, phi)
    theta = get_consequent_theta(model).detach().double().numpy()
    return LearnedBasis(spec, model, phi, m, S.scale_fix(theta, m))


def checkpoint_hashes(paths: List[Path]) -> Dict[str, str]:
    return {str(p): sha256(p) for p in paths}
