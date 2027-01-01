"""Stage A evaluation and analysis for latent-z stability (zero-shot vs. finetuned z).

Implements the pre-registered Stage A protocol in ``docs/latent-z-stability/stability-plan.md``:
  - ``--mode eval``: Evaluates Frozen FB (z_r), BLS, Soft FB (z_r) across 10 independent 10k
    reference subsamples (ref_seed in {0..9}), and re-evaluates all 10 finetuned seeds
    (ft1000..ft1090) from T6.5 clean manifests on held-out test seeds (25..44) on a single
    uniform device. Saves per-episode returns, all latent vectors, and implied-reward
    correlation matrices on a fixed 10k reference set (ref_seed=42).
  - ``--mode replace``: Copies a merged directory (``--base-dir``) and swaps in the
    ``(domain, method)`` entries of a partial eval shard (``--override-dir``).
  - ``--mode analyze``: Pure CPU/NumPy/SciPy/Matplotlib analysis computing one-way
    random-effects ANOVA variance decomposition, tail robustness, spherical latent geometry,
    semantic implied-reward consistency, the Stage A -> Stage B gate table, markdown report
    tables, and summary figures.

Usage (repo root on idlab1):
    MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.latent_z_stability \
        --mode eval --device cuda:0 --out-dir artifacts/latent-z-stability/stage_a

    # Re-evaluate one method from other manifests, then splice it into a merged directory
    MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.latent_z_stability \
        --mode eval --methods "ANFIS (sep-CMA-ES)" --manifest-overrides walker=<manifest.json> \
        --domains walker --out-dir <shard>
    uv run python -m zero_shot_rl.analysis.latent_z_stability \
        --mode replace --base-dir <merged> --override-dir <shard> --out-dir <new_merged>

    uv run python -m zero_shot_rl.analysis.latent_z_stability \
        --mode analyze --in-dir artifacts/latent-z-stability/stage_a \
        --out-dir artifacts/latent-z-stability/stage_a/summary
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zero_shot_rl.inference.metrics import iqm
from zero_shot_rl.inference.replay import replay

GROUP_PRIMARY_OFFLINE = "primary_offline"
GROUP_PRIMARY_ONLINE = "primary_online"
GROUP_SECONDARY_BACKBONE = "secondary_backbone"

GROUP_DISPLAY_NAMES: Dict[str, str] = {
    GROUP_PRIMARY_OFFLINE: "Primary (Zero-shot / Offline)",
    GROUP_PRIMARY_ONLINE: "Primary (Online Finetuned)",
    GROUP_SECONDARY_BACKBONE: "Secondary (Backbone Reference)",
}

METHOD_NAME_MAP: Dict[str, str] = {
    "直接搜 z (CMA-ES full-cov)": "CMA-ES (z)",
    "CMA-ES (z)": "CMA-ES (z)",
    "ANFIS (sep-CMA-ES)": "ANFIS (sep-CMA-ES)",
    "LoLA": "LoLA (z)",
    "LoLA (z)": "LoLA (z)",
    "ReLA": "ReLA (z)",
    "ReLA (z)": "ReLA (z)",
    "OpTI-BFM (UCB)": "OpTI-BFM (UCB)",
    "OpTI-BFM (TS)": "OpTI-BFM (TS)",
    "CEM (z)": "CEM (z)",
    "Frozen FB z_r": "Frozen FB (z_r)",
    "Frozen FB (z_r)": "Frozen FB (z_r)",
    "BLS": "BLS",
    "Soft FB (z_r)": "Soft FB (z_r)",
}

OFFLINE_METHODS: Tuple[str, ...] = ("Frozen FB (z_r)", "BLS")
SOFT_METHOD = "Soft FB (z_r)"

METHOD_ORDER: Tuple[str, ...] = (
    "Frozen FB (z_r)",
    "BLS",
    "CMA-ES (z)",
    "ANFIS (sep-CMA-ES)",
    "LoLA (z)",
    "ReLA (z)",
    "OpTI-BFM (UCB)",
    "OpTI-BFM (TS)",
    "CEM (z)",
    "Soft FB (z_r)",
)

DOMAIN_CONFIGS: Dict[str, Dict[str, Any]] = {
    "walker": {
        "fb_checkpoint": "/home/sam/zsrl-artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt",
        "softfb_checkpoint": "/home/sam/zsrl-artifacts/T6.5-more-env/softfb/walker_s4_580000.pt",
        "dataset_path": "/home/sam/zsrl-datasets/walker/rnd/dataset.npz",
        "tasks": ("stand", "walk", "run", "flip"),
        "manifests": (
            "configs/latent-z-stability/manifests/walker_clean_fb.json",
            "configs/latent-z-stability/manifests/batch4/walker_clean_fb.json",
        ),
    },
    "quadruped": {
        "fb_checkpoint": "/home/sam/zsrl-artifacts/T6.5-more-env/quadruped_s3_220000.pt",
        "softfb_checkpoint": "/home/sam/zsrl-artifacts/T6.5-more-env/softfb/quadruped_s0_60000.pt",
        "dataset_path": "/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz",
        "tasks": ("stand", "jump", "roll", "roll_fast"),
        "manifests": (
            "configs/latent-z-stability/manifests/quadruped_clean_fb.json",
            "configs/latent-z-stability/manifests/batch2/quadruped_clean_fb.json",
            "configs/latent-z-stability/manifests/batch4/quadruped_clean_fb.json",
        ),
    },
    "point_mass_maze": {
        "fb_checkpoint": "/home/sam/zsrl-artifacts/T6.5-more-env/point_mass_maze_s2_840000.pt",
        "softfb_checkpoint": "/home/sam/zsrl-artifacts/T6.5-more-env/softfb/point_mass_maze_s4_840000.pt",
        "dataset_path": "/home/sam/zsrl-datasets/point_mass_maze/rnd/dataset.npz",
        "tasks": ("reach_top_left", "reach_top_right", "reach_bottom_left", "reach_bottom_right"),
        "manifests": (
            "configs/latent-z-stability/manifests/point_mass_maze_clean_fb.json",
        ),
    },
}

BLS_DEFAULTS: Dict[str, Any] = {
    "top_frac": 0.05,
    "g_mode": "top_frac",
    "lam": None,
    "target_cos": 0.95,
    "lr": 0.03,
    "steps": 500,
    "lam_min": 1e-4,
    "lam_max": 1e6,
    "bisect_iters": 20,
    "cos_tol": 1e-3,
}
BLS_CONFIG_KEYS: Tuple[str, ...] = ("target_cos", "lr", "top_frac", "steps")

EVAL_EPISODE_FIELDS: Tuple[str, ...] = (
    "domain",
    "group",
    "method",
    "task",
    "latent_id",
    "eval_seed",
    "episode_return",
)

PER_TASK_FIELDS: Tuple[str, ...] = (
    "domain",
    "group",
    "method",
    "task",
    "n_latents",
    "n_eval_seeds",
    "mean",
    "iqm",
    "median",
    "iqr",
    "min_z",
    "cvar_20",
    "sigma_z",
    "sigma_e",
    "sigma_z2",
    "sigma_e2",
    "std_z_mean",
    "icc",
    "cv",
    "mean_pairwise_cos",
    "angular_std_rad",
    "angular_std_deg",
    "mean_implied_reward_corr",
)

DOMAIN_SUMMARY_FIELDS: Tuple[str, ...] = (
    "domain",
    "group",
    "method",
    "n_tasks",
    "mean",
    "iqm",
    "median",
    "iqr",
    "min_z",
    "cvar_20",
    "sigma_z",
    "sigma_e",
    "std_z_mean",
    "icc",
    "cv",
    "mean_pairwise_cos",
    "angular_std_rad",
    "angular_std_deg",
    "mean_implied_reward_corr",
)


@dataclass(frozen=True)
class OnlineLatentSpec:
    """One deduplicated online-finetuned latent specification from T6.5 clean manifests."""

    domain: str
    group: str
    method: str
    task: str
    latent_id: str
    source_path: Path
    selected_step: Optional[int] = None


def default_repo_root() -> Path:
    """Return the repository root inferred from this script's location."""
    return Path(__file__).resolve().parents[2]


def normalize_method_name(raw_name: str) -> str:
    """Map raw manifest method labels to clean English display names."""
    cleaned = str(raw_name).strip()
    return METHOD_NAME_MAP.get(cleaned, cleaned)


def parse_manifest_overrides(
    entries: Sequence[str], domains: Sequence[str], repo_root: Path
) -> Dict[str, List[Path]]:
    """``domain=path`` strings to ``{domain: [path]}``; relative paths are taken from ``repo_root``."""
    out: Dict[str, List[Path]] = {}
    for entry in entries:
        domain, sep, raw = entry.partition("=")
        if not sep or domain not in domains or not raw:
            raise ValueError(f"--manifest-overrides {entry!r}: expected DOMAIN=PATH with DOMAIN in {list(domains)}")
        path = Path(raw)
        out.setdefault(domain, []).append(path if path.is_absolute() else repo_root / path)
    return out


def load_bls_config(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    """``{domain: {task: BLS_CONFIG_KEYS}}``; a listed domain lists all of its tasks, others keep BLS_DEFAULTS."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    for domain, per_task in payload.items():
        tasks = DOMAIN_CONFIGS.get(domain, {}).get("tasks")
        if tasks is None or set(per_task) != set(tasks):
            raise ValueError(f"{path}: {domain!r} must be a known domain listing exactly its tasks {tasks}")
        for task, params in per_task.items():
            if set(params) != set(BLS_CONFIG_KEYS):
                raise ValueError(f"{path}: {domain}/{task} needs exactly {BLS_CONFIG_KEYS}, got {sorted(params)}")
    return payload


def load_softfb_config(path: Path, domains: Sequence[str], repo_root: Path) -> Dict[str, Path]:
    """``{domain: checkpoint}`` covering every evaluated domain; relative paths are taken from ``repo_root``."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(payload) - set(DOMAIN_CONFIGS))
    missing = sorted(set(domains) - set(payload))
    if unknown or missing:
        raise ValueError(f"{path}: unknown domains {unknown}, missing evaluated domains {missing}")
    return {domain: repo_root / ckpt for domain, ckpt in payload.items()}


STEP0_Z_TOLERANCE = 1e-5


def _beats_every_trained_step(pt_path: Path, task: str, best_iqm: Optional[float]) -> bool:
    """Whether only step 0 of the run's ``table6.csv`` can have produced ``best_iqm``."""
    table = pt_path.parent.parent / "table6.csv"
    if best_iqm is None or not table.is_file():
        return False
    with open(table, newline="", encoding="utf-8") as f:
        trained = [float(row[task]) for row in csv.DictReader(f) if int(row["step"]) > 0]
    # table6.csv rounds to 6 decimals; a tie with a trained step is not evidence of step 0.
    return bool(trained) and best_iqm > max(trained) + 1e-5


def step0_best_fallbacks(specs: Sequence[OnlineLatentSpec]) -> List[Dict[str, str]]:
    """``*_best.pt`` entries that hold the untrained step-0 latent rather than a finetuned one."""
    import torch

    found: List[Dict[str, str]] = []
    for sp in specs:
        if not sp.source_path.name.endswith("_best.pt"):
            continue
        ckpt = torch.load(sp.source_path, map_location="cpu", weights_only=True)
        meta = ckpt.get("meta", ckpt)
        z, z_r = meta.get("z"), meta.get("z_r")
        if meta.get("best_step") == 0:
            reason = "best_step == 0"
        elif z is not None and z_r is not None and float((z - z_r).abs().max()) < STEP0_Z_TOLERANCE:
            reason = "z == z_r"
        elif meta.get("best_step") is None and _beats_every_trained_step(sp.source_path, sp.task, meta.get("best_iqm")):
            reason = "best_iqm is the step-0 score in table6.csv"
        else:
            continue
        found.append({
            "domain": sp.domain, "method": sp.method, "task": sp.task, "latent_id": sp.latent_id,
            "path": str(sp.source_path), "reason": reason,
        })
    return found


def _step0_record(entries: Sequence[Mapping[str, str]], complete: bool = True) -> Dict[str, Any]:
    """``count`` is None when some source was never checked; ``entries`` then lists only the known ones."""
    if complete:
        return {"count": len(entries), "entries": list(entries)}
    return {"count": None, "status": "unknown_in_legacy_source", "entries": list(entries)}


def _step0_entries(metadata: Mapping[str, Any]) -> Tuple[List[Dict[str, str]], bool]:
    """``(known entries, whether they are all of them)`` recorded in an eval ``metadata.json``."""
    record = metadata.get("step0_best_fallbacks", {})
    return list(record.get("entries", [])), record.get("count") is not None


def method_sort_key(method: str) -> Tuple[int, str]:
    """Stable display ordering for methods across tables and plots."""
    try:
        return (METHOD_ORDER.index(method), method)
    except ValueError:
        return (len(METHOD_ORDER), method)


def resolve_domain_tasks(
    domain: str,
    requested_tasks: Optional[Sequence[str]] = None,
    strict_unknown: bool = False,
) -> List[str]:
    """Resolve ordered task list for ``domain``, optionally filtered by ``requested_tasks``."""
    if domain not in DOMAIN_CONFIGS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {tuple(DOMAIN_CONFIGS)}")
    valid_tasks = list(DOMAIN_CONFIGS[domain]["tasks"])
    if requested_tasks is None:
        return valid_tasks
    req_list = [str(t).strip() for t in requested_tasks]
    req_set = set(req_list)
    if strict_unknown:
        unknown = [t for t in req_list if t not in valid_tasks]
        if unknown:
            raise ValueError(
                f"Unknown tasks {unknown} for domain {domain!r}; valid tasks are {valid_tasks}"
            )
    matched = [t for t in valid_tasks if t in req_set]
    if not matched:
        raise ValueError(
            f"None of requested tasks {req_list} match domain {domain!r}; valid tasks are {valid_tasks}"
        )
    return matched


def load_online_manifest_specs(
    domain: str,
    repo_root: Optional[Path] = None,
    manifest_paths: Optional[Sequence[Path]] = None,
    tasks: Optional[Sequence[str]] = None,
) -> List[OnlineLatentSpec]:
    """Load and deduplicate online finetuned ``.pt`` specs for a clean domain.

    Filters out ``source_type != 'pt'`` entries (since ``Frozen FB (z_r)``, ``BLS``,
    and ``Soft FB (z_r)`` are evaluated across ``ref_seed in {0..9}`` directly),
    normalizes method labels to English, and deduplicates by ``(method, task, latent_id)``.
    """
    if domain not in DOMAIN_CONFIGS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {tuple(DOMAIN_CONFIGS)}")
    root = repo_root if repo_root is not None else default_repo_root()
    valid_tasks = tuple(DOMAIN_CONFIGS[domain]["tasks"])
    task_order = {t: i for i, t in enumerate(valid_tasks)}

    if manifest_paths is None:
        paths = [root / rel for rel in DOMAIN_CONFIGS[domain]["manifests"]]
    else:
        paths = [Path(p) for p in manifest_paths]

    dedup: Dict[Tuple[str, str, str], OnlineLatentSpec] = {}
    for mpath in paths:
        payload = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Manifest {mpath} must contain a JSON list, got {type(payload).__name__}")
        for idx, item in enumerate(payload):
            src_type = str(item.get("source_type", "")).strip()
            if src_type != "pt":
                continue
            raw_method = str(item["method"]).strip()
            method = normalize_method_name(raw_method)
            task = str(item["task"]).strip()
            if task not in task_order:
                raise ValueError(
                    f"Manifest {mpath} entry #{idx} has task {task!r} not in {domain} tasks {valid_tasks}"
                )
            latent_id = str(item["run_id"]).strip()
            src_path_raw = item.get("source_path")
            if not src_path_raw:
                raise ValueError(f"Manifest {mpath} entry #{idx} missing source_path")
            src_path = Path(str(src_path_raw).strip())
            if not src_path.is_absolute():
                src_path = root / src_path
            sel_raw = item.get("selected_step")
            selected_step = int(sel_raw) if sel_raw not in (None, "") else None
            spec = OnlineLatentSpec(
                domain=domain,
                group=GROUP_PRIMARY_ONLINE,
                method=method,
                task=task,
                latent_id=latent_id,
                source_path=src_path,
                selected_step=selected_step,
            )
            key = (method, task, latent_id)
            if key in dedup and dedup[key].source_path != spec.source_path:
                raise ValueError(
                    f"Conflicting duplicate manifest entry for {domain}/{key}: "
                    f"{dedup[key].source_path} vs {spec.source_path}"
                )
            dedup[key] = spec

    allowed_tasks = set(resolve_domain_tasks(domain, tasks)) if tasks is not None else None
    specs = [sp for sp in dedup.values() if allowed_tasks is None or sp.task in allowed_tasks]
    return sorted(
        specs,
        key=lambda sp: (method_sort_key(sp.method), task_order[sp.task], sp.latent_id),
    )


# ---------------------------------------------------------------------------
# Pure statistical & geometric metrics (CPU / NumPy / SciPy)
# ---------------------------------------------------------------------------


def anova_variance_decomposition(returns_matrix: np.ndarray) -> Dict[str, float]:
    """One-way random-effects ANOVA variance decomposition of ``R_{i,e}``.

    Args:
        returns_matrix: 2D array of shape ``[M, E]`` where rows are ``M`` latents
            and columns are ``E`` evaluation seeds.

    Returns:
        Dictionary with ``mean``, ``sigma_z``, ``sigma_e``, ``sigma_z2``, ``sigma_e2``,
        ``std_z_mean`` (raw ddof=1 std of per-z means), ``icc``, ``cv``, ``ms_b``, ``ms_w``.
    """
    arr = np.asarray(returns_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D returns matrix [M, E], got shape {arr.shape}")
    m_latents, n_eval = arr.shape
    if m_latents < 1 or n_eval < 1:
        raise ValueError(f"Returns matrix must be non-empty, got shape {arr.shape}")

    per_z_means = np.mean(arr, axis=1)
    grand_mean = float(np.mean(per_z_means))

    if n_eval > 1:
        within_vars = np.var(arr, axis=1, ddof=1)
        ms_w = float(np.mean(within_vars))
    else:
        ms_w = 0.0

    if m_latents > 1:
        between_var_of_means = float(np.var(per_z_means, axis=0, ddof=1))
        ms_b = float(n_eval * between_var_of_means)
        std_z_mean = float(np.sqrt(max(0.0, between_var_of_means)))
        sigma_z2 = float(max(0.0, (ms_b - ms_w) / float(n_eval)))
    else:
        ms_b = 0.0
        std_z_mean = 0.0
        sigma_z2 = 0.0

    sigma_e2 = float(max(0.0, ms_w))
    sigma_z = float(np.sqrt(sigma_z2))
    sigma_e = float(np.sqrt(sigma_e2))

    denom = sigma_z2 + sigma_e2
    icc = float(sigma_z2 / denom) if denom > 0.0 else 0.0
    cv = float(sigma_z / abs(grand_mean)) if abs(grand_mean) > 1e-12 else float("nan")

    return {
        "mean": grand_mean,
        "sigma_z": sigma_z,
        "sigma_e": sigma_e,
        "sigma_z2": sigma_z2,
        "sigma_e2": sigma_e2,
        "std_z_mean": std_z_mean,
        "icc": icc,
        "cv": cv,
        "ms_b": ms_b,
        "ms_w": ms_w,
    }


def tail_robustness_metrics(per_z_means: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Tail robustness metrics across the ``M`` per-latent mean returns."""
    arr = np.asarray(per_z_means, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("per_z_means must be non-empty")
    sorted_vals = np.sort(arr)
    k_tail = max(1, int(np.floor(0.2 * arr.size)))
    q25, q75 = np.percentile(sorted_vals, [25.0, 75.0])
    return {
        "iqm": iqm(sorted_vals),
        "median": float(np.median(sorted_vals)),
        "iqr": float(q75 - q25),
        "min_z": float(sorted_vals[0]),
        "cvar_20": float(np.mean(sorted_vals[:k_tail])),
    }


def latent_geometry_metrics(z_matrix: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    """Spherical dispersion metrics for ``M`` latents on the ``sqrt(d_z)``-sphere.

    Computes:
      - ``mean_pairwise_cos``: mean off-diagonal pairwise cosine similarity.
      - ``angular_std_rad`` / ``angular_std_deg``: RMS geodesic angle
        ``sqrt(mean_i arccos(clip(z_hat_i^T mu_hat, -1, 1))^2)`` to the extrinsic
        Fréchet mean ``mu_hat = sum(z_hat_i) / ||sum(z_hat_i)||``.
    """
    arr = np.asarray(z_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError(f"Expected 2D latent matrix [M, d_z] with M >= 1, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = arr / np.maximum(norms, eps)

    m = unit.shape[0]
    if m == 1:
        return {
            "mean_pairwise_cos": 1.0,
            "angular_std_rad": 0.0,
            "angular_std_deg": 0.0,
        }

    cos_mat = np.clip(unit @ unit.T, -1.0, 1.0)
    offdiag_mask = ~np.eye(m, dtype=bool)
    mean_pairwise_cos = float(np.mean(cos_mat[offdiag_mask]))

    mean_dir = np.sum(unit, axis=0)
    mean_norm = float(np.linalg.norm(mean_dir))
    if mean_norm <= eps:
        # Antipodal / symmetric cancellation: fall back to pi/2 dispersion.
        angular_std_rad = float(np.pi / 2.0)
    else:
        mu_hat = mean_dir / mean_norm
        dots = np.clip(unit @ mu_hat, -1.0, 1.0)
        angles = np.arccos(dots)
        angular_std_rad = float(np.sqrt(np.mean(angles ** 2)))

    return {
        "mean_pairwise_cos": mean_pairwise_cos,
        "angular_std_rad": angular_std_rad,
        "angular_std_deg": float(np.degrees(angular_std_rad)),
    }


def implied_reward_correlation(
    b_ref: np.ndarray,
    z_matrix: np.ndarray,
    rcond: float = 1e-12,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Pairwise Pearson correlation of implied rewards ``r_{z_i}(s) = B(s)^T Sigma_B^{-1} z_i``.

    Args:
        b_ref: Backward representations ``B(s)`` of shape ``[N, d_z]`` on a fixed reference set.
        z_matrix: Latent matrix ``Z`` of shape ``[M, d_z]``.
        rcond: Pseudo-inverse cutoff for ``Sigma_B = B^T B / N`` (matches ``inv`` when well-conditioned).

    Returns:
        Dictionary with ``corr_matrix`` (``[M, M]`` float64) and ``mean_offdiag_corr`` (float).
    """
    b = np.asarray(b_ref, dtype=np.float64)
    z = np.asarray(z_matrix, dtype=np.float64)
    if b.ndim != 2 or z.ndim != 2:
        raise ValueError(f"Expected 2D arrays B [N, d] and Z [M, d], got {b.shape} and {z.shape}")
    if b.shape[1] != z.shape[1]:
        raise ValueError(f"Feature dimension mismatch: B has {b.shape[1]}, Z has {z.shape[1]}")
    if b.shape[0] < 2:
        raise ValueError(f"Need at least 2 reference states, got {b.shape[0]}")

    sigma_b = (b.T @ b) / float(b.shape[0])
    sigma_b_inv = np.linalg.pinv(sigma_b, rcond=rcond)
    phi_ref = b @ sigma_b_inv  # [N, d_z]
    implied = phi_ref @ z.T  # [N, M]

    m = z.shape[0]
    if m == 1:
        return {"corr_matrix": np.ones((1, 1), dtype=np.float64), "mean_offdiag_corr": 1.0}

    centered = implied - np.mean(implied, axis=0, keepdims=True)
    col_norms = np.linalg.norm(centered, axis=0, keepdims=True)
    valid = (col_norms.reshape(-1) > eps)
    normed = np.zeros_like(centered)
    if np.any(valid):
        normed[:, valid] = centered[:, valid] / col_norms[:, valid]

    corr = np.clip(normed.T @ normed, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    offdiag_mask = ~np.eye(m, dtype=bool)
    mean_offdiag = float(np.mean(corr[offdiag_mask]))
    return {"corr_matrix": corr, "mean_offdiag_corr": mean_offdiag}


# ---------------------------------------------------------------------------
# I/O & provenance helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_head_sha(repo_root: Path) -> str:
    """Return ``git rev-parse HEAD`` for ``repo_root`` (or ``'unknown'`` on failure)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via a temporary sibling file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    """Write CSV rows atomically via a temporary sibling file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_latents_bundle(
    out_dir: Path,
    latents_map: Mapping[Tuple[str, str, str, str, str], np.ndarray],
) -> None:
    """Atomically save ``latents.npz`` (per-domain ``Z__<domain>`` arrays) and ``latents_index.json``.

    Supports heterogeneous latent dimensions across domains (e.g., ``d_z=50`` on walker/quadruped
    and ``d_z=100`` on point_mass_maze).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_keys = sorted(
        latents_map.keys(),
        key=lambda k: (k[0], k[1], method_sort_key(k[2]), k[3], k[4]),
    )

    dims_by_domain: Dict[str, set[int]] = {}
    for k in ordered_keys:
        vec = np.asarray(latents_map[k], dtype=np.float32).reshape(-1)
        dims_by_domain.setdefault(k[0], set()).add(int(vec.shape[0]))

    grouped_vecs: Dict[str, List[np.ndarray]] = {}
    index_entries: List[Dict[str, Any]] = []
    for k in ordered_keys:
        vec = np.asarray(latents_map[k], dtype=np.float32).reshape(-1)
        dom = k[0]
        if len(dims_by_domain[dom]) == 1:
            arr_key = f"Z__{dom}"
        else:
            arr_key = f"Z__{dom}__d{vec.shape[0]}"
        bucket = grouped_vecs.setdefault(arr_key, [])
        row_idx = len(bucket)
        bucket.append(vec)
        index_entries.append(
            {
                "domain": k[0],
                "group": k[1],
                "method": k[2],
                "task": k[3],
                "latent_id": k[4],
                "array_key": arr_key,
                "row_index": row_idx,
            }
        )

    npz_payload: Dict[str, np.ndarray] = (
        {arr_key: np.stack(vecs, axis=0) for arr_key, vecs in grouped_vecs.items()}
        if grouped_vecs
        else {"Z": np.empty((0, 0), dtype=np.float32)}
    )

    npz_path = out_dir / "latents.npz"
    tmp_npz = out_dir / "latents.tmp.npz"
    np.savez(tmp_npz, **npz_payload)
    os.replace(tmp_npz, npz_path)

    atomic_write_text(
        out_dir / "latents_index.json",
        json.dumps(index_entries, indent=2) + "\n",
    )


def load_latents_bundle(in_dir: Path) -> Dict[Tuple[str, str, str, str, str], np.ndarray]:
    """Load ``latents.npz`` and ``latents_index.json`` into a keyed dict.

    Backward-compatible with legacy single-array ``Z`` shards (without ``array_key``).
    """
    npz_path = in_dir / "latents.npz"
    idx_path = in_dir / "latents_index.json"
    if not npz_path.exists() or not idx_path.exists():
        return {}
    entries = json.loads(idx_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    out: Dict[Tuple[str, str, str, str, str], np.ndarray] = {}
    for entry in entries:
        key = (
            str(entry["domain"]),
            str(entry["group"]),
            str(entry["method"]),
            str(entry["task"]),
            str(entry["latent_id"]),
        )
        arr_key = str(entry.get("array_key", "Z"))
        out[key] = arrays[arr_key][int(entry["row_index"])]
    return out


# ---------------------------------------------------------------------------
# --mode eval implementation (lazy torch / MuJoCo / FB imports)
# ---------------------------------------------------------------------------


def _load_existing_eval_rows(
    csv_path: Path, expected_eval_seeds: Sequence[int]
) -> Tuple[List[Dict[str, Any]], set[Tuple[str, str, str, str, str]]]:
    """Read existing ``eval_episodes.csv`` and return complete rows and completed latent keys."""
    if not csv_path.exists():
        return [], set()
    expected_set = {int(s) for s in expected_eval_seeds}
    by_key: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                row["domain"],
                row["group"],
                row["method"],
                row["task"],
                row["latent_id"],
            )
            by_key.setdefault(key, []).append(
                {
                    "domain": row["domain"],
                    "group": row["group"],
                    "method": row["method"],
                    "task": row["task"],
                    "latent_id": row["latent_id"],
                    "eval_seed": int(row["eval_seed"]),
                    "episode_return": float(row["episode_return"]),
                }
            )
    kept_rows: List[Dict[str, Any]] = []
    completed: set[Tuple[str, str, str, str, str]] = set()
    for key, rows in by_key.items():
        seeds_present = {int(r["eval_seed"]) for r in rows}
        if expected_set.issubset(seeds_present):
            completed.add(key)
            kept_rows.extend(rows)
    return kept_rows, completed


def _load_domain_dataset_once(
    dataset_path: Path,
    domain: str,
    tasks: Sequence[str],
    dataset_transitions: int,
    discount: float,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Load the 100k dataset ONCE on CPU, keep only ``physics`` and ``actions``, and free the buffer."""
    import torch
    from zero_shot_rl.agents.fb.replay_buffer import FBReplayBuffer
    from zero_shot_rl.envs.rewards import RewardFunctionConstructor

    cpu = torch.device("cpu")
    rc = RewardFunctionConstructor(domain_name=domain, task_names=list(tasks), seed=42, device=cpu)
    buffer = FBReplayBuffer(
        reward_constructor=rc,
        dataset_path=dataset_path,
        transitions=int(dataset_transitions),
        relabel=False,
        task=None,
        device=cpu,
        discount=float(discount),
        action_condition=None,
    )
    physics = np.asarray(buffer.storage["physics"])
    actions = buffer.storage["actions"].detach().cpu().numpy()
    del buffer
    gc.collect()
    return physics, actions, rc


def _sample_reference_subset_from_pool(
    physics: np.ndarray,
    actions: np.ndarray,
    rc: Any,
    tasks: Sequence[str],
    z_inference_steps: int,
    ref_seed: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Sample ``z_inference_steps`` transitions from the preloaded 100k pool using ``ref_seed``.

    Uses the replay of ``zero_shot_rl.finetune.anfis_z.collect_reference_set`` while avoiding
    reloading the multi-GB dataset file for every seed.
    """
    import torch

    n_total = len(physics)
    if z_inference_steps > n_total:
        raise ValueError(f"z_inference_steps ({z_inference_steps}) exceeds loaded transitions ({n_total})")
    gen = torch.Generator().manual_seed(int(ref_seed))
    idx = torch.randint(0, n_total, (int(z_inference_steps),), generator=gen).numpy()

    next_obs, values = replay(rc.env, physics[idx], actions[idx], {"rewards": rc})
    obs_arr = next_obs.astype(np.float32)
    rew_arr = values["rewards"].astype(np.float32)
    rewards = {task: rew_arr[:, i : i + 1].copy() for i, task in enumerate(tasks)}
    return obs_arr, rewards


def _load_z_from_pt(pt_path: Path, device: Any) -> Any:
    """Load 1D latent vector ``z`` from an ``anfis_z.py`` checkpoint (``meta['z']``)."""
    import torch

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    meta = ckpt.get("meta", ckpt) if isinstance(ckpt, dict) else {}
    if "z" not in meta or meta["z"] is None:
        raise KeyError(f"Checkpoint {pt_path} does not contain meta['z']")
    z = torch.as_tensor(meta["z"], dtype=torch.float32, device=device)
    if z.ndim != 1:
        raise ValueError(f"Expected 1D z in {pt_path}, got shape {tuple(z.shape)}")
    return z


def _evaluate_pending_latents(
    agent: Any,
    domain: str,
    reward_fns: Mapping[str, Any],
    eval_seeds: Sequence[int],
    eval_batch_size: int,
    pending: Sequence[Tuple[Tuple[str, str, str, str, str], np.ndarray]],
    device: Any,
    csv_path: Path,
    eval_rows: List[Dict[str, Any]],
    completed_keys: set[Tuple[str, str, str, str, str]],
) -> None:
    """Evaluate pending latents on ``eval_seeds`` and flush to ``eval_episodes.csv``."""
    import torch
    from zero_shot_rl.adapt.common import evaluate_zs

    # Group by task so batches share the same reward_fn.
    by_task: Dict[str, List[Tuple[Tuple[str, str, str, str, str], np.ndarray]]] = {}
    for item in pending:
        key = item[0]
        if key in completed_keys:
            continue
        by_task.setdefault(key[3], []).append(item)

    seeds_list = [int(s) for s in eval_seeds]
    batch_sz = max(1, int(eval_batch_size))

    for task, items in by_task.items():
        reward_fn = reward_fns[task]
        for start in range(0, len(items), batch_sz):
            chunk = items[start : start + batch_sz]
            zs = torch.stack(
                [torch.as_tensor(z_np, dtype=torch.float32, device=device) for _, z_np in chunk],
                dim=0,
            )
            rets_batch = evaluate_zs(
                agent,
                zs,
                seeds_list,
                reward_fn,
                domain=domain,
                dynamics=None,
            )
            for (key, _), rets in zip(chunk, rets_batch):
                dom, grp, method, tsk, lid = key
                for s_id, r_val in zip(seeds_list, rets):
                    eval_rows.append(
                        {
                            "domain": dom,
                            "group": grp,
                            "method": method,
                            "task": tsk,
                            "latent_id": lid,
                            "eval_seed": int(s_id),
                            "episode_return": float(r_val),
                        }
                    )
                completed_keys.add(key)
                print(
                    f"[{dom}] {method} | {tsk} | {lid}: "
                    f"mean={float(np.mean(rets)):6.1f} iqm={iqm(rets):6.1f}",
                    flush=True,
                )
            atomic_write_csv(csv_path, EVAL_EPISODE_FIELDS, eval_rows)


def run_eval(args: argparse.Namespace) -> None:
    """Execute Stage A ``--mode eval`` across requested domains."""
    import torch
    from zero_shot_rl.agents.base import load_agent
    from zero_shot_rl.agents.fb.agent import FB
    from zero_shot_rl.latent.anfis import weighted_z
    from zero_shot_rl.latent.bls import bls_infer_z

    repo_root = Path(args.repo_root).resolve() if args.repo_root else default_repo_root()
    requested = [normalize_method_name(m) for m in args.methods or ()]
    methods = set(requested or METHOD_ORDER)
    overrides = parse_manifest_overrides(args.manifest_overrides or (), args.domains, repo_root)
    want_refs = bool(methods & {*OFFLINE_METHODS, SOFT_METHOD})
    out_dir = Path(args.out_dir)
    csv_path = out_dir / "eval_episodes.csv"
    corr_path = out_dir / "implied_rewards_corr.json"
    meta_path = out_dir / "metadata.json"

    bls_path = repo_root / args.bls_config if args.bls_config else None
    bls_overrides = load_bls_config(bls_path) if bls_path else {}
    bls_params = {
        domain: {
            task: {**BLS_DEFAULTS, **bls_overrides.get(domain, {}).get(task, {})}
            for task in DOMAIN_CONFIGS[domain]["tasks"]
        }
        for domain in args.domains
    }
    softfb_path = repo_root / args.softfb_config if args.softfb_config else None
    softfb_ckpts = {domain: Path(DOMAIN_CONFIGS[domain]["softfb_checkpoint"]) for domain in args.domains}
    if softfb_path:
        softfb_ckpts = load_softfb_config(softfb_path, args.domains, repo_root)
    bls_record = None
    if bls_path:
        bls_record = {"path": str(bls_path), "sha256": sha256_file(bls_path), "params": bls_overrides}
    softfb_record = None
    if softfb_path:
        softfb_record = {
            "path": str(softfb_path),
            "sha256": sha256_file(softfb_path),
            "checkpoints": {domain: str(softfb_ckpts[domain]) for domain in args.domains},
        }
    if args.resume and meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        for key, record in (("bls_config", bls_record), ("softfb_config", softfb_record)):
            if (previous.get(key) or {}).get("sha256") != (record or {}).get("sha256"):
                raise ValueError(f"{meta_path}: {key} differs from the run being resumed; use a new --out-dir")

    eval_seeds = [int(args.eval_seeds_start) + i for i in range(int(args.num_eval_seeds))]
    ref_seeds = [int(s) for s in args.ref_seeds]

    online_specs: Dict[str, List[OnlineLatentSpec]] = {}
    for domain in args.domains:
        tasks = resolve_domain_tasks(domain, args.tasks, strict_unknown=(len(args.domains) == 1))
        online_specs[domain] = [
            sp
            for sp in load_online_manifest_specs(
                domain, repo_root=repo_root, manifest_paths=overrides.get(domain), tasks=tasks
            )
            if not requested or sp.method in methods
        ]
        if requested:
            absent = methods - {*OFFLINE_METHODS, SOFT_METHOD} - {sp.method for sp in online_specs[domain]}
            if absent:
                raise ValueError(f"{domain}: no manifest entries for requested methods {sorted(absent)}")
    fallbacks = step0_best_fallbacks([sp for specs in online_specs.values() for sp in specs])
    if fallbacks and not args.allow_step0_best:
        listing = "\n".join(
            f"  {e['domain']} | {e['method']} | {e['task']} | {e['path']} ({e['reason']})" for e in fallbacks
        )
        raise ValueError(
            f"{len(fallbacks)} *_best.pt entries hold the untrained step-0 latent; point the manifest at "
            f"trained checkpoints, or pass --allow-step0-best for a legacy audit:\n{listing}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and csv_path.exists():
        raise FileExistsError(f"Refusing to overwrite {csv_path}; pass --resume to continue")

    device = torch.device(args.device)
    if args.resume:
        eval_rows, completed_keys = _load_existing_eval_rows(csv_path, eval_seeds)
        latents_map = load_latents_bundle(out_dir)
        implied_corr_payload: Dict[str, Any] = (
            json.loads(corr_path.read_text(encoding="utf-8")) if corr_path.exists() else {}
        )
        print(
            f"[resume] Loaded {len(completed_keys)} completed latents ({len(eval_rows)} episode rows)",
            flush=True,
        )
    else:
        eval_rows = []
        completed_keys = set()
        latents_map = {}
        implied_corr_payload = {}

    checkpoint_sha256: Dict[str, str] = {}
    for domain in args.domains:
        ckpt_paths = {"fb_checkpoint": Path(DOMAIN_CONFIGS[domain]["fb_checkpoint"])}
        if SOFT_METHOD in methods:
            ckpt_paths["softfb_checkpoint"] = softfb_ckpts[domain]
        for ckpt_key, ckpt_path in ckpt_paths.items():
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint for {domain} ({ckpt_key}): {ckpt_path}")
            checkpoint_sha256[str(ckpt_path)] = sha256_file(ckpt_path)

    metadata = {
        "git_head": git_head_sha(repo_root),
        "command": " ".join(sys.argv),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch_cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" and torch.cuda.is_available() else None
        ),
        "domains": list(args.domains),
        "tasks": list(args.tasks) if args.tasks is not None else None,
        "methods": requested or None,
        "manifest_overrides": {d: [str(p) for p in ps] for d, ps in overrides.items()},
        "ref_seeds": ref_seeds,
        "implied_ref_seed": int(args.implied_ref_seed),
        "eval_seeds": eval_seeds,
        "eval_batch_size": int(args.eval_batch_size),
        "dataset_transitions": int(args.dataset_transitions),
        "z_inference_steps": int(args.z_inference_steps),
        "discount": float(args.discount),
        "bls_defaults": BLS_DEFAULTS,
        "bls_config": bls_record,
        "softfb_config": softfb_record,
        "checkpoint_sha256": checkpoint_sha256,
        "step0_best_fallbacks": _step0_record(fallbacks),
    }
    atomic_write_text(meta_path, json.dumps(metadata, indent=2) + "\n")

    for domain in args.domains:
        cfg = DOMAIN_CONFIGS[domain]
        tasks = resolve_domain_tasks(
            domain,
            args.tasks,
            strict_unknown=(len(args.domains) == 1),
        )
        task_set = set(tasks)
        dataset_path = Path(cfg["dataset_path"])
        fb_ckpt = Path(cfg["fb_checkpoint"])
        softfb_ckpt = softfb_ckpts[domain]

        print(f"\n=== Domain: {domain} | Loading 100k dataset once from {dataset_path} ===", flush=True)
        physics, actions, rc = _load_domain_dataset_once(
            dataset_path=dataset_path,
            domain=domain,
            tasks=tasks,
            dataset_transitions=int(args.dataset_transitions),
            discount=float(args.discount),
        )
        reward_fns = rc.reward_functions

        # Sample all ref_seed subsets once on CPU (~30-50 MB total) and reuse for FB, BLS, and Soft FB.
        ref_subsets: Dict[int, Tuple[np.ndarray, Dict[str, np.ndarray]]] = {}
        for rseed in ref_seeds if want_refs else []:
            print(f"[{domain}] Sampling 10k reference set for ref_seed={rseed}...", flush=True)
            ref_subsets[rseed] = _sample_reference_subset_from_pool(
                physics=physics,
                actions=actions,
                rc=rc,
                tasks=tasks,
                z_inference_steps=int(args.z_inference_steps),
                ref_seed=rseed,
            )

        print(f"[{domain}] Sampling fixed 10k implied-reward reference set (ref_seed={args.implied_ref_seed})...", flush=True)
        implied_obs_np, _ = _sample_reference_subset_from_pool(
            physics=physics,
            actions=actions,
            rc=rc,
            tasks=tasks,
            z_inference_steps=int(args.z_inference_steps),
            ref_seed=int(args.implied_ref_seed),
        )

        # Free the 100k pool immediately after extracting the 10k subsets.
        del physics, actions
        gc.collect()

        # ---- 1) Frozen FB: Frozen FB (z_r), BLS, and Online Finetuned arms ----
        print(f"[{domain}] Loading Frozen FB checkpoint: {fb_ckpt}", flush=True)
        fb_agent = load_agent(fb_ckpt, device)
        if not isinstance(fb_agent, FB):
            raise ValueError(f"Expected FB checkpoint for {fb_ckpt}, got {type(fb_agent).__name__}")
        fb_agent.eval()

        with torch.no_grad():
            b_ref_fb = (
                fb_agent.FB.backward_representation(
                    torch.as_tensor(implied_obs_np, dtype=torch.float32, device=device)
                )
                .detach()
                .cpu()
                .numpy()
            )

        fb_pending: List[Tuple[Tuple[str, str, str, str, str], np.ndarray]] = []
        for rseed in ref_seeds if methods & set(OFFLINE_METHODS) else []:
            obs_np, rews_np = ref_subsets[rseed]
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            with torch.no_grad():
                b_repr = fb_agent.FB.backward_representation(obs_t).detach()
            lid = f"ref{rseed}"
            for task in tasks:
                rew_t = torch.as_tensor(rews_np[task], dtype=torch.float32, device=device)
                z_r = weighted_z(rew_t, b_repr).detach()
                if "Frozen FB (z_r)" in methods:
                    z_r_np = z_r.cpu().numpy().astype(np.float32)
                    key_zr = (domain, GROUP_PRIMARY_OFFLINE, "Frozen FB (z_r)", task, lid)
                    latents_map[key_zr] = z_r_np
                    fb_pending.append((key_zr, z_r_np))
                if "BLS" not in methods:
                    continue

                bls_res = bls_infer_z(
                    features=b_repr,
                    rewards=rew_t,
                    z_anchor=z_r,
                    trace_every=0,
                    **bls_params[domain][task],
                )
                z_bls_np = bls_res.z.detach().cpu().numpy().astype(np.float32)
                key_bls = (domain, GROUP_PRIMARY_OFFLINE, "BLS", task, lid)
                latents_map[key_bls] = z_bls_np
                fb_pending.append((key_bls, z_bls_np))
            del obs_t, b_repr

        # Online finetuned checkpoints from T6.5 clean manifests
        print(f"[{domain}] Loaded {len(online_specs[domain])} online finetuned latent specs from manifests", flush=True)
        for sp in online_specs[domain]:
            z_pt = _load_z_from_pt(sp.source_path, device=device)
            z_pt_np = z_pt.detach().cpu().numpy().astype(np.float32)
            key_pt = (domain, sp.group, sp.method, sp.task, sp.latent_id)
            latents_map[key_pt] = z_pt_np
            fb_pending.append((key_pt, z_pt_np))

        # Compute implied-reward correlations for all Frozen FB arms on this domain
        fb_grouped: Dict[Tuple[str, str, str, str], List[Tuple[str, np.ndarray]]] = {}
        for (dom, grp, meth, tsk, lid), z_vec in latents_map.items():
            if dom == domain and grp != GROUP_SECONDARY_BACKBONE and tsk in task_set:
                fb_grouped.setdefault((dom, grp, meth, tsk), []).append((lid, z_vec))
        for (dom, grp, meth, tsk), pairs in sorted(fb_grouped.items()):
            pairs_sorted = sorted(pairs, key=lambda x: x[0])
            lids = [p[0] for p in pairs_sorted]
            z_mat = np.stack([p[1] for p in pairs_sorted], axis=0)
            corr_info = implied_reward_correlation(b_ref_fb, z_mat)
            corr_key = f"{dom}|{grp}|{meth}|{tsk}"
            implied_corr_payload[corr_key] = {
                "domain": dom,
                "group": grp,
                "method": meth,
                "task": tsk,
                "latent_ids": lids,
                "mean_offdiag_corr": float(corr_info["mean_offdiag_corr"]),
                "corr_matrix": corr_info["corr_matrix"].tolist(),
            }

        save_latents_bundle(out_dir, latents_map)
        atomic_write_text(corr_path, json.dumps(implied_corr_payload, indent=2) + "\n")

        _evaluate_pending_latents(
            agent=fb_agent,
            domain=domain,
            reward_fns=reward_fns,
            eval_seeds=eval_seeds,
            eval_batch_size=int(args.eval_batch_size),
            pending=fb_pending,
            device=device,
            csv_path=csv_path,
            eval_rows=eval_rows,
            completed_keys=completed_keys,
        )

        del fb_agent, b_ref_fb, fb_pending
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        if SOFT_METHOD not in methods:
            continue

        # ---- 2) Secondary Backbone Reference: Soft FB (z_r) ----
        print(f"[{domain}] Loading Soft FB checkpoint: {softfb_ckpt}", flush=True)
        softfb_agent = load_agent(softfb_ckpt, device)
        if not isinstance(softfb_agent, FB):
            raise ValueError(f"Expected FB/SoftFB checkpoint for {softfb_ckpt}, got {type(softfb_agent).__name__}")
        softfb_agent.eval()

        with torch.no_grad():
            b_ref_softfb = (
                softfb_agent.FB.backward_representation(
                    torch.as_tensor(implied_obs_np, dtype=torch.float32, device=device)
                )
                .detach()
                .cpu()
                .numpy()
            )

        softfb_pending: List[Tuple[Tuple[str, str, str, str, str], np.ndarray]] = []
        for rseed in ref_seeds:
            obs_np, rews_np = ref_subsets[rseed]
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            with torch.no_grad():
                b_repr = softfb_agent.FB.backward_representation(obs_t).detach()
            lid = f"ref{rseed}"
            for task in tasks:
                rew_t = torch.as_tensor(rews_np[task], dtype=torch.float32, device=device)
                z_r_np = weighted_z(rew_t, b_repr).detach().cpu().numpy().astype(np.float32)
                key_sfb = (domain, GROUP_SECONDARY_BACKBONE, "Soft FB (z_r)", task, lid)
                latents_map[key_sfb] = z_r_np
                softfb_pending.append((key_sfb, z_r_np))
            del obs_t, b_repr

        for task in tasks:
            pairs_sorted = sorted(
                [
                    (lid, latents_map[(domain, GROUP_SECONDARY_BACKBONE, "Soft FB (z_r)", task, lid)])
                    for rseed in ref_seeds
                    for lid in (f"ref{rseed}",)
                ],
                key=lambda x: x[0],
            )
            lids = [p[0] for p in pairs_sorted]
            z_mat = np.stack([p[1] for p in pairs_sorted], axis=0)
            corr_info = implied_reward_correlation(b_ref_softfb, z_mat)
            corr_key = f"{domain}|{GROUP_SECONDARY_BACKBONE}|Soft FB (z_r)|{task}"
            implied_corr_payload[corr_key] = {
                "domain": domain,
                "group": GROUP_SECONDARY_BACKBONE,
                "method": "Soft FB (z_r)",
                "task": task,
                "latent_ids": lids,
                "mean_offdiag_corr": float(corr_info["mean_offdiag_corr"]),
                "corr_matrix": corr_info["corr_matrix"].tolist(),
            }

        save_latents_bundle(out_dir, latents_map)
        atomic_write_text(corr_path, json.dumps(implied_corr_payload, indent=2) + "\n")

        _evaluate_pending_latents(
            agent=softfb_agent,
            domain=domain,
            reward_fns=reward_fns,
            eval_seeds=eval_seeds,
            eval_batch_size=int(args.eval_batch_size),
            pending=softfb_pending,
            device=device,
            csv_path=csv_path,
            eval_rows=eval_rows,
            completed_keys=completed_keys,
        )

        del softfb_agent, b_ref_softfb, softfb_pending, ref_subsets, implied_obs_np
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    print(f"\nCompleted Stage A eval. Outputs saved to {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# --mode analyze implementation (Pure CPU / NumPy / SciPy / Matplotlib)
# ---------------------------------------------------------------------------


def _fmt(val: float, digits: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def _build_report_markdown(
    per_task_rows: Sequence[Mapping[str, Any]],
    domain_rows: Sequence[Mapping[str, Any]],
    gate_threshold: float,
) -> str:
    """Build markdown tables separating Primary Offline, Primary Online, and Secondary Backbone."""
    lines: List[str] = [
        "# Stage A Latent-z Stability Summary Tables",
        "",
        "> Note: `Secondary (Backbone Reference)` (`Soft FB (z_r)`) changes the pretrained backbone "
        "and is reported separately from Frozen-FB test-time inference (`BLS`, `Frozen FB (z_r)`) "
        "and online finetuning arms.",
        "",
        "## 1. Domain-Level Summary (Mean Across Tasks)",
        "",
    ]

    domains_present = list(dict.fromkeys(r["domain"] for r in domain_rows))
    for dom in domains_present:
        lines.append(f"### Domain: `{dom}`")
        lines.append("")
        lines.append(
            "| Group | Method | Mean | IQM | CVaR-20% | Min-z | IQR | "
            "$\\hat{\\sigma}_z$ | $\\hat{\\sigma}_e$ | `std_z_mean` | ICC | CV | "
            "$\\overline{\\cos}$ | Ang. Std (°) | Implied $r$ Corr |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        dom_subset = [r for r in domain_rows if r["domain"] == dom]
        for grp in (GROUP_PRIMARY_OFFLINE, GROUP_PRIMARY_ONLINE, GROUP_SECONDARY_BACKBONE):
            grp_rows = [r for r in dom_subset if r["group"] == grp]
            for r in grp_rows:
                lines.append(
                    f"| {GROUP_DISPLAY_NAMES.get(grp, grp)} | {r['method']} | "
                    f"{_fmt(r['mean'], 1)} | {_fmt(r['iqm'], 1)} | {_fmt(r['cvar_20'], 1)} | "
                    f"{_fmt(r['min_z'], 1)} | {_fmt(r['iqr'], 1)} | "
                    f"{_fmt(r['sigma_z'], 1)} | {_fmt(r['sigma_e'], 1)} | {_fmt(r['std_z_mean'], 1)} | "
                    f"{_fmt(r['icc'], 3)} | {_fmt(r['cv'], 3)} | "
                    f"{_fmt(r['mean_pairwise_cos'], 3)} | {_fmt(r['angular_std_deg'], 1)} | "
                    f"{_fmt(r['mean_implied_reward_corr'], 3)} |"
                )
        lines.append("")

    # Stage A -> Stage B Gate Table
    lines.append(f"## 2. Stage A -> Stage B Gate (`Frozen FB (z_r)` on `walker` clean, threshold $\\hat{{\\sigma}}_z > {gate_threshold:.1f}$)")
    lines.append("")
    walker_zr = [
        r
        for r in per_task_rows
        if r["domain"] == "walker" and r["method"] == "Frozen FB (z_r)"
    ]
    if walker_zr:
        lines.append("| Task | Mean Return | $\\hat{\\sigma}_z$ | $\\hat{\\sigma}_e$ | ICC | Threshold | Exceeds Gate? |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for r in walker_zr:
            exceeds = bool(r["sigma_z"] > gate_threshold)
            lines.append(
                f"| `{r['task']}` | {_fmt(r['mean'], 1)} | {_fmt(r['sigma_z'], 2)} | "
                f"{_fmt(r['sigma_e'], 2)} | {_fmt(r['icc'], 3)} | {gate_threshold:.1f} | "
                f"{'YES' if exceeds else 'NO'} |"
            )
        mean_sz = float(np.mean([r["sigma_z"] for r in walker_zr]))
        max_sz = float(np.max([r["sigma_z"] for r in walker_zr]))
        lines.append("")
        lines.append(
            f"- Walker `Frozen FB (z_r)` mean $\\hat{{\\sigma}}_z = {mean_sz:.2f}$, "
            f"max $\\hat{{\\sigma}}_z = {max_sz:.2f}$ "
            f"(any task > {gate_threshold:.1f}: **{'TRIGGERED' if max_sz > gate_threshold else 'NOT TRIGGERED'}**; "
            f"domain mean > {gate_threshold:.1f}: **{'TRIGGERED' if mean_sz > gate_threshold else 'NOT TRIGGERED'}**)."
        )
    else:
        lines.append("_No `walker` / `Frozen FB (z_r)` rows present in input._")
    lines.append("")

    # Per-task full table
    lines.append("## 3. Per-Task Stability Breakdown")
    lines.append("")
    lines.append(
        "| Domain | Group | Method | Task | Mean | IQM | CVaR-20% | Min-z | "
        "$\\hat{\\sigma}_z$ | $\\hat{\\sigma}_e$ | ICC | $\\overline{\\cos}$ | Implied $r$ Corr |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in per_task_rows:
        lines.append(
            f"| `{r['domain']}` | {r['group']} | {r['method']} | `{r['task']}` | "
            f"{_fmt(r['mean'], 1)} | {_fmt(r['iqm'], 1)} | {_fmt(r['cvar_20'], 1)} | "
            f"{_fmt(r['min_z'], 1)} | {_fmt(r['sigma_z'], 1)} | {_fmt(r['sigma_e'], 1)} | "
            f"{_fmt(r['icc'], 3)} | {_fmt(r['mean_pairwise_cos'], 3)} | "
            f"{_fmt(r['mean_implied_reward_corr'], 3)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _plot_variance_decomposition(
    domain_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Plot domain-averaged between-z std (sigma_z) vs within-z std (sigma_e) per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domains = list(dict.fromkeys(r["domain"] for r in domain_rows))
    n_dom = max(1, len(domains))
    fig, axes = plt.subplots(1, n_dom, figsize=(5.5 * n_dom, 4.6), sharey=False, squeeze=False)

    for idx, dom in enumerate(domains):
        ax = axes[0, idx]
        sub = [r for r in domain_rows if r["domain"] == dom]
        sub = sorted(
            sub,
            key=lambda r: (
                0 if r["group"] == GROUP_PRIMARY_OFFLINE else (1 if r["group"] == GROUP_PRIMARY_ONLINE else 2),
                method_sort_key(r["method"]),
            ),
        )
        labels = [r["method"] for r in sub]
        sigma_z = [float(r["sigma_z"]) for r in sub]
        sigma_e = [float(r["sigma_e"]) for r in sub]
        x = np.arange(len(labels))
        width = 0.38

        ax.bar(
            x - width / 2,
            sigma_z,
            width,
            label=r"Across different $z$ — method/seed variance ($\hat{\sigma}_z$)",
            color="#2b6cb0",
        )
        ax.bar(
            x + width / 2,
            sigma_e,
            width,
            label=r"Within same $z$ — rollout noise across env seeds ($\hat{\sigma}_e$)",
            color="#ed8936",
        )

        # Separate Secondary (Backbone Reference) visually if present.
        sec_indices = [i for i, r in enumerate(sub) if r["group"] == GROUP_SECONDARY_BACKBONE]
        if sec_indices and sec_indices[0] > 0:
            ax.axvline(sec_indices[0] - 0.5, color="#4a5568", linestyle="--", linewidth=1.1)

        ax.set_title(f"{dom}", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.5)
        ax.set_ylabel("Return Std (Domain Mean)" if idx == 0 else "")
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Stage A Variance Decomposition: Between-z vs. Within-z Return Std", fontsize=12, y=0.99)
    if handles:
        fig.legend(
            handles,
            legend_labels,
            loc="upper center",
            ncol=2,
            frameon=True,
            fontsize=9.0,
            bbox_to_anchor=(0.5, 0.94),
        )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_per_z_return_spread(
    per_z_means_by_cell: Mapping[Tuple[str, str, str, str], np.ndarray],
    out_path: Path,
) -> None:
    """Plot per-z mean return spread across all (domain, task) panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domains = list(dict.fromkeys(k[0] for k in per_z_means_by_cell))
    tasks_by_dom: Dict[str, List[str]] = {}
    for dom in domains:
        cfg_tasks = list(DOMAIN_CONFIGS[dom]["tasks"]) if dom in DOMAIN_CONFIGS else []
        present = list(dict.fromkeys(k[3] for k in per_z_means_by_cell if k[0] == dom))
        ordered = [t for t in cfg_tasks if t in present] + [t for t in present if t not in cfg_tasks]
        tasks_by_dom[dom] = ordered

    n_rows = max(1, len(domains))
    n_cols = max(1, max(len(v) for v in tasks_by_dom.values()))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols, 3.6 * n_rows),
        squeeze=False,
    )

    group_colors = {
        GROUP_PRIMARY_OFFLINE: "#2b6cb0",
        GROUP_PRIMARY_ONLINE: "#2f855a",
        GROUP_SECONDARY_BACKBONE: "#805ad5",
    }

    for r_idx, dom in enumerate(domains):
        tasks = tasks_by_dom[dom]
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(tasks):
                ax.axis("off")
                continue
            task = tasks[c_idx]
            cells = [
                (grp, meth, vals)
                for (d, grp, meth, t), vals in per_z_means_by_cell.items()
                if d == dom and t == task
            ]
            cells.sort(
                key=lambda x: (
                    0 if x[0] == GROUP_PRIMARY_OFFLINE else (1 if x[0] == GROUP_PRIMARY_ONLINE else 2),
                    method_sort_key(x[1]),
                )
            )
            labels = [c[1] for c in cells]
            data_list = [c[2] for c in cells]
            positions = np.arange(len(cells))

            bp = ax.boxplot(
                data_list,
                positions=positions,
                widths=0.5,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#1a202c", "linewidth": 1.3},
            )
            for patch, (grp, _, _) in zip(bp["boxes"], cells):
                patch.set_facecolor(group_colors.get(grp, "#718096"))
                patch.set_alpha(0.35)

            rng = np.random.default_rng(0)
            for pos, (grp, _, vals) in zip(positions, cells):
                jitter = rng.uniform(-0.14, 0.14, size=len(vals))
                ax.scatter(
                    np.full(len(vals), pos) + jitter,
                    vals,
                    s=16,
                    color=group_colors.get(grp, "#718096"),
                    alpha=0.85,
                    zorder=3,
                )

            sec_indices = [i for i, c in enumerate(cells) if c[0] == GROUP_SECONDARY_BACKBONE]
            if sec_indices and sec_indices[0] > 0:
                ax.axvline(sec_indices[0] - 0.5, color="#4a5568", linestyle="--", linewidth=1.0)

            ax.set_title(f"{dom} / {task}", fontsize=10, fontweight="bold")
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.8)
            if c_idx == 0:
                ax.set_ylabel("Per-z Mean Return")
            ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("Stage A Per-Latent Return Spread Across 10 Latents per Method", fontsize=12, y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_analyze(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute Stage A ``--mode analyze`` on pure CPU/NumPy/SciPy/Matplotlib."""
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir is not None else (in_dir / "summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = in_dir / "eval_episodes.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing evaluation CSV: {csv_path}")

    # Group episode returns by (domain, group, method, task) -> latent_id -> eval_seed -> return
    cell_episodes: Dict[Tuple[str, str, str, str], Dict[str, Dict[int, float]]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cell_key = (
                str(row["domain"]),
                str(row["group"]),
                str(row["method"]),
                str(row["task"]),
            )
            lid = str(row["latent_id"])
            seed = int(row["eval_seed"])
            ret = float(row["episode_return"])
            cell_episodes.setdefault(cell_key, {}).setdefault(lid, {})[seed] = ret

    latents_map = load_latents_bundle(in_dir)
    corr_path = in_dir / "implied_rewards_corr.json"
    implied_corr_data: Dict[str, Any] = (
        json.loads(corr_path.read_text(encoding="utf-8")) if corr_path.exists() else {}
    )

    group_rank = {
        GROUP_PRIMARY_OFFLINE: 0,
        GROUP_PRIMARY_ONLINE: 1,
        GROUP_SECONDARY_BACKBONE: 2,
    }
    domain_rank = {d: i for i, d in enumerate(DOMAIN_CONFIGS)}

    def _cell_sort_key(k: Tuple[str, str, str, str]) -> Tuple[int, str, int, Tuple[int, str], int, str]:
        dom, grp, meth, tsk = k
        tasks_tuple = DOMAIN_CONFIGS[dom]["tasks"] if dom in DOMAIN_CONFIGS else ()
        t_idx = tasks_tuple.index(tsk) if tsk in tasks_tuple else len(tasks_tuple)
        return (
            domain_rank.get(dom, len(domain_rank)),
            dom,
            group_rank.get(grp, 99),
            method_sort_key(meth),
            t_idx,
            tsk,
        )

    per_task_rows: List[Dict[str, Any]] = []
    per_z_means_by_cell: Dict[Tuple[str, str, str, str], np.ndarray] = {}

    for cell_key in sorted(cell_episodes.keys(), key=_cell_sort_key):
        dom, grp, meth, tsk = cell_key
        by_lid = cell_episodes[cell_key]
        lids = sorted(by_lid.keys())
        common_seeds = sorted(set.intersection(*(set(by_lid[lid].keys()) for lid in lids)))
        if not common_seeds:
            raise ValueError(f"No common eval seeds across latents for {cell_key}")
        mat = np.asarray(
            [[by_lid[lid][s] for s in common_seeds] for lid in lids],
            dtype=np.float64,
        )
        anova = anova_variance_decomposition(mat)
        per_z_means = np.mean(mat, axis=1)
        per_z_means_by_cell[cell_key] = per_z_means
        tail = tail_robustness_metrics(per_z_means)

        # Latent geometry
        z_vecs = [latents_map[(dom, grp, meth, tsk, lid)] for lid in lids if (dom, grp, meth, tsk, lid) in latents_map]
        if len(z_vecs) == len(lids) and len(z_vecs) > 0:
            geom = latent_geometry_metrics(np.stack(z_vecs, axis=0))
        else:
            geom = {
                "mean_pairwise_cos": float("nan"),
                "angular_std_rad": float("nan"),
                "angular_std_deg": float("nan"),
            }

        corr_key = f"{dom}|{grp}|{meth}|{tsk}"
        if corr_key in implied_corr_data:
            mean_imp_corr = float(implied_corr_data[corr_key]["mean_offdiag_corr"])
        else:
            mean_imp_corr = float("nan")

        per_task_rows.append(
            {
                "domain": dom,
                "group": grp,
                "method": meth,
                "task": tsk,
                "n_latents": int(mat.shape[0]),
                "n_eval_seeds": int(mat.shape[1]),
                "mean": anova["mean"],
                "iqm": tail["iqm"],
                "median": tail["median"],
                "iqr": tail["iqr"],
                "min_z": tail["min_z"],
                "cvar_20": tail["cvar_20"],
                "sigma_z": anova["sigma_z"],
                "sigma_e": anova["sigma_e"],
                "sigma_z2": anova["sigma_z2"],
                "sigma_e2": anova["sigma_e2"],
                "std_z_mean": anova["std_z_mean"],
                "icc": anova["icc"],
                "cv": anova["cv"],
                "mean_pairwise_cos": geom["mean_pairwise_cos"],
                "angular_std_rad": geom["angular_std_rad"],
                "angular_std_deg": geom["angular_std_deg"],
                "mean_implied_reward_corr": mean_imp_corr,
            }
        )

    # Domain-level summaries (mean across tasks per (domain, group, method))
    by_dom_method: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for row in per_task_rows:
        by_dom_method.setdefault((row["domain"], row["group"], row["method"]), []).append(row)

    def _nanmean(vals: Sequence[float]) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return float(np.mean(finite)) if finite.size > 0 else float("nan")

    domain_rows: List[Dict[str, Any]] = []
    for key in sorted(
        by_dom_method.keys(),
        key=lambda k: (
            domain_rank.get(k[0], len(domain_rank)),
            k[0],
            group_rank.get(k[1], 99),
            method_sort_key(k[2]),
        ),
    ):
        dom, grp, meth = key
        rows = by_dom_method[key]
        domain_rows.append(
            {
                "domain": dom,
                "group": grp,
                "method": meth,
                "n_tasks": len(rows),
                "mean": _nanmean([r["mean"] for r in rows]),
                "iqm": _nanmean([r["iqm"] for r in rows]),
                "median": _nanmean([r["median"] for r in rows]),
                "iqr": _nanmean([r["iqr"] for r in rows]),
                "min_z": _nanmean([r["min_z"] for r in rows]),
                "cvar_20": _nanmean([r["cvar_20"] for r in rows]),
                "sigma_z": _nanmean([r["sigma_z"] for r in rows]),
                "sigma_e": _nanmean([r["sigma_e"] for r in rows]),
                "std_z_mean": _nanmean([r["std_z_mean"] for r in rows]),
                "icc": _nanmean([r["icc"] for r in rows]),
                "cv": _nanmean([r["cv"] for r in rows]),
                "mean_pairwise_cos": _nanmean([r["mean_pairwise_cos"] for r in rows]),
                "angular_std_rad": _nanmean([r["angular_std_rad"] for r in rows]),
                "angular_std_deg": _nanmean([r["angular_std_deg"] for r in rows]),
                "mean_implied_reward_corr": _nanmean([r["mean_implied_reward_corr"] for r in rows]),
            }
        )

    per_task_csv = out_dir / "stability_per_task.csv"
    domain_csv = out_dir / "stability_domain_summary.csv"
    report_md = out_dir / "stability_report_tables.md"
    fig_var = out_dir / "variance_decomposition.png"
    fig_spread = out_dir / "per_z_return_spread.png"

    atomic_write_csv(per_task_csv, PER_TASK_FIELDS, per_task_rows)
    atomic_write_csv(domain_csv, DOMAIN_SUMMARY_FIELDS, domain_rows)
    md_text = _build_report_markdown(
        per_task_rows=per_task_rows,
        domain_rows=domain_rows,
        gate_threshold=float(args.gate_threshold),
    )
    atomic_write_text(report_md, md_text)
    _plot_variance_decomposition(domain_rows, fig_var)
    _plot_per_z_return_spread(per_z_means_by_cell, fig_spread)

    print(
        f"Wrote {per_task_csv}, {domain_csv}, {report_md}, {fig_var}, and {fig_spread}",
        flush=True,
    )
    return {
        "per_task_rows": per_task_rows,
        "domain_rows": domain_rows,
        "out_dir": out_dir,
    }


def run_merge(args: argparse.Namespace) -> Dict[str, Any]:
    """Merge multiple Stage A shard directories into a single unified output directory."""
    if not args.in_dirs:
        raise ValueError("--in-dirs is required for --mode merge")
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --mode merge")

    in_dirs = [Path(d) for d in args.in_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dedup_rows: Dict[Tuple[str, str, str, str, str, int], Dict[str, Any]] = {}
    merged_latents: Dict[Tuple[str, str, str, str, str], np.ndarray] = {}
    merged_corr: Dict[str, Any] = {}
    shard_metas: List[Dict[str, Any]] = []

    for shard_dir in in_dirs:
        if not shard_dir.exists():
            raise FileNotFoundError(f"Shard directory does not exist: {shard_dir}")

        shard_csv = shard_dir / "eval_episodes.csv"
        if not shard_csv.exists():
            raise FileNotFoundError(f"Missing eval_episodes.csv in shard: {shard_dir}")
        with open(shard_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (
                    str(row["domain"]),
                    str(row["group"]),
                    str(row["method"]),
                    str(row["task"]),
                    str(row["latent_id"]),
                    int(row["eval_seed"]),
                )
                dedup_rows[key] = {
                    "domain": key[0],
                    "group": key[1],
                    "method": key[2],
                    "task": key[3],
                    "latent_id": key[4],
                    "eval_seed": key[5],
                    "episode_return": float(row["episode_return"]),
                }

        merged_latents.update(load_latents_bundle(shard_dir))

        shard_corr = shard_dir / "implied_rewards_corr.json"
        if shard_corr.exists():
            merged_corr.update(json.loads(shard_corr.read_text(encoding="utf-8")))

        shard_meta_path = shard_dir / "metadata.json"
        if shard_meta_path.exists():
            shard_meta = json.loads(shard_meta_path.read_text(encoding="utf-8"))
        else:
            shard_meta = {}
        shard_metas.append({"shard_dir": str(shard_dir), "metadata": shard_meta})

    ordered_rows = [
        dedup_rows[k]
        for k in sorted(
            dedup_rows.keys(),
            key=lambda k: (k[0], k[1], method_sort_key(k[2]), k[3], k[4], k[5]),
        )
    ]

    atomic_write_csv(out_dir / "eval_episodes.csv", EVAL_EPISODE_FIELDS, ordered_rows)
    save_latents_bundle(out_dir, merged_latents)
    atomic_write_text(
        out_dir / "implied_rewards_corr.json",
        json.dumps(merged_corr, indent=2) + "\n",
    )

    shard_step0 = [_step0_entries(s["metadata"]) for s in shard_metas]
    merged_meta = {
        "merged_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "in_dirs": [str(d) for d in in_dirs],
        "n_episode_rows": len(ordered_rows),
        "n_latents": len(merged_latents),
        "n_implied_corr_entries": len(merged_corr),
        "shards": shard_metas,
        "step0_best_fallbacks": _step0_record(
            [e for entries, _ in shard_step0 for e in entries], all(complete for _, complete in shard_step0)
        ),
    }
    atomic_write_text(out_dir / "metadata.json", json.dumps(merged_meta, indent=2) + "\n")

    print(
        f"Merged {len(in_dirs)} shards -> {out_dir} "
        f"({len(ordered_rows)} episode rows, {len(merged_latents)} latents, "
        f"{len(merged_corr)} implied-reward entries)",
        flush=True,
    )
    return {
        "out_dir": out_dir,
        "n_episode_rows": len(ordered_rows),
        "n_latents": len(merged_latents),
        "n_implied_corr_entries": len(merged_corr),
    }


def _read_eval_dir(
    directory: Path,
) -> Tuple[Dict[Tuple[str, ...], Dict[str, str]], Dict[Tuple[str, str, str, str, str], np.ndarray], Dict[str, Any]]:
    """Rows keyed by ``(domain, method, group, task, latent_id, eval_seed)`` (CSV text kept), latents and corr entries."""
    for name in ("eval_episodes.csv", "latents.npz", "latents_index.json", "implied_rewards_corr.json"):
        if not (directory / name).exists():
            raise FileNotFoundError(f"Missing {name} in {directory}")
    rows: Dict[Tuple[str, ...], Dict[str, str]] = {}
    with open(directory / "eval_episodes.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in ("domain", "method", "group", "task", "latent_id", "eval_seed"))
            if key in rows:
                raise ValueError(f"{directory}: duplicate episode row {key}")
            rows[key] = row
    corr = json.loads((directory / "implied_rewards_corr.json").read_text(encoding="utf-8"))
    return rows, load_latents_bundle(directory), corr


def run_replace(args: argparse.Namespace) -> Dict[str, Any]:
    """Splice the ``(domain, method)`` entries of ``--override-dir`` into a copy of ``--base-dir``.

    The override must cover exactly the episode, latent and implied-correlation keys the base holds for
    every ``(domain, method)`` it contains, so a partial or mismatched shard is refused.
    """
    if args.base_dir is None or args.override_dir is None or args.out_dir is None:
        raise ValueError("--mode replace needs --base-dir, --override-dir and --out-dir")
    base_dir, override_dir, out_dir = Path(args.base_dir), Path(args.override_dir), Path(args.out_dir)
    if (out_dir / "eval_episodes.csv").exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir / 'eval_episodes.csv'}")

    base_rows, base_latents, base_corr = _read_eval_dir(base_dir)
    new_rows, new_latents, new_corr = _read_eval_dir(override_dir)
    targets = sorted({(k[0], k[1]) for k in new_rows})
    if not targets:
        raise ValueError(f"{override_dir}: eval_episodes.csv has no rows")

    for domain, method in targets:
        checks = (
            ("episode rows", {k for k in base_rows if k[:2] == (domain, method)},
             {k for k in new_rows if k[:2] == (domain, method)}),
            ("latents", {k for k in base_latents if (k[0], k[2]) == (domain, method)},
             {k for k in new_latents if (k[0], k[2]) == (domain, method)}),
            ("implied correlations",
             {k for k, v in base_corr.items() if (v["domain"], v["method"]) == (domain, method)},
             {k for k, v in new_corr.items() if (v["domain"], v["method"]) == (domain, method)}),
        )
        for what, old, new in checks:
            if old != new:
                raise ValueError(
                    f"{domain}/{method}: override {what} differ from base "
                    f"({len(new)} vs {len(old)}; {len(old - new)} missing, {len(new - old)} extra)"
                )

    merged_rows = {**base_rows, **new_rows}
    ordered_rows = [
        merged_rows[k]
        for k in sorted(merged_rows, key=lambda k: (k[0], k[2], method_sort_key(k[1]), k[3], k[4], int(k[5])))
    ]
    merged_latents = {**base_latents, **{k: v for k, v in new_latents.items() if (k[0], k[2]) in targets}}
    merged_corr = {**base_corr, **{k: v for k, v in new_corr.items() if (v["domain"], v["method"]) in targets}}

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(out_dir / "eval_episodes.csv", EVAL_EPISODE_FIELDS, ordered_rows)
    save_latents_bundle(out_dir, merged_latents)
    atomic_write_text(out_dir / "implied_rewards_corr.json", json.dumps(merged_corr, indent=2) + "\n")

    replaced: Dict[str, List[str]] = {}
    for domain, method in targets:
        replaced.setdefault(method, []).append(domain)
    base_meta_path, override_meta_path = base_dir / "metadata.json", override_dir / "metadata.json"
    base_meta, override_meta = (
        json.loads(p.read_text(encoding="utf-8")) if p.exists() else {} for p in (base_meta_path, override_meta_path)
    )
    base_step0, base_complete = _step0_entries(base_meta)
    override_step0, override_complete = _step0_entries(override_meta)
    kept_step0 = [e for e in base_step0 if e["domain"] not in replaced.get(e["method"], ())]
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head_sha(default_repo_root()),
        "command": " ".join(sys.argv),
        "base_dir": str(base_dir.resolve()),
        "override_dir": str(override_dir.resolve()),
        "replaced": replaced,
        "override_metadata": override_meta,
        "step0_best_fallbacks": _step0_record(kept_step0 + override_step0, base_complete and override_complete),
        "n_episode_rows": len(ordered_rows),
        "n_latents": len(merged_latents),
        "n_implied_corr_entries": len(merged_corr),
    }
    atomic_write_text(out_dir / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    print(
        f"Replaced {replaced} -> {out_dir} ({len(ordered_rows)} episode rows, "
        f"{len(merged_latents)} latents, {len(merged_corr)} implied-reward entries)",
        flush=True,
    )
    return metadata


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage A eval, merge, replace and analyze modes."""
    parser = argparse.ArgumentParser(
        description="Stage A latent-z stability evaluation and analysis"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=("eval", "merge", "replace", "analyze"),
        help="Run GPU evaluation ('eval'), shard merge ('merge'), method splice ('replace'), or CPU analysis ('analyze')",
    )
    # Eval arguments
    parser.add_argument(
        "--domains",
        type=str,
        nargs="+",
        default=["walker", "quadruped", "point_mass_maze"],
        choices=tuple(DOMAIN_CONFIGS.keys()),
        help="Domains to evaluate in --mode eval",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of task names to evaluate in --mode eval (default: all tasks for domain)",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=None,
        help="Only evaluate these methods in --mode eval, including custom manifest labels "
        "(default: the built-in methods plus every manifest method)",
    )
    parser.add_argument(
        "--manifest-overrides",
        type=str,
        nargs="+",
        default=None,
        metavar="DOMAIN=PATH",
        help="In --mode eval, read these manifests for DOMAIN instead of its defaults (repeat DOMAIN for several)",
    )
    parser.add_argument(
        "--allow-step0-best",
        action="store_true",
        help="Legacy audits only: evaluate *_best.pt entries that hold the untrained step-0 latent",
    )
    parser.add_argument(
        "--bls-config",
        type=Path,
        default=None,
        help="JSON of per-task BLS target_cos/lr/top_frac/steps (default: BLS_DEFAULTS)",
    )
    parser.add_argument(
        "--softfb-config",
        type=Path,
        default=None,
        help="JSON of {domain: Soft FB checkpoint} (default: DOMAIN_CONFIGS)",
    )
    parser.add_argument(
        "--ref-seeds",
        type=int,
        nargs="+",
        default=list(range(10)),
        help="Independent 10k reference-set seeds for Frozen FB (z_r), BLS, and Soft FB (z_r)",
    )
    parser.add_argument(
        "--implied-ref-seed",
        type=int,
        default=42,
        help="Fixed 10k reference-set seed for implied-reward correlation",
    )
    parser.add_argument("--eval-seeds-start", type=int, default=25)
    parser.add_argument("--num-eval-seeds", type=int, default=20)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
        help="Latents evaluated per evaluate_zs call (1 = strict M=1 matching T6.5 test_eval.py)",
    )
    parser.add_argument("--dataset-transitions", type=int, default=100000)
    parser.add_argument("--z-inference-steps", type=int, default=10000)
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory (default: artifacts/latent-z-stability/stage_a for eval; "
            "<in-dir>/summary for analyze)"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-evaluated (domain, group, method, task, latent_id) rows in eval_episodes.csv",
    )
    parser.add_argument("--repo-root", type=Path, default=None)

    # Merge arguments
    parser.add_argument(
        "--in-dirs",
        type=Path,
        nargs="+",
        default=None,
        help="Input shard directories to merge (required for --mode merge)",
    )
    parser.add_argument("--base-dir", type=Path, default=None, help="Merged directory to copy (--mode replace)")
    parser.add_argument("--override-dir", type=Path, default=None, help="Eval shard to splice in (--mode replace)")

    # Analyze arguments
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=Path("artifacts/latent-z-stability/stage_a"),
        help="Input directory from --mode eval (used by --mode analyze)",
    )
    parser.add_argument(
        "--gate-threshold",
        type=float,
        default=30.0,
        help="Stage A -> Stage B gate threshold on walker Frozen FB (z_r) sigma_z",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "eval":
        if args.out_dir is None:
            args.out_dir = Path("artifacts/latent-z-stability/stage_a")
        run_eval(args)
    elif args.mode == "merge":
        run_merge(args)
    elif args.mode == "replace":
        run_replace(args)
    elif args.mode == "analyze":
        run_analyze(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode!r}")


if __name__ == "__main__":
    main()
