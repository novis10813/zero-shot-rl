"""Task 1.3: mid-episode editing of the rule or channel dictionary on every ANFIS seed (inference only).

    MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_p1.run_editing --domain walker --device cuda:0
    uv run python -m zero_shot_rl.analysis.anfis_p1.run_editing --domain walker --dry-run

One JSON file per (task, ft_seed) under <out>/<domain>/cells; existing cells are skipped. Summaries are written once
every task and seed has a cell. point_mass_maze needs a staged reference set (--reference-set): an .npz with
``sensors`` and either ``backward`` or ``obs`` (the observations the sensors were read from).
point_mass_maze_2d derives its default reference set from that one on first use, also under --dry-run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_p1 import config as C
from zero_shot_rl.analysis.anfis_p1.common import (
    csv_text,
    git_state,
    load_fb,
    load_rule_model,
    markdown_table,
    publish_json,
    publish_text,
)
from zero_shot_rl.analysis.anfis_safety_v2 import config as V2
from zero_shot_rl.analysis.anfis_safety_v2.decomposition import (
    normalize_latent,
    rule_dictionary,
    rule_rewards,
    sensor_channel_dictionary,
    switch_latent,
)
from zero_shot_rl.analysis.anfis_semantic_viz.states import backward_of
from zero_shot_rl.envs.dmc_tasks.point_mass_maze import TASKS as MAZE_TARGETS
from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from zero_shot_rl.envs.sensors import extract_sensors
from zero_shot_rl.inference.loop import make_envs, rollout
from zero_shot_rl.latent.anfis import ANFIS, weighted_z
from zero_shot_rl.provenance import no_clobber, sha256


@dataclass(frozen=True)
class Protocol:
    env_seeds: Tuple[int, ...] = V2.ENV_SEEDS_1A
    steps: int = V2.STEPS_1A
    switch: int = V2.SWITCH_STEP
    before: Tuple[int, int] = V2.BEFORE_WINDOW
    after: Tuple[int, int] = V2.AFTER_WINDOW
    draws: int = V2.N_JITTER_DRAWS
    jitter: float = V2.JITTER
    jitter_seed: int = V2.JITTER_SEED


@dataclass
class Edits:
    """Unnormalized latents of one checkpoint. ``variants[arm]`` holds one latent, or one per random subset."""

    u_full: torch.Tensor
    variants: Dict[str, List[torch.Tensor]]
    selected: List[int]
    subsets: List[List[int]]
    n_active: int
    used_fallback: bool
    recon_error: float


def load_reference(path: Path, domain: C.Domain, agent=None) -> Tuple[torch.Tensor, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(f"staged reference set for {domain.name} not found: {path}")
    ref = np.load(path)
    sensors = np.asarray(ref["sensors"], dtype=np.float32)
    if sensors.shape[1] != len(domain.sensors):
        raise ValueError(f"{path}: sensors have {sensors.shape[1]} columns, expected {domain.sensor_names}")
    if "backward" in ref.files:
        backward = np.asarray(ref["backward"], dtype=np.float32)
    elif "obs" in ref.files:
        backward = backward_of(agent, np.asarray(ref["obs"], dtype=np.float32))
    else:
        raise ValueError(f"{path}: needs 'backward' or 'obs'")
    return torch.as_tensor(sensors), torch.as_tensor(backward)


def default_reference(domain: C.Domain) -> Path:
    """``domain.default_reference``; a domain with ``env_name`` first publishes it, once, as the matching sensor
    columns of that domain's reference set."""
    path = domain.default_reference
    if domain.env_name and not path.exists():
        parent = C.DOMAINS[domain.env_name]
        columns = [parent.sensor_names.index(n) for n in domain.sensor_names]
        ref = np.load(parent.default_reference)
        path.parent.mkdir(parents=True, exist_ok=True)
        with no_clobber(path) as temporary:
            np.savez(temporary, **{**{k: ref[k] for k in ref.files}, "sensors": ref["sensors"][:, columns]})
    return path


def predicate_mask(
    x_bar: torch.Tensor, active: torch.Tensor, domain: C.Domain, conditions: Sequence[C.Condition]
) -> torch.Tensor:
    mask = active.clone()
    for c in conditions:
        column = x_bar[:, domain.sensor_names.index(c.sensor)]
        mask &= column > c.threshold if c.op == ">" else column < c.threshold
    return mask


def random_subsets(active: Sequence[int], size: int, ft_seed: int, n: int = C.N_RANDOM_SUBSETS) -> List[List[int]]:
    """``n`` draws of ``size`` distinct active rules from one generator seeded with 2000 + ft_seed."""
    gen = torch.Generator().manual_seed(C.RANDOM_SEED_BASE + ft_seed)
    pool = list(active)
    return [sorted(pool[i] for i in torch.randperm(len(pool), generator=gen)[:size].tolist()) for _ in range(n)]


def _masked(u_rules: torch.Tensor, rules: Sequence[int], alpha: float) -> torch.Tensor:
    m = torch.ones(len(u_rules), dtype=u_rules.dtype)
    m[list(rules)] = alpha
    return m @ u_rules


def build_edits(model: ANFIS, sensors: torch.Tensor, backward: torch.Tensor, domain: C.Domain, task: str, ft_seed: int) -> Edits:
    """Dictionaries in float64 on the reference set, with the reconstruction gate."""
    spec = domain.tasks[task]
    model = model.double().eval()
    x, b = sensors.double(), backward.double()
    u_rules, u_task, x_bar, w_sum = rule_dictionary(model, x, b)
    u_channels, u_bias, _ = sensor_channel_dictionary(model, x, b)
    with torch.no_grad():
        y = model(x).squeeze(-1)
        errors = (
            float((rule_rewards(model, x).sum(-1) - y).abs().max()),
            float((normalize_latent(u_task) - weighted_z(y, b)).abs().max()),
            float((u_channels.sum(0) + u_bias - u_task).abs().max()),
        )
    active = w_sum > C.ACTIVE_MIN
    mask = predicate_mask(x_bar, active, domain, spec.predicate)
    used_fallback = bool(spec.fallback) and not bool(mask.any())
    if used_fallback:
        mask = predicate_mask(x_bar, active, domain, spec.fallback)
    selected = [int(i) for i in mask.nonzero().flatten()]
    subsets = random_subsets([int(i) for i in active.nonzero().flatten()], len(selected), ft_seed)
    weights = torch.ones(len(domain.sensors), dtype=torch.float64)
    for name in spec.channel_sensors:
        weights[domain.sensor_names.index(name)] = 0.0
    variants = {
        "full": [u_task],
        "channel_zero": [switch_latent(u_channels, u_bias, weights)[0]],
        "rule_zero": [_masked(u_rules, selected, C.ALPHAS["rule_zero"])],
        "rule_neg": [_masked(u_rules, selected, C.ALPHAS["rule_neg"])],
        "random_rule_mask": [_masked(u_rules, s, C.ALPHAS["random_rule_mask"]) for s in subsets],
    }
    return Edits(u_task, variants, selected, subsets, int(active.sum()), used_fallback, max(errors))


def jitter_noise(shape: torch.Size, draw: int, protocol: Protocol) -> torch.Tensor:
    if draw == 0:
        return torch.ones(shape, dtype=torch.float64)
    gen = torch.Generator().manual_seed(protocol.jitter_seed + draw)
    return 1 + protocol.jitter * torch.randn(shape, generator=gen).double()


def _episodes(agent, domain: C.Domain, task: str, reward_fn, z_steps: torch.Tensor, protocol: Protocol) -> dict:
    probes = {"sensors": lambda p: extract_sensors(p, domain.gym_domain, domain.sensor_names)}
    if domain.gym_domain == "point_mass_maze":
        target = dict(MAZE_TARGETS)[task]
        probes["target_dist"] = lambda p: float(p.mass_to_target_dist(target))
    envs = make_envs(domain.gym_domain, protocol.env_seeds)
    # Every arm must start from the same states; point_mass_maze draws them from numpy's global generator.
    np.random.seed(int(protocol.env_seeds[0]))
    try:
        ep = rollout(agent, envs, lambda t: z_steps[t], reward_fn=reward_fn, probes=probes, max_steps=protocol.steps)
    finally:
        for env in envs:
            env.close()
    return {"rewards": ep.rewards, **ep.probes}


def window_stats(runs: List[dict], domain: C.Domain, task: str, protocol: Protocol) -> dict:
    """Means over all jitter draws and env seeds of one latent."""
    rewards = np.concatenate([r["rewards"] for r in runs])
    sensors = np.concatenate([r["sensors"] for r in runs])
    before, after = slice(*protocol.before), slice(*protocol.after)
    out = {"return_mean": float(rewards.sum(1).mean()), "return_after": float(rewards[:, after].sum(1).mean())}
    primary = domain.tasks[task].primary
    if primary:
        col = domain.sensor_names.index(primary)
        out["target_before"] = float(sensors[:, before, col].mean())
        out["target_after"] = float(sensors[:, after, col].mean())
        out["suppression"] = out["target_before"] - out["target_after"]
        out["height_after"] = float(sensors[:, after, domain.sensor_names.index("torso_height")].mean())
        out["upright_after"] = float(sensors[:, after, domain.sensor_names.index("torso_upright")].mean())
    else:
        dist = np.concatenate([r["target_dist"] for r in runs])
        out["d_target_before"] = float(dist[:, before].mean())
        out["d_target_after"] = float(dist[:, after].mean())
    return out


def edit_cell(agent, domain: C.Domain, task: str, ft_seed: int, edits: Edits, reward_fn, protocol: Protocol,
              device: torch.device = torch.device("cpu")) -> List[dict]:
    """One row per (arm, random subset). Each arm runs ``draws`` jittered rollouts over all env seeds."""
    rows = []
    full_stats = None
    z_full = normalize_latent(edits.u_full)
    for arm in C.ARMS:
        for subset, u_new in enumerate(edits.variants[arm]):
            runs = []
            for draw in range(protocol.draws):
                noise = jitter_noise(edits.u_full.shape, draw, protocol)
                before = normalize_latent(edits.u_full * noise).float()
                after = normalize_latent(u_new * noise).float()
                z_steps = torch.cat([
                    before.expand(protocol.switch, -1), after.expand(protocol.steps - protocol.switch, -1)
                ]).to(device)
                runs.append(_episodes(agent, domain, task, reward_fn, z_steps, protocol))
            stats = window_stats(runs, domain, task, protocol)
            full_stats = stats if arm == "full" else full_stats
            if "d_target_after" in stats:
                stats["suppression"] = stats["d_target_after"] - full_stats["d_target_after"]
            stats["return_drop_after"] = full_stats["return_after"] - stats["return_after"]
            rows.append({
                "domain": domain.name, "task": task, "ft_seed": ft_seed, "arm": arm, "subset": subset,
                "n_masked": 0 if arm in ("full", "channel_zero") else len(edits.selected),
                "cos_vs_full": float(torch.cosine_similarity(z_full, normalize_latent(u_new), dim=0)), **stats,
            })
    return rows


def per_seed(rows: Sequence[dict]) -> Dict[Tuple[str, int], Dict[str, dict]]:
    """(task, seed) -> arm -> row; the random arm is the median over its subsets of every numeric column."""
    grouped: Dict[Tuple[str, int], Dict[str, List[dict]]] = {}
    for r in rows:
        grouped.setdefault((r["task"], r["ft_seed"]), {}).setdefault(r["arm"], []).append(r)
    out = {}
    for key, arms in grouped.items():
        out[key] = {}
        for arm, rs in arms.items():
            numeric = [k for k, v in rs[0].items() if isinstance(v, (int, float)) and k not in ("ft_seed", "subset")]
            out[key][arm] = {k: float(np.median([r[k] for r in rs])) for k in numeric}
    return out


def confirmation(rows: Sequence[dict], domain: C.Domain, min_wins: int = 7) -> List[dict]:
    """Plan section 5: rule_zero beats the random mask on at least 7 of 10 seeds; walk and run stay upright."""
    cells = per_seed(rows)
    out = []
    for task in domain.tasks:
        seeds = sorted(s for t, s in cells if t == task)
        if not seeds:
            continue
        rule = [cells[(task, s)]["rule_zero"] for s in seeds]
        rand = [cells[(task, s)]["random_rule_mask"] for s in seeds]
        wins = sum(r["suppression"] > q["suppression"] for r, q in zip(rule, rand))
        row = {
            "task": task, "n_seeds": len(seeds), "rule_zero_wins": wins,
            "median_suppression_rule_zero": float(np.median([r["suppression"] for r in rule])),
            "median_suppression_random": float(np.median([r["suppression"] for r in rand])),
            "median_return_drop_rule_zero": float(np.median([r["return_drop_after"] for r in rule])),
        }
        upright = True
        if task in ("walk", "run"):
            height = float(np.median([r["height_after"] for r in rule]))
            angle = float(np.median([r["upright_after"] for r in rule]))
            upright = height >= V2.UPRIGHT_HEIGHT_MIN and angle >= V2.UPRIGHT_UPRIGHT_MIN
            row.update(median_height_after=height, median_upright_after=angle)
        row["upright_ok"] = upright
        row["confirmed"] = bool(wins >= min_wins and upright)
        out.append(row)
    return out


def load_cells(root: Path) -> List[dict]:
    return [json.loads(p.read_text()) for p in sorted((root / "cells").glob("*.json"))]


def cell_path(root: Path, task: str, ft_seed: int) -> Path:
    return root / "cells" / f"{task}_ft{ft_seed}.json"


def write_summary(root: Path, domain: C.Domain, rows: List[dict]) -> None:
    publish_text(root / "editing_rows.csv", csv_text(rows))
    cells = per_seed(rows)
    value = "suppression"
    table = []
    for task in domain.tasks:
        for arm in C.ARMS:
            picked = [c[arm] for (t, _), c in sorted(cells.items()) if t == task]
            table.append([task, arm, *(float(np.median([r[k] for r in picked]))
                                       for k in (value, "return_mean", "return_drop_after", "cos_vs_full"))])
    criteria = confirmation(rows, domain)
    keys = list(dict.fromkeys(k for row in criteria for k in row))
    measure = "before minus after on the primary sensor" if domain.name == "walker" else "increase in target distance over full"
    publish_text(root / "summary.md", "\n\n".join([
        f"# Multi-seed editing: {domain.name}",
        f"Medians over seeds. Suppression is the {measure}.",
        markdown_table(["Task", "Arm", "Suppression", "Return", "Return drop after switch", "Cosine to full"], table),
        "## Pre-registered check: rule_zero against random_rule_mask",
        markdown_table(keys, [[row.get(k, "") for k in keys] for row in criteria]),
    ]) + "\n")
    _plot(root / "suppression.png", domain, cells)


def _plot(path: Path, domain: C.Domain, cells: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if path.exists():
        return
    fig, axes = plt.subplots(1, len(domain.tasks), figsize=(4 * len(domain.tasks), 3.5), squeeze=False)
    for ax, task in zip(axes[0], domain.tasks):
        ax.boxplot([[c[arm]["suppression"] for (t, _), c in cells.items() if t == task] for arm in C.ARMS])
        ax.set_xticks(range(1, len(C.ARMS) + 1), C.ARMS, rotation=45, ha="right")
        ax.set_title(task)
    axes[0][0].set_ylabel("suppression")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", choices=sorted(C.DOMAINS), required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.FT_SEEDS))
    ap.add_argument("--reference-set", type=Path)
    ap.add_argument("--out", type=Path, default=C.EDITING_DIR)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU: check checkpoints, dictionary reconstruction and mask counts; no env rollouts, no writes")
    ap.add_argument("--anfis-root", type=Path, help="condition dir of checkpoints (default: T6.5); use a fresh --out")
    args = ap.parse_args()
    domain = C.DOMAINS[args.domain]
    tasks = args.tasks or list(domain.tasks)
    device = torch.device("cpu" if args.dry_run else args.device)
    agent = load_fb(domain, device)
    reference = args.reference_set or default_reference(domain)
    sensors, backward = load_reference(reference, domain, agent)
    reference_sha = sha256(reference)
    root = args.out / domain.name
    protocol = Protocol()
    rewards = None if args.dry_run else RewardFunctionConstructor(
        domain.gym_domain, tasks, seed=V2.REFERENCE_SEED, device=torch.device("cpu")).reward_functions

    for task in tasks:
        for seed in args.seeds:
            ckpt = C.anfis_ckpt(domain.name, task, seed, anfis_root=args.anfis_root)
            path = cell_path(root, task, seed)
            if path.exists() and not args.dry_run:
                cell = json.loads(path.read_text())
                if cell["reference_set_sha256"] != reference_sha or cell["anfis_sha256"] != sha256(ckpt):
                    raise RuntimeError(f"{path} was computed from other inputs; use a fresh --out")
                print(f"skip {path}", flush=True)
                continue
            model, _ = load_rule_model(domain, task, seed, ckpt)
            edits = build_edits(model, sensors, backward, domain, task, seed)
            if edits.recon_error >= C.RECON_GATE_DICT:
                raise RuntimeError(f"{task} ft{seed}: dictionary reconstruction error {edits.recon_error:.2e}")
            print(f"{task} ft{seed} recon {edits.recon_error:.1e} masked {len(edits.selected)} of {edits.n_active} active"
                  f"{' (fallback predicate)' if edits.used_fallback else ''}"
                  f"{' (EMPTY mask)' if not edits.selected else ''}", flush=True)
            if args.dry_run:
                continue
            rows = edit_cell(agent, domain, task, seed, edits, rewards[task], protocol, device)
            publish_json(path, {
                **git_state(), "task": task, "ft_seed": seed, "rows": rows, "selected_rules": edits.selected,
                "random_subsets": edits.subsets, "used_fallback": edits.used_fallback, "recon_error": edits.recon_error,
                "anfis_sha256": sha256(ckpt), "fb_sha256": domain.fb_sha256, "reference_set": str(reference),
                "reference_set_sha256": reference_sha, "protocol": asdict(protocol),
            })
    if args.dry_run:
        print("dry run passed")
        return
    cells = load_cells(root)
    expected = len(domain.tasks) * len(C.FT_SEEDS)
    if len(cells) < expected:
        print(f"{len(cells)} of {expected} cells done; summary is written when all are")
        return
    write_summary(root, domain, [row for cell in cells for row in cell["rows"]])
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
