"""O1 physical firing-region rule-dictionary switching (docs/anfis-semantic-viz/o1-rule-switching-plan.md).

    MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_o1 \
        --v2-dir artifacts/anfis-semantic-viz/v2 --out artifacts/anfis-semantic-viz/v2-o1 --device cuda:0

The FB policy only runs inference; nothing is trained. ``full`` and ``channel_zero`` are imported from the v2 1A outputs,
so ``--anfis-root`` and ``--anfis-seeds`` must match the ones that produced ``--v2-dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from zero_shot_rl.analysis.anfis_safety_v2 import config as C
from zero_shot_rl.analysis.anfis_safety_v2 import plots
from zero_shot_rl.analysis.anfis_safety_v2.decomposition import (
    normalize_latent,
    rule_dictionary,
    rule_rewards,
    select_rules_by_threshold,
    sensor_channel_dictionary,
    switch_latent,
    switch_rule_latent,
)
from zero_shot_rl.analysis.anfis_safety_v2.run_stage_a import (
    TaskCtx,
    Trace,
    _git,
    _run,
    _timed,
    _write_md,
    add_anfis_args,
    anfis_checkpoint,
)
from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.paths import FB_CKPT, FB_SHA256
from zero_shot_rl.inference.video import write_video
from zero_shot_rl.latent.anfis import ANFIS, ConstrainedGaussianMembership, GaussianMembership, load_anfis, weighted_z
from zero_shot_rl.provenance import sha256

BANNERS = {"rule_zero": "RULE ZERO (alpha=0)", "rule_neg": "RULE NEG (alpha=-1)"}
TABLE_COLUMNS = [
    "task", "seed", "arm", "predicate", "n_rules_selected", "cos_vs_full", "return_mean", "return_min", "return_max",
    "target_sensor", "target_before_200_250", "target_after_300_500", "height_after_300_500", "upright_after_300_500",
]


def mf_audit(model: ANFIS, sensors: torch.Tensor, task: str, seed: int) -> List[dict]:
    """One row per (sensor, term): z-score center and width, dominance on the reference set, and sensor-level term order."""
    rows = []
    with torch.no_grad():
        memberships = model.sensor_memberships(sensors)
    for d, (name, mem) in enumerate(zip(model.sensor_names, model.memberships)):
        if not isinstance(mem, (GaussianMembership, ConstrainedGaussianMembership)):
            raise ValueError(f"MF audit expects Gaussian memberships, got {type(mem).__name__} for {name}")
        mu, sigma = mem.centers.detach(), mem.sigma.detach()
        dominant = torch.bincount(memberships[d].argmax(-1), minlength=mem.num_terms).float() / sensors.shape[0]
        monotonic = bool((mu[1:] > mu[:-1]).all())
        for i in range(mem.num_terms):
            rows.append({
                "task": task, "seed": seed, "sensor": name, "term_idx": i, "mu_zscore": float(mu[i]),
                "sigma_zscore": float(sigma[i]), "dom_frac": float(dominant[i]), "monotonic_order": monotonic,
            })
    return rows


def _window_stats(sensors: np.ndarray, target: int) -> dict:
    """Window means of sensors [n, T, D] in the order of the table columns."""
    height, upright = C.SENSORS.index("torso_height"), C.SENSORS.index("torso_upright")
    return {
        "target_before_200_250": float(sensors[:, slice(*C.BEFORE_WINDOW), target].mean()),
        "target_after_300_500": float(sensors[:, slice(*C.AFTER_WINDOW), target].mean()),
        "height_after_300_500": float(sensors[:, slice(*C.AFTER_WINDOW), height].mean()),
        "upright_after_300_500": float(sensors[:, slice(*C.AFTER_WINDOW), upright].mean()),
    }


def _banner_frames(frames: np.ndarray, arm: str) -> np.ndarray:
    out = []
    for f, frame in enumerate(frames):
        step = f * C.FRAME_STRIDE
        text = "FULL ANFIS (m = 1)" if step < C.SWITCH_STEP else BANNERS[arm]
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, img.width, 14], fill=(0, 0, 0))
        draw.text((3, 1), f"{text}   t={step}", fill=(255, 255, 255))
        out.append(np.asarray(img))
    return np.stack(out)


def run_task(agent, ctx: TaskCtx, u_rules: torch.Tensor, selected: torch.Tensor, v2_dir: Path, out: Path, device) -> dict:
    """Rule arms of one task and the full / channel_zero baselines imported from v2 1A."""
    v2 = np.load(v2_dir / "1a" / f"trajectories_{ctx.task}.npz")
    v2_row = pd.read_csv(v2_dir / "1a/suppression_table.csv").set_index("task").loc[ctx.task]
    video_env = int(v2["video_env_index"])
    u_full = u_rules.sum(0)
    z_full = normalize_latent(u_full)
    w_channel = torch.ones(len(C.SENSORS))
    for name in C.SUPPRESSED[ctx.task]:
        w_channel[C.SENSORS.index(name)] = 0.0
    z_channel = switch_latent(ctx.u_channels, ctx.u_bias, w_channel)[1]

    switched = {arm: switch_rule_latent(u_rules, selected, alpha) for arm, alpha in C.O1_ALPHAS.items()}
    runs: Dict[str, List[Trace]] = {arm: [] for arm in switched}
    for draw in range(C.N_JITTER_DRAWS):
        noise = torch.ones_like(u_full)
        if draw > 0:
            gen = torch.Generator().manual_seed(C.JITTER_SEED + draw)
            noise = 1 + C.JITTER * torch.randn(u_full.shape, generator=gen)
        z_f = normalize_latent(u_full * noise)
        for arm, (u_new, _) in switched.items():
            z_a = normalize_latent(u_new * noise)
            z_steps = torch.cat([z_f.expand(C.SWITCH_STEP, -1), z_a.expand(C.STEPS_1A - C.SWITCH_STEP, -1)]).to(device)
            runs[arm].append(_run(agent, ctx, C.ENV_SEEDS_1A, z_steps, frames=draw == 0))

    target = C.SENSORS.index(C.PRIMARY[ctx.task])
    sensor, threshold = C.PRIMARY[ctx.task], C.O1_THRESHOLDS[ctx.task]
    predicate = f"{sensor} > {threshold}"
    cos = {"full": 1.0, "channel_zero": float(torch.cosine_similarity(z_full, z_channel, dim=0))}
    cos.update({arm: float(torch.cosine_similarity(z_full, z, dim=0)) for arm, (_, z) in switched.items()})

    base = {"task": ctx.task, "seed": ctx.seed, "target_sensor": sensor}
    rows = []
    for arm in C.O1_ARMS:
        row = {**base, "arm": arm, "predicate": predicate if arm in switched else "", "cos_vs_full": cos[arm],
               "n_rules_selected": int(selected.sum()) if arm in switched else 0}
        if arm == "full":
            row.update(return_mean=v2_row.full_return_mean, return_min=v2_row.full_return_min, return_max=v2_row.full_return_max,
                       **_window_stats(v2["full_sensors"], target))
        elif arm == "channel_zero":
            row.update(return_mean=v2_row.suppressed_return_mean, return_min=v2_row.suppressed_return_min,
                       return_max=v2_row.suppressed_return_max, target_before_200_250=v2_row.target_before_200_250,
                       target_after_300_500=v2_row.target_after_300_500, height_after_300_500=v2_row.height_after_300_500,
                       upright_after_300_500=v2_row.upright_after_300_500)
        else:
            ret = np.stack([t.returns for t in runs[arm]])  # [draws, 10]
            draw_means = ret.mean(1)
            row.update(return_mean=float(ret.mean()), return_min=float(draw_means.min()), return_max=float(draw_means.max()),
                       **_window_stats(np.concatenate([t.sensors for t in runs[arm]]), target))
        rows.append({k: row[k] for k in TABLE_COLUMNS})

    arrays = {"video_env_index": video_env, "env_seeds": np.array(C.ENV_SEEDS_1A)}
    for arm, tr in runs.items():
        t0 = tr[0]
        arrays.update({f"{arm}_{k}": getattr(t0, k) for k in ("obs", "actions", "sensors", "r_true")})
        arrays[f"{arm}_returns"] = np.stack([t.returns for t in tr])
    np.savez_compressed(out / f"trajectories_{ctx.task}.npz", **arrays)
    for arm, tr in runs.items():
        write_video(_banner_frames(tr[0].frames[video_env], arm), out / "videos" / f"o1_{ctx.task}_{arm}.mp4", overwrite=True)

    arm_sensors = {"full": v2["full_sensors"], "channel_zero": v2["suppressed_sensors"], **{arm: tr[0].sensors for arm, tr in runs.items()}}
    plots.plot_o1_task(ctx.task, arm_sensors, out / "figures" / f"o1_comparison_{ctx.task}.png")
    return {"rows": rows, "arm_sensors": arm_sensors, "cos": cos, "predicate": predicate}


def run_latency(u_rules: torch.Tensor, devices: List[torch.device]) -> pd.DataFrame:
    rows = []
    for device in devices:
        u = u_rules.to(device)
        m = torch.ones(u.shape[0], device=device)

        @torch.no_grad()
        def rule_switch():
            return normalize_latent(m @ u)

        t = _timed(rule_switch, 1000, device)
        median = float(np.median(t))
        rows.append({"device": device.type, "method": "u_rules_matvec_normalize", "n_repeats": 1000, "median_ms": median,
                     "p95_ms": float(np.percentile(t, 95)), "under_gate": median < C.LATENCY_GATE_MS})
    return pd.DataFrame(rows)


def success_criteria(table: pd.DataFrame) -> dict:
    """Pre-registered O1 checks (plan §5). Reduction = target_before_200_250 - target_after_300_500."""
    def arm(task: str, name: str) -> pd.Series:
        return table[(table.task == task) & (table.arm == name)].iloc[0]

    def reduction(r: pd.Series) -> float:
        return float(r.target_before_200_250 - r.target_after_300_500)

    def upright_ok(task: str) -> bool:
        r = arm(task, "rule_zero")
        return bool(r.height_after_300_500 >= C.UPRIGHT_HEIGHT_MIN and r.upright_after_300_500 >= C.UPRIGHT_UPRIGHT_MIN)

    checks = {
        f"rule_zero_beats_channel_zero_{task}": reduction(arm(task, "rule_zero")) > reduction(arm(task, "channel_zero"))
        for task in ("walk", "flip")
    }
    checks.update(walk_upright_ok=upright_ok("walk"), run_upright_ok=upright_ok("run"))
    checks["direction_confirmed"] = all(checks.values())
    neg = {}
    for task in table.task.unique():
        r = arm(task, "rule_neg")
        neg[task] = {"target_after_300_500": float(r.target_after_300_500), "height_after_300_500": float(r.height_after_300_500),
                     "fell": bool(r.height_after_300_500 < C.FALL_HEIGHT_MAX)}
        if C.PRIMARY[task] == "horizontal_velocity":
            neg[task]["braking"] = bool(r.target_after_300_500 <= 0)
    return {"checks": checks, "rule_neg_safety": neg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", type=Path, default=Path("artifacts/anfis-semantic-viz/v2"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/anfis-semantic-viz/v2-o1"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tasks", nargs="*", default=list(C.TASKS))
    add_anfis_args(ap)
    args = ap.parse_args()
    out, device = args.out, torch.device(args.device)
    for sub in ("figures", "videos"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    from zero_shot_rl.envs.rewards import RewardFunctionConstructor

    agent = load_fb_agent(device)  # verifies the FB sha256
    fb_digest = sha256(FB_CKPT)
    if fb_digest != FB_SHA256:
        raise RuntimeError(f"unexpected FB checkpoint sha256 {fb_digest}")
    ref = np.load(args.v2_dir / "reference_set.npz")
    sensors, backward = torch.as_tensor(ref["sensors"]), torch.as_tensor(ref["backward"])
    rc = RewardFunctionConstructor(domain_name=C.DOMAIN, task_names=list(C.TASKS), seed=C.REFERENCE_SEED, device=torch.device("cpu"))

    audit_rows, table_rows, arm_sensors, task_info, recon_errs = [], [], {}, {}, {}
    ctxs, dicts = {}, {}
    v2_anfis = json.loads((args.v2_dir / "manifest.json").read_text())["anfis"]
    for task in args.tasks:
        seed, path = anfis_checkpoint(args, task)
        if sha256(path) != v2_anfis[task]["sha256"]:
            raise RuntimeError(f"{task}: {path} is not the checkpoint that produced {args.v2_dir}")
        model, _ = load_anfis(path)
        u_ch, u_b, u_task = sensor_channel_dictionary(model, sensors, backward)
        u_rules, u_rules_task, x_bar, w_sum = rule_dictionary(model, sensors, backward)
        with torch.no_grad():
            sum_err = float((rule_rewards(model, sensors).sum(-1) - model(sensors).squeeze(-1)).abs().max())
            z_err = float((normalize_latent(u_rules_task) - weighted_z(model(sensors), backward)).abs().max())
        recon_errs[task] = {"reward_sum_max_abs": sum_err, "latent_max_abs": z_err}
        if sum_err > C.DECOMP_GATE or z_err > C.DECOMP_GATE:
            raise RuntimeError(f"{task}: rule decomposition does not reconstruct the model ({sum_err:.2e}, {z_err:.2e})")
        selected = select_rules_by_threshold(x_bar, w_sum, C.SENSORS.index(C.PRIMARY[task]), C.O1_THRESHOLDS[task], C.O1_ACTIVE_MIN)
        ctxs[task] = TaskCtx(task, seed, path, model, u_ch, u_b, u_task, rc.reward_functions[task])
        dicts[task] = (u_rules, selected)
        audit_rows += mf_audit(model, sensors, task, seed)
        print("O1 selection", task, int(selected.sum()), "of", int((w_sum > C.O1_ACTIVE_MIN).sum()), "active rules", flush=True)

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(out / "mf_audit.csv", index=False)
    _write_md(audit, out / "mf_audit.md")

    for task, ctx in ctxs.items():
        u_rules, selected = dicts[task]
        res = run_task(agent, ctx, u_rules, selected, args.v2_dir, out, device)
        table_rows += res["rows"]
        arm_sensors[task] = res["arm_sensors"]
        task_info[task] = {"predicate": res["predicate"], "selected_rules": [int(i) for i in selected.nonzero().flatten()],
                           "cos_vs_full": res["cos"]}
        print("O1", task, [(r["arm"], round(r["target_after_300_500"], 3)) for r in res["rows"]], flush=True)
    table = pd.DataFrame(table_rows)
    table.to_csv(out / "o1_suppression_table.csv", index=False)
    _write_md(table, out / "o1_suppression_table.md")
    plots.plot_o1_grid(arm_sensors, C.PRIMARY, out / "figures/o1_comparison_grid.png")

    u_any = next(iter(dicts.values()))[0]
    latency = run_latency(u_any, [torch.device("cpu")] + ([device] if device.type == "cuda" else []))
    latency.to_csv(out / "latency.csv", index=False)
    _write_md(latency, out / "latency.md")
    print(latency, flush=True)

    criteria = success_criteria(table) if {"walk", "run", "flip"} <= set(table.task) else None
    manifest = {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "command": "MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_o1 " + " ".join(sys.argv[1:]),
        "fb_checkpoint": {"path": str(FB_CKPT), "sha256": fb_digest, "expected_sha256": FB_SHA256},
        "anfis": {t: {"path": str(c.path), "seed": c.seed, "sha256": sha256(c.path)} for t, c in ctxs.items()},
        "v2_dir": str(args.v2_dir),
        "env_seeds": list(C.ENV_SEEDS_1A),
        "jitter": {"draws": C.N_JITTER_DRAWS, "relative": C.JITTER, "seed_base": C.JITTER_SEED},
        "alphas": C.O1_ALPHAS,
        "rule_reconstruction_error": recon_errs,
        "tasks": task_info,
        "latency_under_gate": bool(latency.under_gate.all()),
        "success_criteria": criteria,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(criteria, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
