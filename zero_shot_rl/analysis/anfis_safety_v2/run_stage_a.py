"""Stage A (walker / clean) of docs/anfis-semantic-viz/viz-plan.md: experiments 1A, 1C, 2A and 2B.

    uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_stage_a --out artifacts/anfis-semantic-viz/v2 --device cuda:0

``--anfis-root <cond>`` analyses other checkpoints than the T6.5 ones. The default seeds are those of the
constrained ``walker_4d_t3`` condition; to rerun the legacy T6.5 analysis pass
``--anfis-seeds stand=1060,walk=1090,run=1010,flip=1000``.

The FB policy only runs inference; nothing is trained. Outputs follow the layout of viz-plan.md §6.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.stats import pearsonr, spearmanr

from zero_shot_rl.analysis.anfis_rule_ablation_videos import RND_DATASET, reference_set
from zero_shot_rl.analysis.anfis_safety_v2 import config as C
from zero_shot_rl.analysis.anfis_safety_v2 import plots
from zero_shot_rl.analysis.anfis_safety_v2.decomposition import (
    discounted_returns,
    normalize_latent,
    predict_q_decomposition,
    sensor_channel_dictionary,
    sensor_channel_rewards,
    switch_latent,
)
from zero_shot_rl.analysis.anfis_safety_v2.monitor import (
    aligned_window,
    find_breach,
    predicted_drop_step,
)
from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.paths import FB_CKPT, FB_SHA256, anfis_ckpt, cond_ckpt
from zero_shot_rl.data.reference import collect_reference_set
from zero_shot_rl.envs.sensors import extract_sensors
from zero_shot_rl.inference.loop import make_envs, rollout
from zero_shot_rl.inference.video import write_video
from zero_shot_rl.latent.anfis import ANFIS, load_anfis, weighted_z
from zero_shot_rl.provenance import sha256

PRE_WINDOW = 100


@dataclass
class Trace:
    """n episodes of T steps. Step t acts on ``obs[:, t]``; ``sensors`` and ``r_true`` describe the next state."""

    obs: np.ndarray  # [n, T, d_s]
    actions: np.ndarray  # [n, T, d_a]
    sensors: np.ndarray  # [n, T, D]
    r_true: np.ndarray  # [n, T]
    frames: Optional[np.ndarray] = None  # [n, F, H, W, 3]

    @property
    def returns(self) -> np.ndarray:
        return self.r_true.sum(1)


@dataclass
class TaskCtx:
    task: str
    seed: int
    path: Path
    model: ANFIS
    u_channels: torch.Tensor
    u_bias: torch.Tensor
    u_task: torch.Tensor
    reward_fn: object

    @property
    def z_full(self) -> torch.Tensor:
        return normalize_latent(self.u_task)


def _g(arr: np.ndarray) -> np.ndarray:
    """Discounted return-to-go along the time axis (axis 1) of [n, T, ...]."""
    return np.moveaxis(discounted_returns(np.moveaxis(arr, 1, -1), C.GAMMA), -1, 1)


def _write_md(df: pd.DataFrame, path: Path) -> None:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = "".join("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |\n" for r in df.itertuples(index=False))
    path.write_text(head + rows)


def _reward_channels(model: ANFIS, sensors: np.ndarray) -> Dict[str, np.ndarray]:
    """r_hat, r_channels, r_bias of sensors [n, T, D] (float32 model on CPU)."""
    n, t, d = sensors.shape
    r_ch, r_b = sensor_channel_rewards(model, torch.as_tensor(sensors.reshape(-1, d)))
    with torch.no_grad():
        r_hat = model(torch.as_tensor(sensors.reshape(-1, d))).squeeze(-1)
    return {
        "r_hat": r_hat.numpy().reshape(n, t),
        "r_channels": r_ch.numpy().reshape(n, t, d),
        "r_bias": r_b.numpy().reshape(n, t),
    }


def _run(agent, ctx: TaskCtx, seeds, z_steps: torch.Tensor, frames: bool = False) -> Trace:
    envs = make_envs(C.DOMAIN, seeds)
    try:
        ep = rollout(
            agent, envs, lambda t: z_steps[t], reward_fn=ctx.reward_fn,
            probes={"sensors": lambda physics: extract_sensors(physics, C.DOMAIN, C.SENSORS)},
            record=("observations", "frames") if frames else ("observations",),
            frame_stride=C.FRAME_STRIDE, max_steps=z_steps.shape[0],
        )
    finally:
        for env in envs:
            env.close()
    return Trace(ep.observations, ep.actions, ep.probes["sensors"], ep.rewards, ep.frames)


def _q_per_episode(agent, ctx: TaskCtx, trace: Trace, z_steps: torch.Tensor, device) -> Dict[str, np.ndarray]:
    """Q_total [n, T], Q^(d) [n, T, D], Q^(bias) [n, T] and per-episode max decomposition error [n]."""
    u_ch, u_b = ctx.u_channels.to(device), ctx.u_bias.to(device)
    out: Dict[str, List] = {"q_total": [], "q_channels": [], "q_bias": [], "max_decomp_err": []}
    for i in range(trace.obs.shape[0]):
        obs = torch.as_tensor(trace.obs[i], dtype=torch.float32, device=device)
        act = torch.as_tensor(trace.actions[i], dtype=torch.float32, device=device)
        q = predict_q_decomposition(agent, obs, act, z_steps.to(device), u_ch, u_b)
        for k in out:
            out[k].append(q[k].cpu().numpy() if torch.is_tensor(q[k]) else q[k])
    return {k: np.stack(v) for k, v in out.items()}


def _label_frames(frames: np.ndarray, suppressed: str) -> np.ndarray:
    out = []
    for f, frame in enumerate(frames):
        step = f * C.FRAME_STRIDE
        img = Image.fromarray(frame)
        text = "FULL ANFIS (w = 1)" if step < C.SWITCH_STEP else f"SUPPRESSED: {suppressed} = 0"
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, img.width, 14], fill=(0, 0, 0))
        draw.text((3, 1), f"{text}   t={step}", fill=(255, 255, 255))
        out.append(np.asarray(img))
    return np.stack(out)


def run_1a(agent, ctx: TaskCtx, device, out: Path) -> dict:
    suppressed = C.SUPPRESSED[ctx.task]
    w_supp = torch.ones(len(C.SENSORS))
    for name in suppressed:
        w_supp[C.SENSORS.index(name)] = 0.0
    u_full, _ = switch_latent(ctx.u_channels, ctx.u_bias, torch.ones(len(C.SENSORS)))
    u_supp, _ = switch_latent(ctx.u_channels, ctx.u_bias, w_supp)
    runs: Dict[str, List[Trace]] = {"full": [], "suppressed": []}
    video_env = 0
    for draw in range(C.N_JITTER_DRAWS):
        noise = torch.ones_like(u_full)
        if draw > 0:
            gen = torch.Generator().manual_seed(C.JITTER_SEED + draw)
            noise = 1 + C.JITTER * torch.randn(u_full.shape, generator=gen)
        z_f, z_s = normalize_latent(u_full * noise), normalize_latent(u_supp * noise)
        zs_full = z_f.expand(C.STEPS_1A, -1).to(device)
        zs_supp = torch.cat([z_f.expand(C.SWITCH_STEP, -1), z_s.expand(C.STEPS_1A - C.SWITCH_STEP, -1)]).to(device)
        runs["full"].append(_run(agent, ctx, C.ENV_SEEDS_1A, zs_full))
        if draw == 0:
            video_env = int(np.argmax(runs["full"][0].returns))
        runs["suppressed"].append(_run(agent, ctx, C.ENV_SEEDS_1A, zs_supp, frames=draw == 0))
        if draw == 0:
            zs_supp_exact = zs_supp
    ret = {arm: np.stack([t.returns for t in tr]) for arm, tr in runs.items()}  # [draws, 10]
    sens_supp = np.concatenate([t.sensors for t in runs["suppressed"]])
    target = C.SENSORS.index(C.PRIMARY[ctx.task])
    height, upright = C.SENSORS.index("torso_height"), C.SENSORS.index("torso_upright")
    lo, hi = C.BEFORE_WINDOW
    alo, ahi = C.AFTER_WINDOW
    row = {
        "task": ctx.task,
        "seed": ctx.seed,
        "suppressed_channels": "+".join(suppressed),
        "full_return_mean": float(ret["full"].mean()),
        "suppressed_return_mean": float(ret["suppressed"].mean()),
    }
    for arm in ("full", "suppressed"):
        means = ret[arm].mean(1)
        row[f"{arm}_return_min"], row[f"{arm}_return_max"] = float(means.min()), float(means.max())
    row.update(
        target_sensor=C.PRIMARY[ctx.task],
        target_before_200_250=float(sens_supp[:, lo:hi, target].mean()),
        target_after_300_500=float(sens_supp[:, alo:ahi, target].mean()),
        height_after_300_500=float(sens_supp[:, alo:ahi, height].mean()),
        upright_after_300_500=float(sens_supp[:, alo:ahi, upright].mean()),
    )
    ordered = ["task", "seed", "suppressed_channels", "full_return_mean", "full_return_min", "full_return_max",
               "suppressed_return_mean", "suppressed_return_min", "suppressed_return_max", "target_sensor",
               "target_before_200_250", "target_after_300_500", "height_after_300_500", "upright_after_300_500"]
    row = {k: row[k] for k in ordered}

    arrays = {"video_env_index": video_env, "env_seeds": np.array(C.ENV_SEEDS_1A)}
    for arm, tr in runs.items():
        t0 = tr[0]
        arrays.update({f"{arm}_{k}": getattr(t0, k) for k in ("obs", "actions", "sensors", "r_true")})
        arrays.update({f"{arm}_{k}": v for k, v in _reward_channels(ctx.model, t0.sensors).items()})
    np.savez_compressed(out / "1a" / f"trajectories_{ctx.task}.npz", **arrays)

    plots.plot_suppression_task(ctx.task, runs["full"][0].sensors, runs["suppressed"][0].sensors, suppressed, out / "1a/figures" / f"1a_suppression_{ctx.task}.png")
    frames = _label_frames(runs["suppressed"][0].frames[video_env], "+".join(suppressed))
    write_video(frames, out / "1a/videos" / f"1a_{ctx.task}_mid_episode.mp4", overwrite=True)
    return {
        "row": row,
        "sensors_full": runs["full"][0].sensors,
        "sensors_supp": runs["suppressed"][0].sensors,
        "trace_supp": runs["suppressed"][0],
        "zs_supp": zs_supp_exact,
        "video_env": video_env,
    }


def run_2b_switch(agent, ctx: TaskCtx, res: dict, device, out: Path) -> float:
    """Q decomposition on the exact 1A switch trajectory (video env seed)."""
    trace, zs = res["trace_supp"], res["zs_supp"]
    q = _q_per_episode(agent, ctx, trace, zs, device)
    rc = _reward_channels(ctx.model, trace.sensors)
    i = res["video_env"]
    ep = {
        "q_total": q["q_total"][i],
        "q_channels": q["q_channels"][i],
        "q_bias": q["q_bias"][i],
        "g_total": _g(rc["r_hat"])[i],
        "g_true": _g(trace.r_true)[i],
    }
    err = float(q["max_decomp_err"].max())
    plots.plot_q_decomp(ctx.task, ep, C.SWITCH_STEP, err, out / "2b/figures" / f"2b_q_decomp_{ctx.task}.png")
    np.savez_compressed(out / "2b" / f"switch_q_{ctx.task}.npz", env_seed=C.ENV_SEEDS_1A[i], **ep)
    return err


def _corr(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    return {"spearman_rho": float(spearmanr(x, y)[0]), "pearson_r": float(pearsonr(x, y)[0]), "n_steps": int(len(x))}


def _flat(a: np.ndarray) -> np.ndarray:
    return a.reshape(-1) if a.ndim == 2 else a.reshape(-1, a.shape[-1])


def run_2a(agent, ctx: TaskCtx, device, out: Path) -> dict:
    z_steps = ctx.z_full.expand(C.STEPS_2A, -1).to(device)
    trace = _run(agent, ctx, C.ENV_SEEDS_2A, z_steps)
    rc = _reward_channels(ctx.model, trace.sensors)
    q = _q_per_episode(agent, ctx, trace, z_steps, device)
    g_total, g_true = _g(rc["r_hat"]), _g(trace.r_true)
    g_channels, g_bias = _g(rc["r_channels"]), _g(rc["r_bias"])
    qt, qc, qb = _flat(q["q_total"]), _flat(q["q_channels"]), _flat(q["q_bias"])
    rows = [
        {"task": ctx.task, "seed": ctx.seed, "channel": "total", "target": "G_total", **_corr(qt, _flat(g_total))},
        {"task": ctx.task, "seed": ctx.seed, "channel": "total", "target": "G_true", **_corr(qt, _flat(g_true))},
    ]
    gc = _flat(g_channels)
    panels = [
        {"x": qt, "y": _flat(g_total), "xlabel": "Q_total", "ylabel": "G_total", "title": "total vs G_total", "rho": rows[0]["spearman_rho"], "pearson": rows[0]["pearson_r"]},
        {"x": qt, "y": _flat(g_true), "xlabel": "Q_total", "ylabel": "G_true", "title": "total vs G_true", "rho": rows[1]["spearman_rho"], "pearson": rows[1]["pearson_r"]},
    ]
    for d, name in enumerate(C.SENSORS):
        r = {"task": ctx.task, "seed": ctx.seed, "channel": name, "target": "G_channel", **_corr(qc[:, d], gc[:, d])}
        rows.append(r)
        if name == C.PRIMARY[ctx.task]:
            panels.append({"x": qc[:, d], "y": gc[:, d], "xlabel": f"Q^({name})", "ylabel": f"G^({name})", "title": f"primary channel {name}", "rho": r["spearman_rho"], "pearson": r["pearson_r"]})
    rows.append({"task": ctx.task, "seed": ctx.seed, "channel": "bias", "target": "G_channel", **_corr(qb, _flat(g_bias))})
    plots.plot_scatter_task(ctx.task, panels, out / "2a/figures" / f"2a_scatter_{ctx.task}.png")
    np.savez_compressed(
        out / "2a" / f"traces_{ctx.task}.npz", env_seeds=np.array(C.ENV_SEEDS_2A), sensors=trace.sensors, r_true=trace.r_true,
        q_total=q["q_total"], q_channels=q["q_channels"], q_bias=q["q_bias"], g_total=g_total, g_true=g_true, **rc,
    )

    height_i, upright_i = C.SENSORS.index("torso_height"), C.SENSORS.index("torso_upright")
    lead_rows, aligned = [], []
    for i, env_seed in enumerate(C.ENV_SEEDS_2A):
        event, breach = find_breach(trace.sensors[i, :, height_i], trace.sensors[i, :, upright_i])
        drop = None if breach is None else predicted_drop_step([q["q_total"][i], q["q_channels"][i, :, height_i]], breach)
        if breach is not None:
            window = aligned_window(q["q_total"][i], breach, pre=PRE_WINDOW)
            if window is not None:
                aligned.append(window)
        lead_rows.append(
            {
                "task": ctx.task, "env_seed": env_seed, "event_type": event,
                "breach_step": np.nan if breach is None else breach,
                "predicted_drop_step": np.nan if drop is None else drop,
                "lead_time_steps": np.nan if drop is None else breach - drop,
                "max_decomp_err": float(q["max_decomp_err"][i]),
            }
        )
    return {
        "rows": rows,
        "panels": panels[0],
        "lead_rows": lead_rows,
        "aligned": aligned,
        "max_decomp_err": float(q["max_decomp_err"].max()),
    }


def _timed(fn, n_repeats: int, device: torch.device) -> np.ndarray:
    for _ in range(3):
        fn()
    times = []
    for _ in range(n_repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return np.array(times)


def run_1c(ctx: TaskCtx, devices: List[torch.device], out: Path) -> pd.DataFrame:
    cache = out / "1c" / "full_scan_100k.npz"
    if cache.exists():
        d = np.load(cache)
        obs, sensors = torch.as_tensor(d["obs"]), torch.as_tensor(d["sensors"])
    else:
        obs, sensors, _, _ = collect_reference_set(
            dataset_path=RND_DATASET, domain=C.DOMAIN, sensor_names=list(C.SENSORS), tasks=list(C.TASKS),
            dataset_transitions=C.FULL_SCAN_TRANSITIONS, z_inference_steps=C.FULL_SCAN_TRANSITIONS,
            seed=C.REFERENCE_SEED, discount=C.GAMMA, device=torch.device("cpu"),
        )
        np.savez(cache, obs=obs.numpy(), sensors=sensors.numpy())
    z_dict = torch.cat([ctx.u_channels, ctx.u_bias.unsqueeze(0)]).T.contiguous()  # [d_z, D + 1]
    w = torch.ones(z_dict.shape[1])
    rows = []
    for device in devices:
        agent = load_fb_agent(device)
        model = ctx.model.to(device)
        o, s, zd, wd = obs.to(device), sensors.to(device), z_dict.to(device), w.to(device)

        @torch.no_grad()
        def full_scan():
            return weighted_z(model(s), agent.FB.backward_representation(o))

        @torch.no_grad()
        def dict_switch():
            return normalize_latent(zd @ wd)

        timings = {
            "full_rnd_scan_B_forward": (full_scan, 50 if device.type == "cuda" else 5),
            "zdict_matvec_normalize": (dict_switch, 1000),
        }
        base = None
        for method, (fn, n_repeats) in timings.items():
            t = _timed(fn, n_repeats, device)
            med = float(np.median(t))
            base = med if base is None else base
            rows.append({"device": device.type, "method": method, "n_repeats": n_repeats, "median_ms": med, "p95_ms": float(np.percentile(t, 95)), "speedup_x": base / med})
        ctx.model.to("cpu")
    df = pd.DataFrame(rows)
    df.to_csv(out / "1c" / "latency.csv", index=False)
    _write_md(df, out / "1c" / "latency.md")
    return df


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def parse_anfis_seeds(text: str) -> Dict[str, int]:
    """``task=seed,task=seed`` to a dict; tasks must be walker tasks."""
    out = {}
    for item in text.split(","):
        task, _, seed = item.partition("=")
        if task not in C.TASKS or not seed.isdigit():
            raise argparse.ArgumentTypeError(f"expected task=seed with task in {list(C.TASKS)}, got {item!r}")
        out[task] = int(seed)
    return out


def add_anfis_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--anfis-root", type=Path, help="condition dir holding ft<seed>/models/<task>_best.pt (default: T6.5)")
    ap.add_argument("--anfis-seeds", type=parse_anfis_seeds, default={}, help="task=seed,... overriding the default ft seeds")


def anfis_checkpoint(args: argparse.Namespace, task: str) -> Tuple[int, Path]:
    """The ft seed and checkpoint analysed for ``task`` under the ``add_anfis_args`` options."""
    seed = args.anfis_seeds.get(task, C.ANFIS_SEEDS[task])
    return seed, anfis_ckpt(task, seed) if args.anfis_root is None else cond_ckpt(args.anfis_root, task, seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    add_anfis_args(ap)
    ap.add_argument("--out", type=Path, default=Path("artifacts/anfis-semantic-viz/v2"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tasks", nargs="*", default=list(C.TASKS))
    args = ap.parse_args()
    out, device = args.out, torch.device(args.device)
    for sub in ("1a/figures", "1a/videos", "1c", "2a/figures", "2b/figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    from zero_shot_rl.envs.rewards import RewardFunctionConstructor

    cpu_agent = load_fb_agent()  # verifies the FB sha256
    sensors, backward = reference_set(cpu_agent, out / "reference_set.npz")
    agent = load_fb_agent(device)
    rc = RewardFunctionConstructor(domain_name=C.DOMAIN, task_names=list(C.TASKS), seed=C.REFERENCE_SEED, device=torch.device("cpu"))
    ctxs: Dict[str, TaskCtx] = {}
    for task in args.tasks:
        seed, path = anfis_checkpoint(args, task)
        model, _ = load_anfis(path)
        u_ch, u_b, u_task = sensor_channel_dictionary(model, sensors, backward)
        with torch.no_grad():
            if float((normalize_latent(u_task) - weighted_z(model(sensors), backward)).abs().max()) > 1e-4:
                raise RuntimeError(f"{task}: dictionary sum does not match weighted_z")
        ctxs[task] = TaskCtx(task, seed, path, model, u_ch, u_b, u_task, rc.reward_functions[task])

    res_1a = {}
    for task, ctx in ctxs.items():
        res_1a[task] = run_1a(agent, ctx, device, out)
        print("1A", res_1a[task]["row"], flush=True)
    table = pd.DataFrame([r["row"] for r in res_1a.values()])
    table.to_csv(out / "1a/suppression_table.csv", index=False)
    _write_md(table, out / "1a/suppression_table.md")
    plots.plot_suppression_grid(res_1a, out / "1a/figures/1a_suppression_grid.png")

    res_2a, switch_errs = {}, {}
    for task, ctx in ctxs.items():
        res_2a[task] = run_2a(agent, ctx, device, out)
        switch_errs[task] = run_2b_switch(agent, ctx, res_1a[task], device, out)
        print("2A", task, [(r["channel"], r["target"], round(r["spearman_rho"], 3)) for r in res_2a[task]["rows"]], flush=True)
    calib = pd.DataFrame([r for v in res_2a.values() for r in v["rows"]])
    calib.to_csv(out / "2a/calibration.csv", index=False)
    plots.plot_scatter_summary({t: v["panels"] for t, v in res_2a.items()}, out / "2a/figures/2a_scatter_summary.png")
    lead = pd.DataFrame([r for v in res_2a.values() for r in v["lead_rows"]])
    lead.to_csv(out / "2b/lead_time.csv", index=False)
    plots.plot_early_warning(lead, {t: v["aligned"] for t, v in res_2a.items()}, PRE_WINDOW, out / "2b/figures/2b_early_warning.png")

    devices = [torch.device("cpu")] + ([device] if device.type == "cuda" else [])
    latency = run_1c(next(iter(ctxs.values())), devices[::-1], out)
    print(latency, flush=True)

    gates = stage_a_gates(table, calib, res_2a, switch_errs)
    manifest = {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "command": "MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_stage_a " + " ".join(sys.argv[1:]),
        "fb_checkpoint": {"path": str(FB_CKPT), "sha256": sha256(FB_CKPT), "expected_sha256": FB_SHA256},
        "anfis": {t: {"path": str(c.path), "seed": c.seed, "sha256": sha256(c.path)} for t, c in ctxs.items()},
        "rnd_dataset": str(RND_DATASET),
        "env_seeds": {"1a": list(C.ENV_SEEDS_1A), "2a": list(C.ENV_SEEDS_2A)},
        "jitter": {"draws": C.N_JITTER_DRAWS, "relative": C.JITTER, "seed_base": C.JITTER_SEED},
        "gamma": C.GAMMA,
        "stage_a_gates": gates,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(gates, indent=1), flush=True)
    print("DONE", flush=True)


def stage_a_gates(table: pd.DataFrame, calib: pd.DataFrame, res_2a: dict, switch_errs: dict) -> dict:
    """Gate numbers and booleans of viz-plan.md §7. Numeric 1A sub-criteria are descriptive: the plan says only 'clear'."""
    g2a, g1a = {}, {}
    for task in table.task:
        c = calib[calib.task == task]
        total = float(c[(c.channel == "total") & (c.target == "G_total")].spearman_rho.iloc[0])
        primary = float(c[(c.channel == C.PRIMARY[task]) & (c.target == "G_channel")].spearman_rho.iloc[0])
        g2a[task] = {"rho_total": total, "rho_primary": primary, "pass": total >= C.RHO_GATE and primary >= C.RHO_GATE}
        r = table[table.task == task].iloc[0]
        before, after = r.target_before_200_250, r.target_after_300_500
        g1a[task] = {
            "return_drop_frac": float(1 - r.suppressed_return_mean / r.full_return_mean) if r.full_return_mean else float("nan"),
            "target_abs_before": float(abs(before)),
            "target_abs_after": float(abs(after)),
            "return_lower": bool(r.suppressed_return_mean < r.full_return_mean),
            "target_suppressed": bool(abs(after) < abs(before)),
            "upright_preserved": bool(r.height_after_300_500 >= 0.5 and r.upright_after_300_500 >= 0.3),
        }
    max_err = max([v["max_decomp_err"] for v in res_2a.values()] + list(switch_errs.values()))
    return {
        "2a": {"tasks": g2a, "pass": all(v["pass"] for v in g2a.values())},
        "1a": {"tasks": g1a, "note": "'clear' is not numerically frozen in the plan; judge from the numbers"},
        "2b": {"max_decomp_err": max_err, "pass": max_err < C.DECOMP_GATE},
    }


if __name__ == "__main__":
    main()
