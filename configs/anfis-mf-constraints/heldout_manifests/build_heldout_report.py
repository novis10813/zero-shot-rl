"""Rebuild every number, table and figure of docs/anfis-mf-constraints/heldout-ablation-report.md on CPU.

Run from the repo root:
    CUDA_VISIBLE_DEVICES="" uv run python configs/anfis-mf-constraints/heldout_manifests/build_heldout_report.py

The held-out seeds are checked against the ``metadata.json`` of ``--heldout-dir`` and must be disjoint
from the selection seeds 5..24. The published report is on seeds 25..44, so rebuild it with
``--eval-seeds-start 25``. Other seeds need an explicit ``--docs-dir``, so that they cannot overwrite the
published prose, tables and figures. ``Frozen FB (z_r)`` rows are added to the tables when the evaluation has them.

No policy is rolled out. MF health of the sensor-expansion arms replays stored dataset transitions to
read sensor values. Tables are printed to stdout and spliced into the `<!-- BEGIN generated: name -->`
blocks of the report.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from generate import (
    ARMS,
    CHECKPOINTS,
    REPO_ROOT,
    SELECTION_SEEDS,
    TEN_SEEDS,
    add_seed_args,
    heldout_seeds,
    method_label,
)
from matplotlib.lines import Line2D

from zero_shot_rl.analysis.anfis_mf_constraints.build_report import splice, table
from zero_shot_rl.analysis.anfis_mf_constraints.metrics import run_record, summarize_health
from zero_shot_rl.analysis.anfis_mf_constraints.study import DOMAINS, Arm, Reference
from zero_shot_rl.analysis.latent_z_stability import load_latents_bundle
from zero_shot_rl.data.reference import collect_reference_set

ARTIFACTS = REPO_ROOT / "artifacts"
HELDOUT = ARTIFACTS / "anfis-mf-constraints" / "heldout_eval" / "merged"
LZS_REFERENCE = ARTIFACTS / "latent-z-stability" / "stage_a_s2_optibfm_anfis_rela_merged"
DOCS = REPO_ROOT / "docs" / "anfis-mf-constraints"
PUBLISHED_SEEDS = tuple(range(25, 45))
ZR_METHOD = "Frozen FB (z_r)"
FINAL_STEP = 800_000
NEW_ARMS = ("maze_4d_t3", "quadruped_4d_t3", "walker_5d_t3")
# existing arms re-audited on the same reference states, to prove the new health numbers are comparable
AUDIT_CONTROLS = ("walker_4d_t3", "quadruped_3d_t3", "maze_2d_t3")
METRICS = ("mean", "iqm", "cvar_20", "sigma_z", "sigma_e", "mean_pairwise_cos")
SUMMARY_FORMATS = tuple(zip(METRICS, (".1f", ".1f", ".1f", ".1f", ".1f", ".3f")))

CONTRASTS = (
    ("MF constraints", "bounded_3232", "unconstrained_3232"),
    ("Rule grid", "walker_4d_t2", "bounded_3232"),
    ("Rule grid", "walker_4d_t3", "bounded_3232"),
    ("Rule grid", "walker_4d_t3", "walker_4d_t2"),
    ("Rule grid", "quadruped_3d_t3", "quadruped_3d_t2"),
    ("Rule grid", "maze_2d_t3", "maze_2d_t2"),
    ("Consequent order", "walker_4d_t3_zero", "walker_4d_t3"),
    ("Consequent order", "walker_4d_t3_zero", "walker_4d_t2"),
    ("Sensor expansion", "maze_4d_t3", "maze_2d_t3"),
    ("Sensor expansion", "quadruped_4d_t3", "quadruped_3d_t3"),
    ("Sensor expansion", "walker_5d_t3", "walker_4d_t3"),
)

# display order of the ten-seed arms
TEN_SEED_ORDER = (
    "unconstrained_3232", "bounded_3232", "walker_4d_t2", "walker_4d_t3", "walker_4d_t3_zero", "walker_5d_t3",
    "quadruped_3d_t2", "quadruped_3d_t3", "quadruped_4d_t3",
    "maze_2d_t2", "maze_2d_t3", "maze_4d_t3",
)


def arm_table() -> dict:
    """label -> Arm, keyed by the eval method label, over every arm of the held-out manifests."""
    arms = {}
    for domain, entries in ARMS.items():
        for stage, directory, label, seeds in entries:
            path = f"{Path(stage).relative_to('artifacts')}/{directory}/ft{{seed}}"
            numbers = tuple(int(s[2:]) for s in seeds)
            arms[label] = Arm(directory, label, domain, "", numbers, path)
    return arms


ARM = arm_table()
THREE_SEED_ORDER = tuple(label for label in ARM if label not in TEN_SEED_ORDER)
ALL_ORDER = TEN_SEED_ORDER + THREE_SEED_ORDER


def recorded_eval_seeds(metadata: dict) -> tuple:
    """The eval seeds of a plain, merged (``shards``) or spliced eval directory; all parts must agree."""
    if "shards" in metadata:
        seeds = {recorded_eval_seeds(shard["metadata"]) for shard in metadata["shards"]}
    elif "override_metadata" in metadata:
        seeds = {recorded_eval_seeds(metadata["override_metadata"])}
    else:
        seeds = {tuple(metadata.get("eval_seeds", ()))}
    if len(seeds) != 1 or not next(iter(seeds)):
        raise ValueError(f"metadata.json does not record one set of eval seeds: {sorted(seeds)}")
    return seeds.pop()


def load_heldout(heldout: Path, seeds: tuple):
    """Per-seed domain means from the raw episodes, checked against the two summary CSVs.

    Returns the arm rows of the domain and per-task summaries separately from the ``Frozen FB (z_r)``
    rows (``None`` when the evaluation has none), whose method label repeats across domains.
    """
    recorded = recorded_eval_seeds(json.loads((heldout / "metadata.json").read_text()))
    if recorded != seeds:
        raise ValueError(f"{heldout}: metadata.json has eval seeds {recorded[0]}..{recorded[-1]}, expected "
                         f"{seeds[0]}..{seeds[-1]}; pass --eval-seeds-start/--num-eval-seeds")
    episodes = pd.read_csv(heldout / "eval_episodes.csv")
    if sorted(episodes.eval_seed.unique()) != list(seeds):
        raise ValueError(f"eval_episodes.csv does not hold exactly the held-out seeds {seeds[0]}..{seeds[-1]}")
    if episodes.duplicated(["domain", "method", "task", "latent_id", "eval_seed"]).any():
        raise ValueError("duplicate episode rows")
    domain_all = pd.read_csv(heldout / "summary" / "stability_domain_summary.csv")
    per_task_all = pd.read_csv(heldout / "summary" / "stability_per_task.csv")
    labels = [method_label(label, checkpoint) for label in ARM for checkpoint in CHECKPOINTS]
    domain = domain_all[domain_all.method.isin(labels)].set_index("method")
    per_task = per_task_all[per_task_all.method.isin(labels)]
    per_seed = {}
    for label, arm in ARM.items():
        for checkpoint in CHECKPOINTS:
            method = method_label(label, checkpoint)
            part = episodes[episodes.method == method]
            counts = part.groupby("latent_id").size()
            ids = [f"ft{s}" for s in arm.seeds]
            if list(counts.index) != ids or not (counts == len(seeds) * 4).all():
                raise ValueError(f"{method}: incomplete episodes")
            per_seed[label, checkpoint] = part.groupby("latent_id").episode_return.mean().to_numpy()
            if abs(per_seed[label, checkpoint].mean() - domain.loc[method, "mean"]) > 1e-8:
                raise ValueError(f"{method}: summary mean differs from the raw episodes")
            rows = per_task[per_task.method == method]
            for metric in METRICS:
                if abs(rows[metric].mean() - domain.loc[method, metric]) > 1e-8:
                    raise ValueError(f"{method}: {metric} differs between the two summary CSVs")
    return episodes, domain, per_task, per_seed, load_zr_rows(episodes, domain_all, per_task_all, seeds)


def load_zr_rows(episodes: pd.DataFrame, domain: pd.DataFrame, per_task: pd.DataFrame, seeds: tuple):
    """``(domain rows by domain, per-task rows by (domain, task))`` of ``Frozen FB (z_r)``, or ``None``."""
    part = episodes[episodes.method == ZR_METHOD]
    if part.empty:
        return None
    for name, spec in DOMAINS.items():
        rows = part[part.domain == name]
        counts = rows.groupby(["task", "latent_id"]).size()
        if rows.task.nunique() != len(spec.tasks) or not (counts == len(seeds)).all():
            raise ValueError(f"{ZR_METHOD} / {name}: incomplete episodes")
    return (domain[domain.method == ZR_METHOD].set_index("domain"),
            per_task[per_task.method == ZR_METHOD].set_index(["domain", "task"]))


def bootstrap(diff: np.ndarray, reps: int = 10_000) -> dict:
    """Mean of seed-paired differences with a 95% percentile bootstrap interval over finetune seeds."""
    rng = np.random.default_rng(0)
    boot = diff[rng.integers(0, len(diff), (reps, len(diff)))].mean(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(diff.mean()), "low": float(low), "high": float(high),
            "wins": int((diff > 0).sum()), "seeds": len(diff)}


def selection_gap(label: str, seeds: tuple) -> float:
    """`best - final` mean return on the selection episodes (seeds 5..24) that picked `best`."""
    arm = ARM[label]
    manifest = json.loads((Path(__file__).parent / f"{arm.domain}.json").read_text())
    selected = {(e["run_id"], e["task"]): e["selected_step"] for e in manifest
                if e["method"] == method_label(label, "best")}
    gaps = []
    for seed in arm.seeds:
        frame = pd.read_csv(arm.run_dir(ARTIFACTS, seed) / "eval_episodes.csv")
        if set(frame.episode_seed) & set(seeds):
            raise ValueError(f"{label}/ft{seed}: selection episodes overlap the held-out seeds")
        means = frame.groupby(["task", "step"])["return"].mean()
        for task in DOMAINS[arm.domain].tasks:
            gaps.append(means[task, selected[f"ft{seed}", task]] - means[task, FINAL_STEP])
    return float(np.mean(gaps))


def reference_states() -> dict:
    """domain -> (sensor values by name, backward embeddings) on the states of the earlier MF audit."""
    projection = ARTIFACTS / "posthoc-anfis-projection"
    out = {}

    with np.load(projection / "quadruped" / "reference.npz", allow_pickle=False) as data:
        names = ("torso_upright", "com_height", "torso_vel_x", "torso_speed")
        out["quadruped"] = (dict(zip(names, data["sensors"].T)), data["backward"])

    walker_sensors = (*DOMAINS["walker"].sensors, "com_vz")
    obs, features, _, _ = collect_reference_set(
        dataset_path=REPO_ROOT / "datasets" / "walker" / "rnd" / "dataset.npz", domain="walker",
        sensor_names=walker_sensors, tasks=DOMAINS["walker"].tasks, dataset_transitions=100_000,
        z_inference_steps=10_000, seed=42, discount=0.98, device=torch.device("cpu"),
    )
    with np.load(projection / "stage-a-optibfm" / "reference.npz", allow_pickle=False) as data:
        if not (np.allclose(features.numpy()[:, :4], data["sensors"], atol=1e-5)
                and np.allclose(obs.numpy(), data["obs"], atol=1e-5)):
            raise ValueError("replayed walker states differ from the states of the earlier MF audit")
        out["walker"] = (dict(zip(walker_sensors, features.numpy().T)), data["backward"])

    maze_arm = ARM["maze_2d_t3"]
    dataset = REPO_ROOT / "datasets" / "point_mass_maze" / "rnd" / "dataset.npz"
    with np.load(dataset, allow_pickle=True) as data:
        maze_obs = np.concatenate([data[name].item()["observation"][1:] for name in data.files])
    maze_obs = maze_obs[np.random.default_rng(42).choice(len(maze_obs), 10_000, replace=False)]
    from zero_shot_rl.agents.base import load_agent

    agent = load_agent(ARTIFACTS / "runs" / "fb" / "point_mass_maze-T6.5-zsrl-159" / "checkpoints" / "840000.pt",
                       torch.device("cpu"))
    with torch.no_grad():
        backward = agent.FB.backward_representation(torch.from_numpy(maze_obs).float()).numpy()
    out[maze_arm.domain] = (dict(zip(("pos_x", "pos_y", "vel_x", "vel_y"), maze_obs[:, :4].T)), backward)
    return out


def first_model(label: str):
    arm = ARM[label]
    return arm.load_model(ARTIFACTS, arm.seeds[0], DOMAINS[arm.domain].tasks[0])[0]


def mf_health() -> dict:
    """(label, checkpoint) -> pooled MF health; earlier arms come from mf_health.json."""
    saved = json.loads((ARTIFACTS / "anfis-mf-constraints" / "report_data" / "mf_health.json").read_text())
    states = reference_states()

    def audit(label: str, kind: str) -> dict:
        arm = ARM[label]
        sensors, backward = states[arm.domain]
        columns = np.stack([sensors[name] for name in first_model(label).sensor_names], axis=1)
        reference = Reference(torch.as_tensor(columns, dtype=torch.float32),
                              torch.as_tensor(backward, dtype=torch.float32), {})
        return summarize_health(arm, ARTIFACTS, reference, kind)

    out = {}
    for label, arm in ARM.items():
        for kind in CHECKPOINTS:
            if label in NEW_ARMS:
                out[label, kind] = audit(label, kind)
                continue
            group = "all_seeds" if label in TEN_SEED_ORDER else "stage2_3_seeds"
            out[label, kind] = saved[group][kind][arm.key]
            if label in AUDIT_CONTROLS:
                again = audit(label, kind)
                for key, value in out[label, kind].items():
                    if isinstance(value, float) and key != "z_reference_angle_deg" and abs(again[key] - value) > 1e-6:
                        raise ValueError(f"{label} {kind}: re-audit of {key} gives {again[key]}, saved {value}")
                print(f"MF audit control {label} ({kind}) reproduces mf_health.json")
    return out


def reproducibility(episodes: pd.DataFrame, heldout: Path) -> list:
    """Compare the arms this run shares with the latent-z-stability evaluation, episode by episode.

    Empty when that evaluation ran other eval seeds, since no episode is shared.
    """
    reference = pd.read_csv(LZS_REFERENCE / "eval_episodes.csv")
    if not set(episodes.eval_seed) <= set(reference.eval_seed):
        return []
    reference = reference[reference.method == "ANFIS (sep-CMA-ES)"]
    ref_z = load_latents_bundle(LZS_REFERENCE)
    new_z = load_latents_bundle(heldout)
    rows = []
    for domain, label in (("walker", "walker_4d_t3"), ("quadruped", "quadruped_3d_t3"),
                          ("point_mass_maze", "maze_2d_t3")):
        method = method_label(label, "best")
        keys = ["task", "latent_id", "eval_seed"]
        merged = episodes[episodes.method == method].merge(
            reference[reference.domain == domain], on=keys, suffixes=("_new", "_ref"), validate="one_to_one")
        expected = 40 * episodes.eval_seed.nunique()
        if len(merged) != expected:
            raise ValueError(f"{domain}: expected {expected} shared episodes, got {len(merged)}")
        z_new = {(k[3], k[4]): v for k, v in new_z.items() if k[0] == domain and k[2] == method}
        z_ref = {(k[3], k[4]): v for k, v in ref_z.items() if k[0] == domain and k[2] == "ANFIS (sep-CMA-ES)"}
        if set(z_new) != set(z_ref) or len(z_new) != 40:
            raise ValueError(f"{domain}: latent keys differ")
        diff = (merged.episode_return_new - merged.episode_return_ref).abs()
        rows.append({
            "domain": domain, "arm": label,
            "identical_latents": int(sum(np.array_equal(z_new[k], z_ref[k]) for k in z_new)),
            "identical_episodes": int((diff == 0).sum()), "episodes": len(merged),
            "max_abs_diff": float(diff.max()),
            "mean_new": float(merged.episode_return_new.mean()), "mean_ref": float(merged.episode_return_ref.mean()),
        })
    return rows


def arm_shapes() -> dict:
    out = {}
    for label in ARM:
        model = first_model(label)
        out[label] = {"rules": model.num_rules, "params": sum(p.numel() for p in model.parameters()),
                      "sensors": list(model.sensor_names)}
    return out


def run_provenance() -> list:
    records = []
    for label, arm in ARM.items():
        for seed in arm.seeds:
            record = run_record(arm, ARTIFACTS, seed)
            if not record["finished"]:
                raise ValueError(f"{label}/ft{seed} is unfinished")
            records.append({**record, "label": label})
    return records


DOMAIN_NAMES = {"walker": "Walker", "quadruped": "Quadruped", "point_mass_maze": "Maze"}


def domain_name(label: str) -> str:
    return DOMAIN_NAMES[ARM[label].domain]


def code(label: str) -> str:
    return f"`{label}`"


def interval(d: dict) -> str:
    return f"{d['mean']:+.1f} [{d['low']:+.1f}, {d['high']:+.1f}]"


def pair(values: dict, label: str, fmt) -> str:
    return " / ".join(fmt(values[label, kind]) for kind in CHECKPOINTS)


def details(summary: str, body: str) -> str:
    return f'<details markdown="1">\n<summary>{summary}</summary>\n\n{body}\n\n</details>'


def build_tables(domain, per_task, health, shapes, contrasts, checkpoint_gaps, repro, records, zr, seeds) -> dict:
    seed_span = f"{seeds[0]}..{seeds[-1]}"
    def metric(name, spec):
        values = {(label, kind): domain.loc[method_label(label, kind), name]
                  for label in ARM for kind in CHECKPOINTS}
        return lambda label: pair(values, label, lambda v: format(v, spec))

    def health_cell(key, spec, scale=1.0):
        return lambda label: pair(health, label, lambda h: format(scale * h[key], spec))

    cells = [metric("mean", ".1f"), metric("iqm", ".1f"), metric("cvar_20", ".1f"), metric("sigma_z", ".1f"),
             metric("sigma_e", ".1f"), metric("mean_pairwise_cos", ".3f"),
             health_cell("dead_rule_mean_frac", ".1f", 100)]
    blocks = {}
    blocks["summary"] = table(
        ["Domain", "Arm", "Rules", "Mean", "IQM", "CVaR-20%", r"$\hat{\sigma}_z$", r"$\hat{\sigma}_e$",
         r"$\overline{\cos}$", "Dead rules (%)"],
        [[domain_name(a), code(a), shapes[a]["rules"], *(cell(a) for cell in cells)] for a in TEN_SEED_ORDER]
        + [[DOMAIN_NAMES[dom], f"`{ZR_METHOD}`", "-",
            *(format(zr[0].loc[dom, name], fmt) for name, fmt in SUMMARY_FORMATS), "-"]
           for dom in DOMAINS if zr])

    def contrast_rows(group):
        return [[code(a), code(b), interval(contrasts[a, b, "best"]), f"{contrasts[a, b, 'best']['wins']}/10",
                 interval(contrasts[a, b, "final"]), f"{contrasts[a, b, 'final']['wins']}/10"]
                for g, a, b in CONTRASTS if g == group]

    contrast_head = ["Arm a", "Arm b", "`best`: a minus b [95% CI]", "Seeds a wins",
                     "final: a minus b [95% CI]", "Seeds a wins"]
    blocks["sensor_contrasts"] = table(contrast_head, contrast_rows("Sensor expansion"))
    blocks["contrasts"] = table(
        ["Contrast", *contrast_head],
        [[g, *row] for g in dict.fromkeys(c[0] for c in CONTRASTS) for row in contrast_rows(g)])

    blocks["checkpoint_gaps"] = table(
        ["Arm", "Held-out `best` minus final [95% CI]", "Seeds `best` wins",
         f"Same gap on selection seeds {SELECTION_SEEDS[0]}..{SELECTION_SEEDS[-1]}"],
        [[code(a), interval(d["heldout"]), f"{d['heldout']['wins']}/10", f"{d['selection']:+.1f}"]
         for a, d in checkpoint_gaps.items()])

    rows = []
    for a in ALL_ORDER:
        for kind in CHECKPOINTS:
            r = domain.loc[method_label(a, kind)]
            rows.append([domain_name(a), code(a), kind, len(ARM[a].seeds), shapes[a]["rules"], shapes[a]["params"],
                         f"{r['mean']:.1f}", f"{r['iqm']:.1f}", f"{r['cvar_20']:.1f}", f"{r['sigma_z']:.1f}",
                         f"{r['sigma_e']:.1f}", f"{r['mean_pairwise_cos']:.3f}"])
    for dom, spec in DOMAINS.items() if zr else ():
        rows.append([DOMAIN_NAMES[dom], f"`{ZR_METHOD}`", "-", int(zr[1].loc[(dom, spec.tasks[0]), "n_latents"]), "-", "-",
                     *(format(zr[0].loc[dom, name], fmt) for name, fmt in SUMMARY_FORMATS)])
    blocks["all_arms"] = details("All 17 arms, one row per checkpoint", table(
        ["Domain", "Arm", "Checkpoint", "Seeds", "Rules", "Params", "Mean", "IQM", "CVaR-20%",
         r"$\hat{\sigma}_z$", r"$\hat{\sigma}_e$", r"$\overline{\cos}$"], rows))

    rows = []
    for a in ALL_ORDER:
        for kind in CHECKPOINTS:
            h = health[a, kind]
            rows.append([code(a), kind, h["models"], f"{h['order_violations']} / {h['adjacent_pairs']}",
                         f"{100 * h['sigma_collapse_frac']:.1f}", f"{100 * h['sigma_blowup_frac']:.1f}",
                         f"{100 * h['dead_rule_frac']:.1f}", f"{100 * h['dead_rule_mean_frac']:.1f}",
                         f"{100 * h['effective_rule_frac']:.1f}", f"{h['coverage_p05']:.3f}"])
    blocks["health"] = details("MF health, pooled over seeds and tasks", table(
        ["Arm", "Checkpoint", "Models", "Order violations / pairs", r"Collapsed $\sigma$ (%)",
         r"Blown-up $\sigma$ (%)", "Dead, max firing (%)", "Dead, mean firing (%)", "Effective rules (%)",
         "Coverage p05"], rows))

    parts = []
    for dom, spec in DOMAINS.items():
        rows = []
        for task in spec.tasks:
            for a in (x for x in ALL_ORDER if ARM[x].domain == dom):
                part = per_task[per_task.task == task].set_index("method")
                values = []
                for name, fmt in SUMMARY_FORMATS:
                    values.append(" / ".join(format(part.loc[method_label(a, k), name], fmt) for k in CHECKPOINTS))
                rows.append([f"`{task}`", code(a), *values])
            if zr:
                rows.append([f"`{task}`", f"`{ZR_METHOD}`",
                             *(format(zr[1].loc[(dom, task), name], fmt) for name, fmt in SUMMARY_FORMATS)])
        parts.append(details(f"{spec.title}, per task (cells are `best` / final)", table(
            ["Task", "Arm", "Mean", "IQM", "CVaR-20%", r"$\hat{\sigma}_z$", r"$\hat{\sigma}_e$",
             r"$\overline{\cos}$"], rows)))
    blocks["per_task"] = "\n\n".join(parts)

    blocks["reproducibility"] = table(
        ["Domain", "Arm (`best`)", "Identical latents", "Identical episodes", "Largest episode gap",
         "Mean, this run", "Mean, `latent-z-stability`"],
        [[r["domain"], code(r["arm"]), f"{r['identical_latents']}/40",
          f"{r['identical_episodes']}/{r['episodes']}", f"{r['max_abs_diff']:.1f}", f"{r['mean_new']:.1f}",
          f"{r['mean_ref']:.1f}"] for r in repro]
    ) if repro else f"Not compared: `latent-z-stability` has no episodes on seeds {seed_span}."

    frame = pd.DataFrame(records)
    blocks["runs"] = table(
        ["Arm", "Run directory under `artifacts/anfis-mf-constraints/`", "Finished runs", "Training commit"],
        [[code(a), f"`{ARM[a].path.split('/', 1)[1].split('/ft')[0]}`", int((frame.label == a).sum()),
          ", ".join(f"`{c[:7]}`" for c in sorted(frame[frame.label == a].commit.unique()))] for a in ALL_ORDER])
    checkpoints = frame[["checkpoint", "checkpoint_sha256"]].drop_duplicates().values.tolist()
    blocks["checkpoints"] = table(["FB checkpoint", "SHA256"],
                                  [[f"`{c}`", f"`{s}`"] for c, s in sorted(checkpoints)])
    return blocks


DOMAIN_ARMS = {d: [a for a in TEN_SEED_ORDER if ARM[a].domain == d] for d in DOMAINS}
STYLE = {"best": {"marker": "o", "fill": True, "offset": -0.16}, "final": {"marker": "o", "fill": False,
                                                                             "offset": 0.16}}
COLORS = {"walker": "#1f77b4", "quadruped": "#2ca02c", "point_mass_maze": "#d62728"}


def save(figure, path: Path) -> None:
    figure.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(figure)


def overview_figure(domain, path: Path, seeds: tuple) -> None:
    ratios = [len(DOMAIN_ARMS[d]) + 1 for d in DOMAINS]
    figure, axes = plt.subplots(3, 3, figsize=(13, 9.5), gridspec_kw={"height_ratios": ratios},
                                layout="constrained")
    for row, (dom, spec) in enumerate(DOMAINS.items()):
        arms = DOMAIN_ARMS[dom]
        for column, series in enumerate(((("mean", "o"),), (("cvar_20", "o"),),
                                         (("sigma_z", "o"), ("sigma_e", "s")))):
            axis = axes[row][column]
            for i, label in enumerate(arms):
                for kind, style in STYLE.items():
                    for name, marker in series:
                        color = "#ff7f0e" if name == "sigma_e" else COLORS[dom]
                        axis.plot(domain.loc[method_label(label, kind), name], i + style["offset"], marker,
                                  color=color, markerfacecolor=color if style["fill"] else "white", markersize=7)
            axis.set_yticks(range(len(arms)), arms if column == 0 else [""] * len(arms))
            axis.set_ylim(len(arms) - 0.5, -0.5)
            axis.grid(axis="x", alpha=0.3)
            axis.margins(x=0.08)
        axes[row][0].set_ylabel(spec.title, fontweight="bold")
    for column, title in enumerate(("Mean return", "CVaR-20% (worst 2 of 10 seeds)",
                                    r"Spread: $\hat{\sigma}_z$ (circles), $\hat{\sigma}_e$ (squares)")):
        axes[0][column].set_title(title)
    handles = [Line2D([], [], marker="o", linestyle="", color="black", markerfacecolor=face, label=name)
               for name, face in (("best", "black"), ("final (800k)", "white"))]
    figure.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    figure.suptitle(f"Held-out seeds {seeds[0]}..{seeds[-1]}, 10 finetune seeds per arm "
                    "(each panel has its own x range)")
    save(figure, path)


def tradeoff_figure(domain, health, path: Path, seeds: tuple) -> None:
    short = {a: a.replace("walker_", "").replace("quadruped_", "").replace("maze_", "") for a in TEN_SEED_ORDER}
    figure, axes = plt.subplots(3, 2, figsize=(12, 12), layout="constrained")
    for row, (dom, spec) in enumerate(DOMAINS.items()):
        arms = DOMAIN_ARMS[dom]
        colors = plt.get_cmap("tab10")(range(len(arms)))
        panels = (
            (lambda a, k: (100 * health[a, k]["dead_rule_mean_frac"], domain.loc[method_label(a, k), "mean"])),
            (lambda a, k: (domain.loc[method_label(a, k), "sigma_z"],
                           domain.loc[method_label(a, k), "mean_pairwise_cos"])),
        )
        for column, point in enumerate(panels):
            axis = axes[row][column]
            for label, color in zip(arms, colors):
                points = {kind: point(label, kind) for kind in CHECKPOINTS}
                axis.plot(*zip(*points.values()), color=color, linewidth=0.8, alpha=0.5)
                for kind, xy in points.items():
                    axis.plot(*xy, "o", color=color, markerfacecolor=color if STYLE[kind]["fill"] else "white",
                              markersize=8, label=short[label] if kind == "best" else None)
            axis.grid(alpha=0.3)
            axis.margins(0.1)
        axes[row][0].set_ylabel(f"{spec.title}\nMean return", fontweight="bold")
        axes[row][1].set_ylabel(r"Latent cosine $\overline{\cos}$")
        axes[row][1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    axes[0][0].set_title("Return against dead rules")
    axes[0][1].set_title("Latent agreement against between-seed spread")
    axes[2][0].set_xlabel("Dead rules (%, mean firing below 0.001)")
    axes[2][1].set_xlabel(r"Between-seed return std $\hat{\sigma}_z$")
    figure.suptitle(f"Held-out seeds {seeds[0]}..{seeds[-1]}. Filled: best. Open: final (800k). "
                    "Axes differ by domain.")
    save(figure, path)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, help=f"default: {DOCS.relative_to(REPO_ROOT)} (published seeds only)")
    parser.add_argument("--heldout-dir", type=Path, default=HELDOUT, help="merged held-out eval directory")
    add_seed_args(parser)
    args = parser.parse_args()
    seeds = heldout_seeds(args.eval_seeds_start, args.num_eval_seeds)
    if args.docs_dir is None:
        if seeds != PUBLISHED_SEEDS:
            parser.error(f"seeds {seeds[0]}..{seeds[-1]} are not the published {PUBLISHED_SEEDS[0]}.."
                         f"{PUBLISHED_SEEDS[-1]}; pass --docs-dir to write elsewhere")
        args.docs_dir = DOCS

    episodes, domain, per_task, per_seed, zr = load_heldout(args.heldout_dir, seeds)
    contrasts = {}
    for _, a, b in CONTRASTS:
        if ARM[a].seeds != ARM[b].seeds or len(ARM[a].seeds) != len(TEN_SEEDS):
            raise ValueError(f"{a} and {b} are not paired ten-seed arms")
        for kind in CHECKPOINTS:
            contrasts[a, b, kind] = bootstrap(per_seed[a, kind] - per_seed[b, kind])
    checkpoint_gaps = {a: {"heldout": bootstrap(per_seed[a, "best"] - per_seed[a, "final"]),
                           "selection": selection_gap(a, seeds)} for a in TEN_SEED_ORDER}
    health = mf_health()
    shapes = arm_shapes()
    repro = reproducibility(episodes, args.heldout_dir)
    records = run_provenance()
    blocks = build_tables(domain, per_task, health, shapes, contrasts, checkpoint_gaps, repro, records, zr, seeds)

    figures = args.docs_dir / "figures"
    overview_figure(domain, figures / "fig7_heldout_ablation_overview.png", seeds)
    tradeoff_figure(domain, health, figures / "fig8_heldout_tradeoffs.png", seeds)

    payload = {
        "heldout_seeds": list(seeds),
        "domain_summary": {m: {k: float(domain.loc[m, k]) for k in METRICS} for m in domain.index},
        "per_seed_domain_mean": {method_label(*key): v.tolist() for key, v in per_seed.items()},
        "contrasts": [{"group": g, "a": a, "b": b, "checkpoint": k, **contrasts[a, b, k]}
                      for g, a, b in CONTRASTS for k in CHECKPOINTS],
        "best_minus_final": checkpoint_gaps,
        "mf_health": {method_label(*key): v for key, v in health.items()},
        "arm_shapes": shapes,
        "reproducibility": repro,
    }
    summary = args.heldout_dir / "summary" / "heldout_ablation_summary.json"
    summary.write_text(json.dumps(payload, indent=1) + "\n")

    for name, body in blocks.items():
        print(f"\n### {name}\n\n{body}")
    report = args.docs_dir / "heldout-ablation-report.md"
    if report.exists():
        splice(report, blocks)
    print(f"\nepisodes: {len(episodes)}, finished runs: {len(records)}, summary: {summary.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
