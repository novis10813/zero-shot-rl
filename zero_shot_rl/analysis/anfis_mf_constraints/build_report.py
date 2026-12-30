"""Regenerate every number, table and figure of docs/anfis-mf-constraints on CPU.

Run from the repo root:
    CUDA_VISIBLE_DEVICES="" uv run python -m zero_shot_rl.analysis.anfis_mf_constraints.build_report \
        --artifacts-root artifacts --datasets-root datasets --docs-dir docs/anfis-mf-constraints

Tables are written to `<out-data-dir>/snippets/` and spliced into the matching
`<!-- BEGIN generated: name -->` blocks of `<docs-dir>/report.md`.
"""

import json
import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from zero_shot_rl.analysis.anfis_mf_constraints import plots
from zero_shot_rl.analysis.anfis_mf_constraints.if_then import as_record, build_rule_table, markdown, terms_text
from zero_shot_rl.analysis.anfis_mf_constraints.metrics import (
    center_spread,
    median_seed,
    paired_difference,
    run_record,
    summarize_health,
    summarize_returns,
)
from zero_shot_rl.analysis.anfis_mf_constraints.study import (
    ARMS,
    DOMAINS,
    GRID_ARMS,
    LEGACY_ARMS,
    PILOT_ARMS,
    SEEDS3,
    load_reference,
)
from zero_shot_rl.utils import BASE_DIR

TEN_SEED_PILOT = ("unconstrained_gaussian", "constrained_bounded")
GRID_ORDER = ("unconstrained_gaussian", "walker_4d_t2", "constrained_bounded", "walker_4d_t3",
              "walker_4d_t3_zero", "quadruped_3d_t2", "quadruped_3d_t3", "maze_2d_t2", "maze_2d_t3")
MAZE_TARGETS = {"reach_top_left": (-0.15, 0.15), "reach_top_right": (0.15, 0.15)}

# (what differs, parameters searched, one-line verdict)
PILOT_NOTES = {
    "unconstrained_gaussian": ("free centers and widths", 200, "baseline, terms cross and rules die"),
    "frozen_mf": ("warm-start MFs, never searched", 180, "healthy, but slightly lower return"),
    "constrained_bounded": ("ordered centers inside data range", 200, "best 3-seed return, ordered"),
    "constrained_cumulative": ("ordered centers, free range", 200, "close second, ordered"),
    "constrained_bounded_sigbound": ("bounded centers, width not tied to spacing", 200, "ordered, wider overlap"),
    "constrained_cumulative_sigbound": ("cumulative, width not tied to spacing", 200, "lower return"),
    "constrained_cumulative_noscale": ("no smaller MF step size", 200, "lowest return, more dead rules"),
}
GRID_PARAMS = {"unconstrained_gaussian": (36, 200), "walker_4d_t2": (16, 96), "constrained_bounded": (36, 200),
               "walker_4d_t3": (81, 429), "walker_4d_t3_zero": (81, 105), "quadruped_3d_t2": (8, 44),
               "quadruped_3d_t3": (27, 126), "maze_2d_t2": (4, 20), "maze_2d_t3": (9, 39)}


def table(head: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def details(summary: str, body: str) -> str:
    return f'<details markdown="1">\n<summary>{summary}</summary>\n\n{body}\n\n</details>'


def interval(d: Dict[str, Any]) -> str:
    return f"{d['mean']:+.1f} [{d['low']:+.1f}, {d['high']:+.1f}]"


def grid_display(key: str, grid: str) -> str:
    if key == "unconstrained_gaussian":
        return f"{grid} unconstrained"
    if key == "walker_4d_t3_zero":
        return f"{grid} zero-order"
    return grid


def main_tables(returns3, returns, health3, health) -> Dict[str, str]:
    pilot = []
    for arm in PILOT_ARMS:
        r, h = returns3[arm.key], health3[arm.key]
        what, params, verdict = PILOT_NOTES[arm.key]
        pilot.append([arm.label, what, params, f"{r['final_iqm']:.1f}", f"{r['select_iqm']:.1f}",
                      h["order_violations"], pct(h["dead_rule_mean_frac"]), verdict])
    grids = []
    for key in GRID_ORDER:
        r, h = returns[key], health[key]
        rules, params = GRID_PARAMS[key]
        name = grid_display(key, r["grid"])
        grids.append([DOMAINS[r["domain"]].title, name, rules, params, f"{r['final_iqm']:.1f}",
                      f"{r['select_iqm']:.1f}", f"{r['per_seed_final_std']:.1f}", f"{r['zr_iqm']:.1f}",
                      pct(h["dead_rule_mean_frac"]), pct(h["effective_rule_frac"])])
    return {
        "main_stage2": table(["Arm", "What differs", "Params", "Final IQM", "Select IQM", "Order violations",
                              "Dead rules (%)", "Verdict"], pilot),
        "main_stage3": table(["Domain", "Grid", "Rules", "Params", "Final IQM", "Select IQM", "Seed std",
                              "Zero-shot IQM", "Dead rules (%)", "Effective rules (%)"], grids),
    }


def return_tables(returns3, returns, paired) -> Dict[str, str]:
    def per_task(summaries, keys, domain, names):
        tasks = DOMAINS[domain].tasks
        head = ["Arm", "Seeds", "Checkpoint", *tasks, "All-task IQM", "Per-seed final IQM, mean ± std"]
        rows = []
        for key, name in zip(keys, names):
            s = summaries[key]
            seeds = len(s["seeds"])
            rows.append([name, seeds, "final, 800k", *(f"{v:.1f}" for v in s["final_task_means"]),
                         f"{s['final_iqm']:.1f}", f"{s['per_seed_final_mean']:.1f} ± {s['per_seed_final_std']:.1f}"])
            rows.append([name, seeds, f"select, {s['select_step'] // 1000}k",
                         *(f"{v:.1f}" for v in s["select_task_means"]), f"{s['select_iqm']:.1f}", ""])
            rows.append([name, seeds, "zero-shot, step 0",
                         *(f"{v:.1f}" for v in s["zr_task_means"]), f"{s['zr_iqm']:.1f}", ""])
        return table(head, rows)

    def labels(keys, summaries):
        return [summaries[k]["label"] if k in {a.key for a in PILOT_ARMS} else summaries[k]["grid"] for k in keys]

    out = {}
    pilot_keys = [a.key for a in PILOT_ARMS]
    out["app_b_pilot"] = details("Stage 2, 3 seeds, per task",
                                 per_task(returns3, pilot_keys, "walker", labels(pilot_keys, returns3)))
    out["app_b_ten_seed"] = per_task(returns, list(TEN_SEED_PILOT), "walker",
                                     labels(TEN_SEED_PILOT, returns))
    for domain, keys in (("walker", ["walker_4d_t2", "walker_4d_t3", "walker_4d_t3_zero"]),
                         ("quadruped", ["quadruped_3d_t2", "quadruped_3d_t3"]),
                         ("point_mass_maze", ["maze_2d_t2", "maze_2d_t3"])):
        out[f"app_b_{domain}"] = per_task(returns, keys, domain, [grid_display(k, returns[k]["grid"]) for k in keys])
        key = f"legacy_{domain}"
        out[f"app_a_legacy_{domain}"] = per_task(returns, [key], domain, ["legacy T6.5, DiCOS CPU"])
    out["app_b_paired"] = table(
        ["Comparison (a minus b)", "Seeds", "Mean difference [95% CI]", "Seeds where a wins"],
        [[name, d["seeds"], interval(d), d["wins"]] for name, d in paired.items()],
    )
    return out


def center_table(artifacts: Path) -> str:
    """Seed-to-seed spread of the Walker walk centers, unconstrained against constrained."""
    free = center_spread(ARMS["unconstrained_gaussian"], artifacts, "walk")
    bounded = center_spread(ARMS["constrained_bounded"], artifacts, "walk")
    rows = [
        [f"`{a['sensor']}`", a["rank"] + 1, f"{a['median']:.3g}", f"{a['std']:.3g}", f"{b['median']:.3g}",
         f"{b['std']:.3g}"]
        for a, b in zip(free, bounded)
    ]
    return table(["Sensor", "Term (low to high)", "Unconstrained median", "Unconstrained std",
                  "Constrained median", "Constrained std"], rows)


def health_table(health3, health) -> str:
    head = ["Arm", "Seeds", "Models", "Order violations / pairs", "Collapsed σ (%)", "Blown-up σ (%)",
            "Dead, max firing (%)", "Dead, mean firing (%)", "Effective rules (%)", "Coverage p05",
            "Latent angle to run (deg)"]
    head = [h.replace("σ", r"$\sigma$") for h in head]
    entries = [(a.label, 3, health3[a.key]) for a in PILOT_ARMS]
    entries += [(health_name(k), 10, health[k]) for k in GRID_ORDER]
    rows = [
        [name, seeds, h["models"], f"{h['order_violations']} / {h['adjacent_pairs']}", pct(h["sigma_collapse_frac"]),
         pct(h["sigma_blowup_frac"]), pct(h["dead_rule_frac"]), pct(h["dead_rule_mean_frac"]),
         pct(h["effective_rule_frac"]), f"{h['coverage_p05']:.3f}", f"{h['z_reference_angle_deg']:.1f}"]
        for name, seeds, h in entries
    ]
    return details("Membership health, pooled over seeds and tasks", table(head, rows))


def health_name(key: str) -> str:
    arm = ARMS[key]
    if key in TEN_SEED_PILOT:
        return f"{arm.label}, 3,2,3,2"
    return f"{DOMAINS[arm.domain].title} {grid_display(key, arm.grid)}"


def rule_tables(returns, artifacts: Path, references) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
    built: Dict[str, Any] = {}
    records: Dict[str, Any] = {}

    def get(key: str, task: str):
        name = f"{key}/{task}"
        if name not in built:
            arm = ARMS[key]
            seed = median_seed(returns[key], task)
            model, _ = arm.load_model(artifacts, seed, task)
            ref = references[arm.domain]
            built[name] = (build_rule_table(model, ref.sensors, ref.backward), seed)
            records[name] = {"seed": seed, **as_record(built[name][0])}
        return built[name]

    def section(title: str, key: str, task: str, top: int = 0, wrap: bool = False) -> str:
        t, seed = get(key, task)
        which = f"top {top} of {len(t.rules)} rules" if top else f"all {len(t.rules)} rules"
        body = f"{terms_text(t)}\n\n{markdown(t, top=top)}"
        head = (f"**{title}**, task {task}, median seed {seed}, {which}. "
                f"Maximum reconstruction error {t.recon_error:.1e}.")
        return f"{head}\n\n{details('Show terms and rules', body) if wrap else body}"

    walker_tasks = DOMAINS["walker"].tasks
    quad_tasks = DOMAINS["quadruped"].tasks
    blocks = {
        "app_c1": "\n\n".join([
            section("Unconstrained 3,2,3,2", "unconstrained_gaussian", "walk", top=8, wrap=True),
            section("Constrained bounded 3,2,3,2", "constrained_bounded", "walk", top=8, wrap=True),
        ]),
        "app_c2": "\n\n".join(
            [section("Constrained bounded 3,2,3,2", "constrained_bounded", task, top=5, wrap=True)
             for task in walker_tasks]
            + [section("Constrained bounded 2,2,2,2", "walker_4d_t2", "walk", wrap=True)]
        ),
        "app_c3": "\n\n".join(
            [section("Quadruped 2,2,2", "quadruped_3d_t2", task, wrap=True) for task in quad_tasks]
            + [section("Quadruped 3,3,3", "quadruped_3d_t3", task, top=5, wrap=True) for task in quad_tasks]
        ),
        "app_c4": "\n\n".join(
            section(f"Maze {grid}", key, task, wrap=True)
            for grid, key in (("2,2", "maze_2d_t2"), ("3,3", "maze_2d_t3"))
            for task in MAZE_TARGETS
        ),
    }
    for block, key, task in (
        ("main_rules_unconstrained", "unconstrained_gaussian", "walk"),
        ("main_rules_constrained", "constrained_bounded", "walk"),
        ("main_rules_maze", "maze_2d_t3", "reach_top_left"),
    ):
        t, _ = get(key, task)
        blocks[block] = markdown(t, top=4, ranges=False)
    return blocks, records, {name: (t.recon_error, t.float32_gap) for name, (t, _) in built.items()}


def run_tables(records: List[Dict[str, Any]]) -> Dict[str, str]:
    frame = pd.DataFrame(records)
    rows = []
    for key in [a.key for a in PILOT_ARMS + GRID_ARMS]:
        part = frame[frame.arm == key]
        expected = len(ARMS[key].seeds)
        finished = int(part.finished.sum())
        rows.append([f"`{key}`", finished, 0, expected - finished, expected,
                     ", ".join(f"`{c[:7]}`" for c in sorted(part.commit.unique()))])
    rows.append(["total", int(frame.finished.sum()), 0, len(frame) - int(frame.finished.sum()), len(frame), ""])
    checkpoints = frame[["checkpoint", "checkpoint_sha256"]].drop_duplicates().values.tolist()
    return {
        "app_d_runs": table(["Arm", "finished", "running", "missing", "expected", "Code commit"], rows),
        "app_d_checkpoints": table(["FB checkpoint", "SHA256"],
                                   [[f"`{c}`", f"`{s}`"] for c, s in sorted(checkpoints)]),
    }


def draw_figures(figures: Path, artifacts: Path, references, returns3, returns, health3, health) -> List[str]:
    figures.mkdir(parents=True, exist_ok=True)
    walker = references["walker"]

    def models(key, task):
        return [ARMS[key].load_model(artifacts, seed, task)[0] for seed in ARMS[key].seeds]

    def median(key, task):
        seed = median_seed(returns[key], task)
        return ARMS[key].load_model(artifacts, seed, task)[0], seed

    plots.pilot_pareto(figures / "fig1_stage2_ablation_pareto.png", returns3, health3,
                       {key: returns[key] for key in TEN_SEED_PILOT})
    plots.before_after(
        figures / "fig2_walker_mf_before_after.png",
        [(title, *median(key, "walk"), key != "unconstrained_gaussian")
         for title, key in (("unconstrained", "unconstrained_gaussian"), ("constrained", "constrained_bounded"))],
        walker, "walk")
    plots.seed_consistency(
        figures / "fig3_walker_mf_10seed_consistency.png",
        [("unconstrained", models("unconstrained_gaussian", "walk")),
         ("constrained", models("constrained_bounded", "walk"))],
        walker, "walk")
    plots.domain_gallery(figures / "fig4_multidomain_mf_t3.png", [
        ("Walker 3,3,3,3, walk", models("walker_4d_t3", "walk"), walker),
        ("Quadruped 3,3,3, roll", models("quadruped_3d_t3", "roll"), references["quadruped"]),
        ("Maze 3,3, reach_top_left", models("maze_2d_t3", "reach_top_left"), references["point_mass_maze"]),
    ])
    plots.grid_summary(figures / "fig5_stage3_rule_grid_summary.png", returns, health)
    plots.maze_rule_map(figures / "fig6_maze_2d_rule_map.png",
                        [(task, *median("maze_2d_t3", task), target) for task, target in MAZE_TARGETS.items()])
    return sorted(p.name for p in figures.glob("*.png"))


def splice(report: Path, blocks: Dict[str, str]) -> None:
    """Replace the body of every generated block of the report; every marker must have a table."""
    text = report.read_text()
    names = re.findall(r"<!-- BEGIN generated: (\w+) -->", text)
    missing = sorted(set(names) - set(blocks))
    if missing:
        raise ValueError(f"{report} asks for unknown blocks {missing}")
    for name in names:
        pattern = re.compile(rf"(<!-- BEGIN generated: {name} -->\n).*?(<!-- END generated: {name} -->)", re.DOTALL)
        text, count = pattern.subn(lambda m, body=blocks[name]: f"{m.group(1)}\n{body}\n\n{m.group(2)}", text)
        if count != 1:
            raise ValueError(f"{report}: block {name} is not a single BEGIN/END pair")
    report.write_text(text)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, default=BASE_DIR / "artifacts")
    parser.add_argument("--datasets-root", type=Path, default=BASE_DIR / "datasets")
    parser.add_argument("--docs-dir", type=Path, default=BASE_DIR / "docs" / "anfis-mf-constraints")
    parser.add_argument("--out-data-dir", type=Path, default=None,
                        help="default: <artifacts-root>/anfis-mf-constraints/report_data")
    args = parser.parse_args()
    artifacts = args.artifacts_root
    out = args.out_data_dir or artifacts / "anfis-mf-constraints" / "report_data"
    (out / "snippets").mkdir(parents=True, exist_ok=True)

    references = {domain: load_reference(domain, artifacts, args.datasets_root) for domain in DOMAINS}
    records = [run_record(arm, artifacts, seed) for arm in PILOT_ARMS + GRID_ARMS for seed in arm.seeds]
    unfinished = [f"{r['arm']}/ft{r['seed']}" for r in records if not r["finished"]]
    if unfinished:
        raise SystemExit(f"unfinished runs: {unfinished}")

    returns3 = {a.key: summarize_returns(a, artifacts, SEEDS3) for a in PILOT_ARMS}
    returns = {k: summarize_returns(ARMS[k], artifacts) for k in GRID_ORDER + tuple(a.key for a in LEGACY_ARMS)}

    health = {}
    health3 = {}
    for kind in ("final", "best"):
        health3[kind] = {a.key: summarize_health(a, artifacts, references[a.domain], kind, SEEDS3) for a in PILOT_ARMS}
        health[kind] = {k: summarize_health(ARMS[k], artifacts, references[ARMS[k].domain], kind) for k in GRID_ORDER}

    paired = {f"{a.label} - unconstrained, 3 seeds":
              paired_difference(returns3[a.key], returns3["unconstrained_gaussian"]) for a in PILOT_ARMS[1:]}
    for name, a, b in (
        ("bounded centers - unconstrained, 10 seeds", "constrained_bounded", "unconstrained_gaussian"),
        ("Walker 2,2,2,2 - 3,2,3,2", "walker_4d_t2", "constrained_bounded"),
        ("Walker 3,3,3,3 - 3,2,3,2", "walker_4d_t3", "constrained_bounded"),
        ("Walker 3,3,3,3 zero-order - first-order", "walker_4d_t3_zero", "walker_4d_t3"),
        ("Walker 3,3,3,3 zero-order - 2,2,2,2", "walker_4d_t3_zero", "walker_4d_t2"),
        ("Quadruped 3,3,3 - 2,2,2", "quadruped_3d_t3", "quadruped_3d_t2"),
        ("Maze 3,3 - 2,2", "maze_2d_t3", "maze_2d_t2"),
    ):
        paired[name] = paired_difference(returns[a], returns[b])

    blocks = main_tables(returns3, returns, health3["final"], health["final"])
    blocks.update(return_tables(returns3, returns, paired))
    blocks["app_b_health_final"] = health_table(health3["final"], health["final"])
    blocks["app_b_health_best"] = health_table(health3["best"], health["best"])
    blocks["app_b_centers"] = center_table(artifacts)
    rule_blocks, rule_records, errors = rule_tables(returns, artifacts, references)
    blocks.update(rule_blocks)
    blocks.update(run_tables(records))
    figures = draw_figures(args.docs_dir / "figures", artifacts, references, returns3, returns,
                           health3["final"], health["final"])

    worst = max(e for e, _ in errors.values())
    gap = max(g for _, g in errors.values())
    for filename, payload in (
        ("returns.json", {"stage2_3_seeds": returns3, "all_seeds": returns, "paired": paired}),
        ("mf_health.json", {"stage2_3_seeds": health3, "all_seeds": health}),
        ("rule_tables.json", rule_records),
        ("sources.json", {d: r.sources for d, r in references.items()}),
    ):
        (out / filename).write_text(json.dumps(payload, indent=1))
    pd.DataFrame(records).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(list(returns3.values())).to_csv(out / "returns_stage2_3_seeds.csv", index=False)
    pd.DataFrame(list(returns.values())).to_csv(out / "returns_all_seeds.csv", index=False)
    pd.DataFrame([h for by_kind in health.values() for h in by_kind.values()]).to_csv(
        out / "mf_health_all_seeds.csv", index=False)
    pd.DataFrame([h for by_kind in health3.values() for h in by_kind.values()]).to_csv(
        out / "mf_health_stage2_3_seeds.csv", index=False)
    for name, body in blocks.items():
        (out / "snippets" / f"{name}.md").write_text(body + "\n")

    report = args.docs_dir / "report.md"
    if report.exists():
        splice(report, blocks)

    print(f"runs finished: {sum(r['finished'] for r in records)}/{len(records)}")
    print(f"IF-THEN tables: {len(errors)}, max reconstruction error {worst:.2e} (float64 model), "
          f"max float32 forward gap {gap:.2e}")
    print(f"figures: {', '.join(figures)}")
    print(f"data: {out}")
    if worst >= 1e-5:
        raise SystemExit("reconstruction error is not below 1e-5")


if __name__ == "__main__":
    main()
