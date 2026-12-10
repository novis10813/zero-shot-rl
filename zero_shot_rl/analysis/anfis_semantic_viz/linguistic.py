"""Linguistic form of the 4-sensor ANFIS rules: "IF height is HIGH AND ... THEN ...".

Terms are named by center rank (LOW / MID / HIGH for three terms, LOW / HIGH for two). With Cartesian rules,
rule strength softmax(sum_i log mu_i / T) equals the product over sensors of the per-sensor term weights
p_i,t(x_i) = softmax_t(log mu_i,t(x_i) / T), so a condition "sensor is TERM" is judged by p, not by the
absolute membership. On a task's rollout states under z_ft, a term "wins" a state when it has the largest p of
its sensor (so the shares of one sensor sum to 1); a term is
  ANY     when it wins in at least ANY_SHARE of the states (the condition is always met; it is left out of IF),
  RARE    when it wins in at most RARE_SHARE of the states (the condition is almost never met).
THEN terms whose slope times the visited 5th-95th percentile range is below THEN_MIN output units are left out.
ANY_SHARE, RARE_SHARE and THEN_MIN are working choices, not derived from data.

    PYTHONPATH=. uv run python -m zero_shot_rl.analysis.anfis_semantic_viz.linguistic
"""

from __future__ import annotations

import csv
from typing import Dict, List, Sequence

import numpy as np

from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, SENSORS, TASKS, anfis_ckpt
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout
from zero_shot_rl.analysis.anfis_semantic_viz.rule_meanings import MEANINGS
from zero_shot_rl.analysis.anfis_semantic_viz.states import rollout_files
from zero_shot_rl.analysis.anfis_semantic_viz.table import _physical_terms  # pylint: disable=protected-access
from zero_shot_rl.latent.anfis import load_anfis

ANY_SHARE = 0.95
RARE_SHARE = 0.05
THEN_MIN = 0.1
SHORT = {"torso_height": "height", "torso_upright": "upright", "horizontal_velocity": "velocity", "angmomentum": "angmom"}
NAMES = {2: ("LOW", "HIGH"), 3: ("LOW", "MID", "HIGH")}
DOCS = "docs/anfis-semantic-viz"
VIDEOS = ARTIFACT_ROOT / "anfis-semantic-viz" / "ablation_videos" / "summary.csv"


def term_weights(x: np.ndarray, centers: Sequence[float], sigmas: Sequence[float], temperature: float) -> np.ndarray:
    """p[n, t] = softmax_t(log mu_t(x_n) / T) for Gaussian terms in physical units."""
    c, s = np.asarray(centers, dtype=np.float64), np.asarray(sigmas, dtype=np.float64)
    logit = -0.5 * ((np.asarray(x, dtype=np.float64)[:, None] - c) / s) ** 2 / temperature
    logit -= logit.max(1, keepdims=True)
    e = np.exp(logit)
    return e / e.sum(1, keepdims=True)


def term_labels(x: np.ndarray, centers: Sequence[float], sigmas: Sequence[float], temperature: float) -> List[Dict]:
    """One entry per term in center order: name, share of states it wins, status (ANY / RARE / '')."""
    p = term_weights(x, centers, sigmas, temperature)
    names = NAMES[len(centers)]
    out = []
    for rank, t in enumerate(np.argsort(centers)):
        share = float((p.argmax(1) == t).mean())
        status = "ANY" if share >= ANY_SHARE else "RARE" if share <= RARE_SHARE else ""
        out.append({"name": names[rank], "status": status, "share": share,
                    "center": float(centers[t]), "sigma": float(sigmas[t])})
    return out


def rule_sentence(rank_tuple: str, labels: List[List[Dict]]) -> str:
    parts = []
    for i, r in enumerate(int(x) for x in rank_tuple.split("-")):
        term = labels[i][r]
        if term["status"] == "ANY":
            continue
        rare = " (rarely met)" if term["status"] == "RARE" else ""
        parts.append(f"{SHORT[SENSORS[i]]} is **{term['name']}**{rare}")
    return " AND ".join(parts) if parts else "(always)"


def then_sentence(row: Dict[str, str], ranges: np.ndarray) -> str:
    terms = []
    for i, name in enumerate(SENSORS):
        slope = float(row[f"{name}_slope"])
        if abs(slope) * ranges[i] >= THEN_MIN:
            terms.append(f"{slope:+.2g}·{SHORT[name]}")
    return " ".join(terms) + f" {float(row['intercept']):+.2f}"


def task_markdown(task: str, removed: Dict[str, str]) -> str:
    model, _ = load_anfis(anfis_ckpt(task, ANALYZED_SEED))
    centers, sigmas, _, _, _ = _physical_terms(model)
    sensors = np.concatenate([load_rollout(p)[0]["sensors"].reshape(-1, len(SENSORS)) for p in rollout_files(task, "zft")])
    lo, hi = np.percentile(sensors, 5, axis=0), np.percentile(sensors, 95, axis=0)
    labels = [term_labels(sensors[:, i], centers[i], sigmas[i], model.temperature) for i in range(len(SENSORS))]
    rows = list(csv.DictReader(open(f"{DOCS}/tables/{task}_zft_s{ANALYZED_SEED}.csv")))
    picked = [r for i, r in enumerate(rows) if i < 3 or r["rank_tuple"] in removed]

    lines = [f"**{task}**", "", "Terms (share of rollout states in which the term wins its sensor):", ""]
    for i, name in enumerate(SENSORS):
        terms = ", ".join(
            f"{t['name']} = {t['center']:.3g} ± {t['sigma']:.3g}, {t['share']:.0%}" + (f" ({t['status']})" if t["status"] else "")
            for t in labels[i]
        )
        lines.append(f"- `{SHORT[name]}` (visited {lo[i]:.3g} to {hi[i]:.3g}): {terms}")
    lines += ["", "| Rule | IF | THEN output = | What the rule means |", "|---|---|---|---|"]
    for i, r in enumerate(rows):
        if r not in picked:
            continue
        name, meaning = MEANINGS[(task, r["rank_tuple"])]
        stats = [f"importance rank {i + 1} on rollout states"]
        if r["rank_tuple"] in removed:
            stats.append(removed[r["rank_tuple"]])
        lines.append(
            f"| **{name}** (`{r['rank_tuple']}`) | IF {rule_sentence(r['rank_tuple'], labels)} | "
            f"{then_sentence(r, hi - lo)} | {meaning} ({'; '.join(stats)}) |"
        )
    return "\n".join(lines)


def main() -> None:
    removed: Dict[str, Dict[str, str]] = {t: {} for t in TASKS}
    for r in csv.DictReader(open(VIDEOS)):
        if r["removed_rule"]:
            which = "1st" if r["variant"] == "minus_rule1" else "2nd"
            removed[r["task"]][r["removed_rule"]] = f"removed in video ({which}): mean return {r['mean_return_5_jittered_z']}"
    print("\n\n".join(task_markdown(t, removed[t]) for t in TASKS))


if __name__ == "__main__":
    main()
