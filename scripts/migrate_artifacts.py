"""One-off migration of artifacts/ to the run-directory layout (restructure step 4).

Every loadable FB / soft FB training run moves to artifacts/runs/<algo>/<name>/ with a run.json
(config from the checkpoint's constructor arguments, the source path and per-checkpoint sha256)
and its output.log. Directories listed in DELETE are removed afterwards. Everything else stays,
including the T6.x experiment records.
artifacts/runs/MIGRATION.json maps every old checkpoint path to its new one.

    uv run python scripts/migrate_artifacts.py            # dry run: print the plan
    uv run python scripts/migrate_artifacts.py --apply    # move, then delete
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

from zero_shot_rl.agents.base import _resolve_class_path
from zero_shot_rl.runs import RUN_FILE

ROOT = Path("artifacts")
DOMAINS = {24: "walker", 78: "quadruped", 4: "point_mass_maze"}
# Each FB training run to keep: (source directory, name). Steps are the checkpoint file names.
# FB runs of experiments before T4.1.3.1 (T01, T04, T3.2.1) are deleted with their directories.
RUNS = [
    ("T4.1.3.1-residual-soft-q/zero-shot-rl-296/local-run-Y-11-12-09-01-22", "T4.1.3.1-zsrl-296"),
    ("T4.1.3.1-residual-soft-q/zero-shot-rl-297/local-run-Y-11-12-09-01-26", "T4.1.3.1-zsrl-297"),
    ("T4.1.3.1-residual-soft-q/zero-shot-rl-298/local-run-Y-11-12-09-01-33", "T4.1.3.1-zsrl-298"),
    ("T4.1.3.1-residual-soft-q/zero-shot-rl-299/local-run-Y-11-12-09-01-40", "T4.1.3.1-zsrl-299"),
    ("T4.1.3.1-residual-soft-q/zero-shot-rl-300/local-run-Y-11-12-09-01-46", "T4.1.3.1-zsrl-300"),
    *[(f"T4.1.3.1-residual-soft-q/zero-shot-rl-{k}", f"T4.1.3.1-zsrl-{k}") for k in range(302, 308)],
]
RUNS += [(str(p.relative_to(ROOT)), f"T6.5-zsrl-{p.parent.name.split('-')[-1].split('_')[0]}")
         for p in sorted((ROOT / "T6.5-more-env").glob("zero-shot-rl-1[56][0-9]_idlab1/local-run-*"))]
# Copies of a checkpoint that also lives in a migrated run: old path -> the run copy.
DUPLICATES = {
    "T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt":
        "T4.1.3.1-residual-soft-q/zero-shot-rl-297/local-run-Y-11-12-09-01-26/660000.pt",
}
DELETE = [
    "T01-fb-reproduction", "T04-mcfb-pessimism", "T05-opt-to-pessi", "T06-latent-switching",
    "T07-fb-trajectories", "T3.2-ood-robustness", "T3.2.1-latent-rotation", "T3.3.1-action-evaluation",
    "T4.1-optimistic-task-inference", "T4.1.2-dynamic-shift-detection",
    "T4.1.2.1-action-conditioned-detection", "T4.1.2.2-conditioned-vae",
    "T4.1.3.0-online-value-correction", "T4.1.3.1-residual-soft-q", "T4.1.3.2-fb-aa",
    "T5.2-action-saturation",
    *[f"T6.5-more-env/zero-shot-rl-{k}_idlab1" for k in range(152, 162)],
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan_run(source: Path, name: str) -> dict:
    checkpoints = sorted((p for p in source.glob("*.pt") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if not checkpoints:
        raise ValueError(f"{source}: no <step>.pt checkpoints")
    blob = torch.load(checkpoints[-1], map_location="cpu", weights_only=True, mmap=True)
    cls = _resolve_class_path(blob["class"]).rpartition(".")[2]
    algo = {"FB": "fb", "SoftFB": "soft_fb"}[cls]
    domain = DOMAINS[blob["init_kwargs"]["observation_length"]]
    log = source / "output.log" if (source / "output.log").exists() else source.parent / "output.log"
    return {"source": source, "target": ROOT / "runs" / algo / f"{domain}-{name}", "algo": algo,
            "init_kwargs": blob["init_kwargs"], "checkpoints": checkpoints, "log": log if log.exists() else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    plans = [plan_run(ROOT / src, name) for src, name in RUNS]
    moved = sum(len(p["checkpoints"]) for p in plans)
    for p in plans:
        steps = [int(c.stem) for c in p["checkpoints"]]
        print(f"move {p['source']} -> {p['target']}  ({len(steps)} checkpoints, steps {steps[0]}..{steps[-1]})")
    moving = {c for p in plans for c in p["checkpoints"]}
    total = 0
    for d in DELETE:
        size = sum(f.stat().st_size for f in (ROOT / d).rglob("*") if f.is_file() and f not in moving)
        total += size
        print(f"delete {ROOT / d}  ({size / 1e9:.2f} GB after the moves)")
    print(f"deleting {total / 1e9:.1f} GB")
    print(f"{len(plans)} runs, {moved} checkpoints to move; {len(DELETE)} directories to delete")
    if not args.apply:
        return

    mapping = {}
    for p in plans:
        target = p["target"]
        (target / "checkpoints").mkdir(parents=True)
        hashes = {}
        for c in p["checkpoints"]:
            hashes[c.stem] = sha256(c)
            new = target / "checkpoints" / c.name
            shutil.move(str(c), new)
            if sha256(new) != hashes[c.stem]:
                raise RuntimeError(f"hash changed while moving {c}")
            mapping[str(c)] = str(new)
        if p["log"] is not None:
            shutil.copy2(p["log"], target / "legacy_output.log")
        info = {
            "kind": f"train/{p['algo']}",
            "created": None,
            "argv": None,
            "git": None,
            "config": p["init_kwargs"],
            "migrated_from": str(p["source"]),
            "migrated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "checkpoint_sha256": hashes,
        }
        (target / RUN_FILE).write_text(json.dumps(info, indent=2, default=str) + "\n")
    for old, run_copy in DUPLICATES.items():
        mapping[str(ROOT / old)] = mapping[str(ROOT / run_copy)]
    (ROOT / "runs" / "MIGRATION.json").write_text(json.dumps(mapping, indent=1) + "\n")
    for d in DELETE:
        shutil.rmtree(ROOT / d)
    print("done")


if __name__ == "__main__":
    main()
