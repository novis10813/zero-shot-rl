"""Regenerate every number, table and figure of docs/anfis-semantic-viz/report.md from the stored rollouts.

``--check`` runs the whole pipeline twice and fails unless every csv and markdown output is byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib

from zero_shot_rl.analysis.anfis_semantic_viz import export_docs, phase2_report, phase3_build, phase4_figures, phase5_figures


def run() -> None:
    phase2_report.main()
    phase3_build.main()
    phase4_figures.main()
    phase5_figures.main()
    export_docs.main()


def digest() -> dict:
    out = {}
    for sub in ("results", "tables"):
        for p in sorted((export_docs.DOCS / sub).iterdir()):
            out[f"{sub}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    run()
    if args.check:
        first = digest()
        run()
        second = digest()
        diff = [k for k in first if first[k] != second[k]]
        print(f"rerun check: {len(first)} files, {len(diff)} differ {diff}")
        if diff:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
