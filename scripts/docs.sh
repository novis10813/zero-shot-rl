#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

usage() {
  echo "Usage: $0 {build|serve} [extra mkdocs args...]" >&2
  echo "  build: stage docs/ + frozen tasks/*/REPORT.md (with figures/) and build site/." >&2
  echo "  serve: stage and serve locally (default 127.0.0.1:8000)." >&2
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

cmd="$1"
shift
case "$cmd" in
  build|serve) ;;
  -h|--help) usage; exit 0 ;;
  *) echo "Error: unknown command: $cmd" >&2; usage; exit 2 ;;
esac

STAGE_DIR="$REPO_ROOT/.mkdocs_stage"
python3 - "$REPO_ROOT" "$STAGE_DIR" << 'STAGE_PY'
import re
import shutil
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]).resolve()
stage_docs = stage / "docs"

if stage.exists():
    shutil.rmtree(stage)
stage_docs.mkdir(parents=True)

# Symlink top-level entries from docs/ into .mkdocs_stage/docs/
docs_src = repo / "docs"
for entry in sorted(docs_src.iterdir()):
    (stage_docs / entry.name).symlink_to(entry.resolve())

# Collect active task folders under docs/ (any dir with .md files, excluding assets/javascripts/stylesheets/legacy)
skip_doc_dirs = {"javascripts", "stylesheets", "assets", "legacy"}
task_nav = []
for d in sorted(docs_src.iterdir()):
    if not d.is_dir() or d.name in skip_doc_dirs:
        continue
    mds = sorted(p for p in d.glob("*.md"))
    if not mds:
        continue
    ordered = []
    idx = d / "index.md"
    if idx.exists():
        ordered.append(f"{d.name}/index.md")
    for p in mds:
        if p.name != "index.md":
            ordered.append(f"{d.name}/{p.name}")
    task_nav.append((d.name, ordered))

# Stage frozen tasks/*/REPORT.md + figures/ via symlinks
def task_sort_key(name: str):
    m = re.match(r"^T(\d+(?:\.\d+)*)", name)
    if not m:
        return ((999,), name)
    parts = tuple(int(x) for x in m.group(1).split("."))
    leading_zero = 0 if m.group(1).startswith("0") else 1
    return ((leading_zero,) + parts, name)

legacy_nav = []
tasks_root = repo / "tasks"
if tasks_root.is_dir():
    legacy_root = stage_docs / "legacy"
    legacy_root.mkdir(parents=True, exist_ok=True)
    for tdir in sorted((p for p in tasks_root.iterdir() if p.is_dir()), key=lambda p: task_sort_key(p.name)):
        report = tdir / "REPORT.md"
        if not report.is_file():
            continue
        dst = legacy_root / tdir.name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "REPORT.md").symlink_to(report.resolve())
        readme = tdir / "README.md"
        if readme.is_file():
            (dst / "README.md").symlink_to(readme.resolve())
        figs = tdir / "figures"
        if figs.is_dir():
            (dst / "figures").symlink_to(figs.resolve())
        legacy_nav.append((tdir.name, f"legacy/{tdir.name}/REPORT.md"))

# Build staged mkdocs.yml from base mkdocs.yml (replacing nav section)
base_cfg = (repo / "mkdocs.yml").read_text()
nav_idx = base_cfg.find("\nnav:")
if nav_idx != -1:
    base_cfg = base_cfg[:nav_idx]

lines = [
    base_cfg.rstrip(),
    "site_dir: ../site",
    "",
    "nav:",
    "  - Overview: index.md",
    "  - Log: log.md",
]

if task_nav:
    lines.append("  - Tasks:")
    for tname, files in task_nav:
        lines.append(f"      - {tname}:")
        for f in files:
            lines.append(f"          - {f}")

if legacy_nav:
    lines.append("  - Legacy Tasks (T01-T6.5):")
    for tname, rel in legacy_nav:
        lines.append(f"      - {tname}: {rel}")

(stage / "mkdocs.yml").write_text("\n".join(lines) + "\n")
STAGE_PY

export NO_MKDOCS_2_WARNING=1
exec uvx --with mkdocs-material --with pymdown-extensions mkdocs "$cmd" -f "$STAGE_DIR/mkdocs.yml" "$@"
