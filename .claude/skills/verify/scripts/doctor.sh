#!/usr/bin/env bash
# Read-only check: is this checkout worth driving? Prints one line per check, exits 1 on any FAIL.
# Usage (repo root): .claude/skills/verify/scripts/doctor.sh
set -u
cd "$(git rev-parse --show-toplevel)"
fail=0
ok()  { echo "OK    $*"; }
bad() { echo "FAIL  $*"; fail=1; }

echo "commit $(git rev-parse --short HEAD) branch $(git branch --show-current) dirty=$([ -n "$(git status --porcelain --untracked-files=no)" ] && echo yes || echo no)"

PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
[ -x "$PY" ] && ok "python at $PY" || bad "$PY missing: run 'uv sync' or set UV_PROJECT_ENVIRONMENT"

MUJOCO_GL=egl "$PY" - <<'PY' 2>/dev/null && ok "package imports, egl renders a walker frame" || bad "import or egl render failed: rerun without 2>/dev/null to see why"
import warnings; warnings.filterwarnings("ignore")
from zero_shot_rl.inference.rollout import rollout, make_envs  # noqa: F401
from zero_shot_rl.inference.video import render  # noqa: F401
from zero_shot_rl.agents.base import load_agent  # noqa: F401
from zero_shot_rl.envs import dmc  # noqa: F401
from dm_control import suite
env = suite.load("walker", "stand"); env.reset()
assert env.physics.render(height=64, width=64).shape == (64, 64, 3)
PY

for d in datasets/*/*/dataset.npz; do [ -f "$d" ] && ok "dataset $d ($(du -h "$d" | cut -f1))"; done
ls datasets/*/*/dataset.npz >/dev/null 2>&1 || bad "no datasets/<domain>/<exploration>/dataset.npz"

n=$(ls artifacts/runs/fb/*/checkpoints/*.pt 2>/dev/null | wc -l)
[ "$n" -gt 0 ] && ok "$n FB checkpoints under artifacts/runs/fb" || bad "no FB checkpoints under artifacts/runs/fb"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | while read -r l; do echo "INFO  gpu $l"; done
else
  echo "INFO  no nvidia-smi: commands fall back to CPU"
fi
exit $fail
