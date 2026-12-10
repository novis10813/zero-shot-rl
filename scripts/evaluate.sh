#!/usr/bin/env bash
# Dedicated evaluation launcher (zero_shot_rl.eval).
#
# Examples:
#   bash scripts/evaluate.sh checkpoint <fb.pt> walker --dataset_path <dataset.npz> --eval_tasks stand walk run flip
#   bash scripts/evaluate.sh bls --domain quadruped --checkpoint <fb.pt> --dataset_path <dataset.npz> --out_dir out/bls
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

usage() {
  cat <<'USAGE'
Usage: bash scripts/evaluate.sh <mode> [args...]

Dedicated evaluation launcher (no model training or finetuning).

Modes:
  checkpoint (ckpt)       Evaluate a saved FB / soft FB checkpoint on ExORL tasks (optional --dynamics, --out)
  bls (bls-z)             Evaluate BLS task latents
  latents                 Roll out stored FB latents
  record-episode          Record deterministic episode videos
  video                   Render rollout videos of stored latents
  <other>                 Any command supported by `python -m zero_shot_rl.eval`
USAGE
}

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  usage
  exit 0
fi

MODE=$1
shift

export PYTHONPATH=. PYTHONUNBUFFERED=1 MUJOCO_GL=${MUJOCO_GL:-egl}

case "$MODE" in
  checkpoint|ckpt) SUBCMD=checkpoint ;;
  bls|bls-z) SUBCMD=bls_z ;;
  *) SUBCMD=${MODE//-/_} ;;
esac
echo "[EVAL] mode=$SUBCMD"
exec uv run python -m zero_shot_rl.eval "$SUBCMD" "$@"
