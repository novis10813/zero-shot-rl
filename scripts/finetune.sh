#!/usr/bin/env bash
# Dedicated test-time finetuning / adaptation launcher (zero_shot_rl.finetune).
#
# Examples:
#   bash scripts/finetune.sh online-inference --checkpoint <fb.pt> --dataset_path <dataset.npz> --methods ucb:0.1 ts:0.01 --out out/opti.csv
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

usage() {
  cat <<'EOF'
Usage: bash scripts/finetune.sh <mode> [args...]

Dedicated test-time finetuning launcher (separates adaptation from evaluation).

Modes:
  online-inference (opti) OpTI-BFM online task-vector adaptation (UCB / TS / Random / FB)
  anfis-z (anfis)         Latent adaptation (LoLA / ReLA / CEM / CMA-ES / OpTI-BFM) with ANFIS or direct z
EOF
}

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  usage
  exit 0
fi

MODE=$1
shift

export PYTHONPATH=. PYTHONUNBUFFERED=1 MUJOCO_GL=${MUJOCO_GL:-egl}

case "$MODE" in
  online-inference|online_inference|opti)
    echo "[FINETUNE] mode=online-inference"
    exec uv run python -m zero_shot_rl.finetune.online_inference "$@"
    ;;
  anfis-z|anfis_z|anfis)
    echo "[FINETUNE] mode=anfis-z"
    exec uv run python -m zero_shot_rl.finetune.anfis_z "$@"
    ;;
  *)
    echo "Unknown finetune mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac
