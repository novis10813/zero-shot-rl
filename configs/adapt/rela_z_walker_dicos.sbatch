#!/bin/bash
#SBATCH --job-name=zsrl-rela-walker
#SBATCH --partition=a100-al9,v100-al9
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01-00:00:00
#SBATCH --array=0-9%10
#SBATCH --output=logs/phase2-rerun/rela-walker/%A_%a.out
#SBATCH --error=logs/phase2-rerun/rela-walker/%A_%a.err

set -euo pipefail

case "${SLURM_SUBMIT_DIR:-}" in
  /ceph/work/*/*/*|/ceph/sharedfs/work/*/*/*) ;;
  *)
    echo "refusing: submit from /ceph/work/..., got SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}'" >&2
    exit 1
    ;;
esac

ROOT="$SLURM_SUBMIT_DIR"
BASE="$(dirname "$ROOT")"
# Slurm runs a spooled copy of this script, so BASH_SOURCE cannot locate the code.
if [ -z "${CODE_DIR:-}" ]; then
  CODE_DIR="${ROOT}/code/${CODE_SHA:?pass CODE_DIR or CODE_SHA via --export=ALL,...}"
fi
if [ ! -f "$CODE_DIR/COMMIT" ]; then
  echo "refusing: no COMMIT file in CODE_DIR='$CODE_DIR'" >&2
  exit 1
fi
RUNS_DIR="${ROOT}/runs/phase2-rerun/rela-walker"
ENV_TAR="${BASE}/envs/zsrl-env-cu126.tar"

SEED=$((1000 + SLURM_ARRAY_TASK_ID * 10))
OFFSET=$((100 * SEED))
OUT="${RUNS_DIR}/rela_z_walker/s${SEED}"
if [ -e "$OUT/DONE" ]; then
  echo "skip: $OUT/DONE exists"
  exit 0
fi
mkdir -p "$OUT"

TMP_WORK="/tmp/zhizhongz895253-rela-walker-${SLURM_ARRAY_JOB_ID:-$$}-${SLURM_ARRAY_TASK_ID:-0}"
cleanup() { rm -rf "$TMP_WORK"; }
trap cleanup EXIT
mkdir -p "$TMP_WORK"
tar -xf "$ENV_TAR" -C "$TMP_WORK"
PYTHON="${TMP_WORK}/venv/bin/python"

export PYTHONPATH="$CODE_DIR"
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export XDG_CACHE_HOME="${BASE}/cache"
export PIP_CACHE_DIR="${BASE}/cache/pip"
export UV_CACHE_DIR="${BASE}/cache/uv"
export HF_HOME="${BASE}/cache/huggingface"
export TORCH_HOME="${BASE}/cache/torch"
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TMPDIR="${TMP_WORK}"

CMD=(
  "$PYTHON" -m zero_shot_rl.finetune.anfis_z
  --config configs/adapt/rela_z_walker.yaml
  --checkpoint "${BASE}/zsrl-artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt"
  --dataset_path "${BASE}/zsrl-datasets/walker/rnd/dataset.npz"
  --seed "${SEED}"
  --train_seed_offset "${OFFSET}"
  --device cuda:0
  --out_dir "${OUT}"
)

echo "commit=$(cat "$CODE_DIR/COMMIT")" | tee "$OUT/COMMIT"
echo "${CMD[*]}" | tee "$OUT/COMMAND"

cd "$CODE_DIR"
"${CMD[@]}"

touch "$OUT/DONE"
echo "done: $(date -Is)"
