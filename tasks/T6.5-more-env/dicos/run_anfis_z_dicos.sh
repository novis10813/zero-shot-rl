#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Generic DiCOS Slurm array runner for `zero_shot_rl.finetune.anfis_z`.
# Partition, resources, --array, and TASKS=<tsv> are provided at submit time.
#
# Each line of $TASKS (0-based index = SLURM_ARRAY_TASK_ID) has:
#   out_name<TAB>command args after "python"
#
# Submit commands (from $BASE/zsrl-t65 holding code/ and logs/):
#   GPU (ReLA point_mass_maze, 10 tasks):
#     sbatch --job-name=t65_rela_maze --partition=v100-al9,a100-al9,b6000-al9 \
#       --cpus-per-task=4 --mem=32G --gres=gpu:1 --time=2-00:00:00 --array=0-9 \
#       --export=ALL,TASKS=code/tasks/T6.5-more-env/dicos/tasks_rela_maze.tsv \
#       code/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh
#
#   CPU (OpTI-BFM + TS, 60 tasks; <= 7.9G/CPU on moderate_serial):
#     sbatch --job-name=t65_optibfm \
#       --partition=edr2-al9_moderate_serial,intel-g4-al9_moderate_serial,edr1-al9_moderate_serial \
#       --cpus-per-task=4 --mem=30G --time=2-00:00:00 --array=0-59 \
#       --export=ALL,TASKS=code/tasks/T6.5-more-env/dicos/tasks_optibfm.tsv \
#       code/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh
set -euo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
REPO=${REPO:-$ROOT/code}
BASE=${BASE:-/ceph/work/IDLAB/zhizhongz895253}
TAR_CU126=${TAR_CU126:-$BASE/zsrl-env-cu126.tar}
TAR_CU128=${TAR_CU128:-$BASE/zsrl-env-cu128.tar}
TASKS=${TASKS:?TASKS=<path/to/tasks.tsv> must be set}
I=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}

LINE=$(sed -n "$((I + 1))p" "$TASKS")
if [ -z "$LINE" ]; then
  echo "ERROR: no task at 0-based index $I in $TASKS" >&2
  exit 1
fi

OUT_NAME=${LINE%%$'\t'*}
PY_ARGS=${LINE#*$'\t'}
if [ -z "$OUT_NAME" ] || [ -z "$PY_ARGS" ] || [ "$OUT_NAME" = "$LINE" ]; then
  echo "ERROR: malformed TSV line $((I + 1)) in $TASKS: $LINE" >&2
  exit 1
fi

RUN_DIR="$ROOT/runs/$OUT_NAME"
LOG_FILE="$ROOT/logs/${OUT_NAME}.log"
DONE_CSV="$RUN_DIR/out/$OUT_NAME/table6.csv"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[$I] OUT_NAME=$OUT_NAME RUN_DIR=$RUN_DIR LOG=$LOG_FILE"
  echo "\$PYTHON_BIN $PY_ARGS"
  exit 0
fi

if [ -f "$DONE_CSV" ]; then
  echo "Skipping $OUT_NAME: $DONE_CSV already exists."
  exit 0
fi

if [ -e "$RUN_DIR" ]; then
  echo "ERROR: $RUN_DIR exists without $DONE_CSV; remove it manually before retrying." >&2
  exit 1
fi

mkdir -p "$ROOT/logs" "$ROOT/runs"
L="/tmp/$USER-t65-anfis-${SLURM_JOB_ID:-local}-$I"
mkdir -p "$L"
trap 'rm -rf "$L"' EXIT

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')
  if [ "$COMPUTE_CAP" = "7.0" ]; then
    ENV_TAR="$TAR_CU126"
  else
    ENV_TAR="$TAR_CU128"
  fi
  HW_DESC="GPU ($(nvidia-smi -L | tr '\n' ';') compute_cap=$COMPUTE_CAP)"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
else
  ENV_TAR="$TAR_CU128"
  HW_DESC="CPU (no GPU / CUDA_VISIBLE_DEVICES empty)"
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=disabled
fi

export PYTHONUNBUFFERED=1 PYTHONPATH=.
tar -xf "$ENV_TAR" -C "$L"
PYTHON_BIN="$L/venv/bin/python"

cp -a "$REPO" "$RUN_DIR"
cd "$RUN_DIR"

echo "Host: $(hostname)"
echo "Hardware: $HW_DESC"
echo "Env tar: $ENV_TAR"
echo "Code commit: $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
echo "Task [$I]: $OUT_NAME"
"$PYTHON_BIN" -c 'import torch; print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())'

# Note: PY_ARGS is generated via shlex.quote in make_tasks.py.
eval "set -- $PY_ARGS"
if ! "$PYTHON_BIN" "$@" 2>&1 | tee "$LOG_FILE"; then
  echo "ERROR: anfis_z failed for $OUT_NAME (MUJOCO_GL=$MUJOCO_GL). If GL/EGL failed on a CPU node, check MUJOCO_GL=disabled." >&2
  exit 1
fi
