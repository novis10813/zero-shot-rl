#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Generic DiCOS Slurm array runner for `zero_shot_rl.finetune.anfis_z`.
# Runs inside node-local /tmp ($L/run) so $HOME never holds per-task repo copies,
# then copies only out/$OUT_NAME/ (and COMMIT) back to $ROOT/runs/$OUT_NAME/
# (or $ROOT/runs_failed/$OUT_NAME-<jobid>/ if the run fails).
# Partition, resources, --array (with %N concurrency cap), REPO, and TASKS=<tsv>
# are provided at submit time.
#
# Each line of $TASKS (0-based index = SLURM_ARRAY_TASK_ID) has:
#   out_name<TAB>command args after "python"
#
# Always cap array concurrency with %N (e.g. %4 GPU, %10 CPU) to avoid saturating
# shared filesystem / home quota / cluster slots.
#
# Submit examples (from $ROOT=/dicos_ui_home/$USER/zsrl-t65 holding code-<short>/ and logs/):
#   Smoke (CPU, 1 task):
#     sbatch --job-name=t65_smoke_runner --partition=edr2-al9_short \
#       --cpus-per-task=4 --mem=30G --time=00:30:00 --array=0%1 \
#       --export=ALL,REPO=$PWD/code-<short>,TASKS=code-<short>/tasks/T6.5-more-env/dicos/tasks_smoke_runner.tsv \
#       code-<short>/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh
#
#   GPU (ReLA, cap concurrency with %N):
#     sbatch --job-name=t65_clean_rela --partition=v100-al9,a100-al9,b6000-al9 \
#       --cpus-per-task=4 --mem=48G --gres=gpu:1 --time=2-00:00:00 --array=0-10,12-17%6 \
#       --export=ALL,REPO=$PWD/code-<short>,TASKS=code-<short>/tasks/T6.5-more-env/dicos/tasks_clean_gpu_rela.tsv \
#       code-<short>/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh
#
#   CPU (CMA-ES / OpTI-BFM-TS, <= 7.9G/CPU on moderate_serial, cap concurrency with %N):
#     sbatch --job-name=t65_clean_cmaes_walker \
#       --partition=edr2-al9_moderate_serial,intel-g4-al9_moderate_serial,edr1-al9_moderate_serial \
#       --cpus-per-task=4 --mem=30G --time=06:00:00 --array=0-19%10 \
#       --export=ALL,REPO=$PWD/code-<short>,TASKS=code-<short>/tasks/T6.5-more-env/dicos/tasks_clean_cpu_cmaes_walker.tsv \
#       code-<short>/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh
set -euo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
REPO=${REPO:-$ROOT/code}
BASE=${BASE:-/ceph/work/IDLAB/zhizhongz895253}
TAR_CU126=${TAR_CU126:-$BASE/zsrl-env-cu126.tar}
TAR_CU128=${TAR_CU128:-$BASE/zsrl-env-cu128.tar}
MIN_TMP_GB=${MIN_TMP_GB:-15}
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
  echo "[$I] OUT_NAME=$OUT_NAME RUN_DIR=$RUN_DIR LOG=$LOG_FILE LOCAL_RUN=/tmp/\$USER-t65-anfis-\${SLURM_JOB_ID:-local}-$I/run"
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

echo "Node /tmp space ($(hostname)):"
df -h /tmp
TMP_AVAIL_KB=$(df -Pk /tmp | awk 'NR==2 {print $4}')
MIN_TMP_KB=$((MIN_TMP_GB * 1024 * 1024))
if [ -z "$TMP_AVAIL_KB" ] || [ "$TMP_AVAIL_KB" -lt "$MIN_TMP_KB" ]; then
  echo "ERROR: /tmp on $(hostname) has ${TMP_AVAIL_KB:-0} KiB available (< ${MIN_TMP_GB}G required); aborting." >&2
  exit 1
fi

mkdir -p "$ROOT/logs"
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

cp -a "$REPO" "$L/run"
cd "$L/run"

CODE_COMMIT=$(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)
echo "Host: $(hostname)"
echo "Hardware: $HW_DESC"
echo "Env tar: $ENV_TAR"
echo "Local run dir: $L/run"
echo "Code commit: $CODE_COMMIT"
echo "Task [$I]: $OUT_NAME"
"$PYTHON_BIN" -c 'import torch; print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())'

# Note: PY_ARGS is generated via shlex.quote in make_tasks.py.
eval "set -- $PY_ARGS"
set +e
"$PYTHON_BIN" "$@" 2>&1 | tee "$LOG_FILE"
RUN_RC=${PIPESTATUS[0]}
TEE_RC=${PIPESTATUS[1]}
set -e

if [ "$RUN_RC" -eq 0 ] && [ "$TEE_RC" -ne 0 ]; then
  echo "ERROR: tee to $LOG_FILE failed (exit $TEE_RC) for $OUT_NAME." >&2
  RUN_RC=$TEE_RC
fi

SRC_OUT="$L/run/out/$OUT_NAME"
if [ "$RUN_RC" -eq 0 ]; then
  if [ ! -d "$SRC_OUT" ]; then
    echo "ERROR: expected output directory $SRC_OUT missing after successful run of $OUT_NAME." >&2
    exit 1
  fi
  if ! mkdir -p "$RUN_DIR/out" || ! cp -a "$SRC_OUT" "$RUN_DIR/out/$OUT_NAME" || ! printf '%s\n' "$CODE_COMMIT" > "$RUN_DIR/COMMIT"; then
    echo "ERROR: failed to copy $SRC_OUT back to $RUN_DIR/out/$OUT_NAME (or write COMMIT)." >&2
    exit 1
  fi
  echo "Copied output to $RUN_DIR/out/$OUT_NAME"
else
  echo "ERROR: anfis_z failed (exit $RUN_RC) for $OUT_NAME (MUJOCO_GL=$MUJOCO_GL). If GL/EGL failed on a CPU node, check MUJOCO_GL=disabled." >&2
  if [ -d "$SRC_OUT" ]; then
    FAIL_DIR="$ROOT/runs_failed/${OUT_NAME}-${SLURM_JOB_ID:-local}"
    if ! mkdir -p "$FAIL_DIR/out/$OUT_NAME" || ! cp -a "$SRC_OUT/." "$FAIL_DIR/out/$OUT_NAME/" || ! printf '%s\n' "$CODE_COMMIT" > "$FAIL_DIR/COMMIT"; then
      echo "ERROR: also failed to copy partial output $SRC_OUT to $FAIL_DIR/out/$OUT_NAME." >&2
    else
      echo "Copied partial output to $FAIL_DIR/out/$OUT_NAME" >&2
    fi
  fi
  exit "$RUN_RC"
fi
