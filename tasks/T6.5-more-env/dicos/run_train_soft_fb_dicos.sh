#!/bin/bash
#SBATCH --job-name=t65_soft_fb
#SBATCH --partition=v100-al9,a100-al9,b6000-al9
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --array=0-14
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Pretrain Soft FB (agents/soft_fb/) on DiCOS for 3 domains x 5 seeds = 15 array tasks,
# mirroring tasks/T6.5-more-env/configs/train_soft_fb_{walker,quadruped,point_mass_maze}.yaml.
# --mem=64G is used for all 15 tasks (quadruped dataset is 8 GB on disk vs 32G for walker/maze).
#
# Runtime env selection by GPU compute capability:
#   - 7.0 (V100): extracts $BASE/zsrl-env-cu126.tar (torch==2.7.1+cu126) to /tmp
#   - otherwise (A100/B6000): runs `uv sync --frozen` (locked torch==2.7.1+cu128) in /tmp
#
# Expected directory layout under SLURM_SUBMIT_DIR ($ROOT, e.g. $BASE/zsrl-t65):
#   $ROOT/code/         git archive of the branch + COMMIT file
#   $ROOT/logs/         Slurm logs and per-run soft_fb_<domain>_s<seed>.log
#   $ROOT/runs/         per-task working dirs created at runtime (soft_fb_<domain>_s<seed>/)
#   $DATASETS/<domain>/rnd/dataset.npz
#
# Submit from $ROOT:
#     mkdir -p logs && sbatch code/tasks/T6.5-more-env/dicos/run_train_soft_fb_dicos.sh
set -euo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
REPO=${REPO:-$ROOT/code}
BASE=${BASE:-/ceph/work/IDLAB/zhizhongz895253}
DATASETS=${DATASETS:-$BASE/zsrl-datasets}
TAR_CU126=${TAR_CU126:-$BASE/zsrl-env-cu126.tar}

DOMAINS=(walker quadruped point_mass_maze)
I=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}
DOMAIN=${DOMAINS[$((I / 5))]}
SEED=$((I % 5))

case "$DOMAIN" in
  walker)
    EVAL_TASKS=(stand walk run flip)
    ;;
  quadruped)
    EVAL_TASKS=(stand jump roll roll_fast)
    ;;
  point_mass_maze)
    EVAL_TASKS=(reach_bottom_left reach_bottom_right reach_top_left reach_top_right)
    ;;
  *)
    echo "ERROR: unknown domain '$DOMAIN'" >&2
    exit 1
    ;;
esac

RUN_DIR="$ROOT/runs/soft_fb_${DOMAIN}_s${SEED}"
LOG_FILE="$ROOT/logs/soft_fb_${DOMAIN}_s${SEED}.log"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[$I] DOMAIN=$DOMAIN SEED=$SEED RUN_DIR=$RUN_DIR LOG=$LOG_FILE"
  echo "PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=. \$PYTHON_BIN -m zero_shot_rl.train.main_exorl soft_fb $DOMAIN rnd --eval_tasks ${EVAL_TASKS[*]} --wandb_logging False --dataset_path $DATASETS/$DOMAIN/rnd/dataset.npz --seed $SEED"
  exit 0
fi

if [ -e "$RUN_DIR" ]; then
  echo "ERROR: run directory already exists: $RUN_DIR" >&2
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

L="/tmp/$USER-t65-softfb-${SLURM_JOB_ID:-local}-$I"
mkdir -p "$L" "$ROOT/logs" "$ROOT/runs"
trap 'rm -rf "$L"' EXIT

cp -a "$REPO" "$RUN_DIR"
cd "$RUN_DIR"

COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')
if [ "$COMPUTE_CAP" = "7.0" ]; then
  ENV_LABEL="cu126-tar ($TAR_CU126)"
  tar -xf "$TAR_CU126" -C "$L"
else
  ENV_LABEL="cu128-uv-sync"
  export UV_PROJECT_ENVIRONMENT="$L/venv" UV_CACHE_DIR="$L/cache"
  uv sync --frozen --no-progress
fi
PYTHON_BIN="$L/venv/bin/python"

echo "Host: $(hostname)"
echo "GPU: $(nvidia-smi -L | tr '\n' ';')"
echo "Compute cap: $COMPUTE_CAP | Env: $ENV_LABEL"
echo "Code commit: $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
echo "Domain: $DOMAIN | Seed: $SEED"
"$PYTHON_BIN" -c 'import torch; print("torch:", torch.__version__, "arch_list:", torch.cuda.get_arch_list())'

"$PYTHON_BIN" -m zero_shot_rl.train.main_exorl soft_fb "$DOMAIN" rnd \
  --eval_tasks "${EVAL_TASKS[@]}" --wandb_logging False \
  --dataset_path "$DATASETS/$DOMAIN/rnd/dataset.npz" --seed "$SEED" \
  2>&1 | tee "$LOG_FILE"
