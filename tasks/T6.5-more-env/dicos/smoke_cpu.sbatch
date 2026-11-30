#!/bin/bash
#SBATCH --job-name=t65_smoke_cpu
#SBATCH --partition=edr2-al9_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# CPU smoke test for OpTI-BFM (quadruped + point_mass_maze) using $BASE/zsrl-env-cu128.tar.
# Verifies MuJoCo without EGL, measures wall time per 1000 env steps, and reports peak RSS.
#
# Submit from $BASE/zsrl-t65:
#     mkdir -p logs && sbatch code/tasks/T6.5-more-env/dicos/smoke_cpu.sbatch
set -euo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
REPO=${REPO:-$ROOT/code}
BASE=${BASE:-/ceph/work/IDLAB/zhizhongz895253}
TAR_CU128=${TAR_CU128:-$BASE/zsrl-env-cu128.tar}
ARTIFACTS=${ARTIFACTS:-$BASE/zsrl-artifacts}
DATASETS=${DATASETS:-$BASE/zsrl-datasets}

L="/tmp/$USER-t65-smoke-cpu-$SLURM_JOB_ID"
mkdir -p "$L" "$ROOT/logs"
trap 'rm -rf "$L"' EXIT

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=.
tar -xf "$TAR_CU128" -C "$L"
PYTHON_BIN="$L/venv/bin/python"

cp -a "$REPO" "$L/code"
cd "$L/code"

echo "Host: $(hostname)"
echo "Code commit: $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
"$PYTHON_BIN" -c 'import torch; print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())'

# Check MuJoCo env creation under MUJOCO_GL=disabled vs MUJOCO_GL=egl
for GL_MODE in disabled egl; do
  if MUJOCO_GL="$GL_MODE" "$PYTHON_BIN" -c '
from zero_shot_rl.env.walker import make_domain_env
e = make_domain_env("quadruped", 5)
e.reset()
e.close()
'; then
    echo "MUJOCO_GL=$GL_MODE env check: OK"
  else
    echo "MUJOCO_GL=$GL_MODE env check: FAILED"
  fi
done

export MUJOCO_GL=disabled
STEPS=2000

run_smoke() {
  local DOMAIN=$1
  local TASK=$2
  local CFG=$3
  local CKPT=$4
  local TIME_LOG="$L/time_${DOMAIN}.log"
  local OUT_DIR="$L/out_${DOMAIN}"

  local T0=$(date +%s)
  if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -v -o "$TIME_LOG" \
      "$PYTHON_BIN" -m zero_shot_rl.finetune.anfis_z \
        --config "$CFG" --checkpoint "$CKPT" \
        --dataset_path "$DATASETS/$DOMAIN/rnd/dataset.npz" \
        --tasks "$TASK" --max_env_steps "$STEPS" --eval_every_env_steps 1000 \
        --seed 1000 --train_seed_offset 100000 --out_dir "$OUT_DIR" --device cpu
    local PEAK_RSS_KB
    PEAK_RSS_KB=$(awk -F: '/Maximum resident set size/ {gsub(/[^0-9]/, "", $2); print $2}' "$TIME_LOG")
  else
    "$PYTHON_BIN" -m zero_shot_rl.finetune.anfis_z \
      --config "$CFG" --checkpoint "$CKPT" \
      --dataset_path "$DATASETS/$DOMAIN/rnd/dataset.npz" \
      --tasks "$TASK" --max_env_steps "$STEPS" --eval_every_env_steps 1000 \
      --seed 1000 --train_seed_offset 100000 --out_dir "$OUT_DIR" --device cpu
    local PEAK_RSS_KB="NA"
  fi
  local T1=$(date +%s)
  local WALL_S=$((T1 - T0))
  local S_PER_1K
  S_PER_1K=$(awk -v w="$WALL_S" -v s="$STEPS" 'BEGIN{printf "%.2f", (w * 1000.0) / s}')
  echo "SMOKE_CPU $DOMAIN wall_s=$WALL_S s_per_1k=$S_PER_1K peak_rss_kb=${PEAK_RSS_KB:-NA}"
}

run_smoke quadruped stand \
  tasks/T6.5-more-env/configs/optibfm_z_quadruped.yaml \
  "$ARTIFACTS/T6.5-more-env/quadruped_s3_220000.pt"

run_smoke point_mass_maze reach_top_left \
  tasks/T6.5-more-env/configs/optibfm_z_point_mass_maze.yaml \
  "$ARTIFACTS/T6.5-more-env/point_mass_maze_s2_840000.pt"
