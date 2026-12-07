#!/bin/bash
#SBATCH --job-name=t65_cu126_smoke
#SBATCH --partition=v100-al9_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Build a CUDA 12.6 (sm_70-compatible) torch==2.7.1 venv for DiCOS V100 nodes, pack it as
# $BASE/zsrl-env-cu126.tar (+ .sha256), relocate it to a different /tmp path, and run a
# 500-step smoke test of Soft FB on walker, quadruped, and point_mass_maze.
#
# Submit from $BASE/zsrl-t65 (holding code/ and logs/):
#     mkdir -p logs && sbatch code/tasks/T6.5-more-env/dicos/build_env_cu126_smoke.sbatch
set -euo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
REPO=${REPO:-$ROOT/code}
BASE=${BASE:-/ceph/work/IDLAB/zhizhongz895253}
DATASETS=${DATASETS:-$BASE/zsrl-datasets}
TAR_PATH="$BASE/zsrl-env-cu126.tar"

export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

L="/tmp/$USER-t65-cu126-$SLURM_JOB_ID"
WORK="$L/smoke_work"
mkdir -p "$L" "$WORK" "$ROOT/logs"
trap 'rm -rf "$L"' EXIT

echo "Host: $(hostname)"
echo "Code commit: $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

# (a) Build locked venv, then reinstall torch==2.7.1+cu126 (no torchvision/torchaudio in uv.lock)
cd "$REPO"
export UV_PROJECT_ENVIRONMENT="$L/venv" UV_CACHE_DIR="$L/cache"
uv sync --frozen --no-progress
echo "=== Freeze before cu126 reinstall ==="
uv pip freeze --python "$L/venv/bin/python" | grep -iE "torch|nvidia" || true

uv pip install --python "$L/venv/bin/python" --reinstall "torch==2.7.1" \
  --index-url https://download.pytorch.org/whl/cu126
echo "=== Freeze after cu126 reinstall ==="
uv pip freeze --python "$L/venv/bin/python" | grep -iE "torch|nvidia" || true

# (b) Pack tar atomically + sha256, then remove $L/venv and extract to a different /tmp path
tar -cf "${TAR_PATH}.part" -C "$L" venv
mv "${TAR_PATH}.part" "$TAR_PATH"
sha256sum "$TAR_PATH" > "${TAR_PATH}.sha256"
echo "Packed $TAR_PATH ($(du -h "$TAR_PATH" | cut -f1))"
cat "${TAR_PATH}.sha256"

rm -rf "$L/venv" "$L/cache"
tar -xf "$TAR_PATH" -C "$WORK"
PYTHON_BIN="$WORK/venv/bin/python"

# (c) Smoke test using relocated venv on a copy of code/
cp -a "$REPO" "$WORK/code"
cd "$WORK/code"

"$PYTHON_BIN" -c '
import torch
print("torch.__version__:", torch.__version__)
print("arch_list:", torch.cuda.get_arch_list())
a = torch.randn(512, 512, device="cuda")
print("cuda matmul ok:", float((a @ a).sum().item()))
'

declare -A EVAL_TASKS
EVAL_TASKS[walker]="stand walk run flip"
EVAL_TASKS[quadruped]="stand jump roll roll_fast"
EVAL_TASKS[point_mass_maze]="reach_bottom_left reach_bottom_right reach_top_left reach_top_right"

SUMMARY_LINES=()
for DOMAIN in walker quadruped point_mass_maze; do
  read -r -a TASKS_ARR <<< "${EVAL_TASKS[$DOMAIN]}"
  GPU_LOG="$L/gpu_${DOMAIN}.log"
  TIME_LOG="$L/time_${DOMAIN}.log"
  : > "$GPU_LOG"

  (
    while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$GPU_LOG" 2>/dev/null || true
      sleep 5
    done
  ) &
  SAMPLER_PID=$!

  T0=$(date +%s)
  if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -v -o "$TIME_LOG" \
      "$PYTHON_BIN" -m zero_shot_rl.train.main_exorl soft_fb "$DOMAIN" rnd \
        --eval_tasks "${TASKS_ARR[@]}" --wandb_logging False \
        --dataset_path "$DATASETS/$DOMAIN/rnd/dataset.npz" --seed 0 --learning_steps 500
    PEAK_RSS_KB=$(awk -F: '/Maximum resident set size/ {gsub(/[^0-9]/, "", $2); print $2}' "$TIME_LOG")
  else
    "$PYTHON_BIN" -m zero_shot_rl.train.main_exorl soft_fb "$DOMAIN" rnd \
      --eval_tasks "${TASKS_ARR[@]}" --wandb_logging False \
      --dataset_path "$DATASETS/$DOMAIN/rnd/dataset.npz" --seed 0 --learning_steps 500
    PEAK_RSS_KB="NA"
  fi
  T1=$(date +%s)
  WALL_S=$((T1 - T0))

  kill "$SAMPLER_PID" 2>/dev/null || true
  wait "$SAMPLER_PID" 2>/dev/null || true
  PEAK_GPU_MIB=$(awk 'BEGIN{m=0} {if($1+0>m) m=$1+0} END{print m}' "$GPU_LOG")

  rm -rf "$WORK/code/agents/soft_fb/saved_models"
  SUMMARY_LINES+=("SMOKE_SUMMARY $DOMAIN $WALL_S $PEAK_GPU_MIB ${PEAK_RSS_KB:-NA}")
done

# (d) Final summary
for LINE in "${SUMMARY_LINES[@]}"; do
  echo "$LINE"
done
