#!/usr/bin/env bash
# Stage-2 shift calibration: Frozen FB evaluation (no finetuning) on idlab1 GPU0, 20 eval envs
# (seeds 5..24), all tasks of the domain, for nominal and every candidate dynamics YAML
# configs/ood/<domain>_*.yaml.
#   z_r     zero_shot_rl.finetune.anfis_z --eval_zr_only -> <out>/<shift>/zr/table6.csv
#   z_goal  (point_mass_maze only) zero_shot_rl.eval.bls_z --anchor z_goal; the z_goal rows of
#           <out>/<shift>/zgoal/eval_episodes.csv (the bls rows are not used)
# Runs serially. The optional 2nd argument is a shell glob for candidate names (default `*`):
# only configs/ood/<domain>_<glob>.yaml are evaluated. Nominal is skipped if
# <out>/nominal/zr/table6.csv already exists; every other shift refuses to overwrite.
# The torch device comes from $DEVICE (default cuda); DEVICE=cpu also sets MUJOCO_GL=disabled.
# Usage (repo root):
#   bash tasks/T6.5-more-env/run_calibration.sh quadruped|point_mass_maze ['friction_*']
#   DEVICE=cpu bash tasks/T6.5-more-env/run_calibration.sh quadruped|point_mass_maze ['friction_*']
set -euo pipefail

domain=$1
pattern=${2:-*}
case $domain in
  quadruped) ckpt=$HOME/zsrl-artifacts/T6.5-more-env/quadruped_s3_220000.pt ;;
  point_mass_maze) ckpt=$HOME/zsrl-artifacts/T6.5-more-env/point_mass_maze_s2_840000.pt ;;
  *) echo "unknown domain: $domain" >&2; exit 1 ;;
esac
task_dir=tasks/T6.5-more-env
data=$HOME/zsrl-datasets/$domain/rnd/dataset.npz
out=out/calib_$domain
device=${DEVICE:-cuda}
if [ "$device" = cpu ]; then
  mujoco_gl=disabled
else
  mujoco_gl=egl
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. MUJOCO_GL=$mujoco_gl

echo "commit $(git rev-parse HEAD)"
echo "device $device, MUJOCO_GL=$MUJOCO_GL"
shifts=()
if [ -e "$out/nominal/zr/table6.csv" ]; then
  echo "nominal exists in $out/nominal, skipped"
else
  shifts+=(nominal)
fi
shopt -s nullglob
candidates=("$task_dir"/configs/ood/"$domain"_$pattern.yaml)
shopt -u nullglob
if [ ${#candidates[@]} -eq 0 ]; then
  echo "no candidates match configs/ood/${domain}_$pattern.yaml" >&2
  exit 1
fi
for f in "${candidates[@]}"; do
  shifts+=("$(basename "$f" .yaml)")
done

for shift in "${shifts[@]}"; do
  dyn=()
  if [ "$shift" != nominal ]; then
    dyn=(--dynamics "$task_dir/configs/ood/$shift.yaml")
  fi
  echo "== $shift z_r"
  uv run python -m zero_shot_rl.finetune.anfis_z --config "$task_dir/configs/zr_eval_$domain.yaml" \
    --checkpoint "$ckpt" --dataset_path "$data" --eval_zr_only --device "$device" \
    --out_dir "$out/$shift/zr" "${dyn[@]}"
  if [ "$domain" = point_mass_maze ]; then
    echo "== $shift z_goal"
    uv run python -m zero_shot_rl.eval.bls_z --domain point_mass_maze --anchor z_goal \
      --checkpoint "$ckpt" --dataset_path "$data" --device "$device" \
      --out_dir "$out/$shift/zgoal" "${dyn[@]}"
  fi
done
