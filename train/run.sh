#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
python_cmd="${PYTHON:-/home/pi/miniconda3/envs/loger/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
common=(--split "$script_dir/config/movingdrone_tiles_split.json"
        --checkpoint "$script_dir/../checkpoints/solv3r.safetensors"
        --teacher-device cuda:1 --val-max-windows 18)
if (( $# == 0 )); then
  for stage in 1 2 3; do
    latest="experiments/terra3r_stage${stage}/latest.pt"
    resume=()
    [[ -f "$latest" ]] && resume=(--resume "$latest")
    "$script_dir/run.sh" "$stage" "${resume[@]}"
  done
  exit
fi
if [[ "$1" == long ]]; then
  for stage in 1 2 3; do
    output="experiments/terra3r_long_stage${stage}"
    extras=(--config "$script_dir/config/long.json" --output "$output" --val-max-windows 36)
    if [[ -f "$output/latest.pt" ]]; then
      extras+=(--resume "$output/latest.pt")
    elif (( stage > 1 )); then
      extras+=(--init "experiments/terra3r_long_stage$((stage - 1))/latest.pt")
    fi
    "$script_dir/run.sh" "$stage" "${extras[@]}"
  done
  exit
fi
stage="$1"
shift
resume=false
init_supplied=false
for arg in "$@"; do
  [[ "$arg" == --resume || "$arg" == --resume=* ]] && resume=true
  [[ "$arg" == --init || "$arg" == --init=* ]] && init_supplied=true
done

case "$stage" in
  1) exec "$python_cmd" -m train.train --stage 1 --output experiments/terra3r_stage1 "${common[@]}" "$@" ;;
  2) init=(); $resume || $init_supplied || init=(--init experiments/terra3r_stage1/latest.pt)
     exec "$python_cmd" -m train.train --stage 2 "${init[@]}" \
       --output experiments/terra3r_stage2 "${common[@]}" "$@" ;;
  3) init=(); $resume || $init_supplied || init=(--init experiments/terra3r_stage2/latest.pt)
     exec "$python_cmd" -m train.train --stage 3 "${init[@]}" \
       --output experiments/terra3r_stage3 "${common[@]}" "$@" ;;
  *) printf 'Usage: %s [1|2|3 [train options]]\n' "$0" >&2; exit 2 ;;
esac
