#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
python_cmd="${PYTHON:-python}"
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
  shift
  exec "$script_dir/run_long.sh" "$@"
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
  1) exec "$python_cmd" -m train.train --stage 1 --output experiments/terra3r_stage1 "$@" ;;
  2) init=(); $resume || $init_supplied || init=(--init experiments/terra3r_stage1/latest.pt)
     exec "$python_cmd" -m train.train --stage 2 "${init[@]}" \
       --output experiments/terra3r_stage2 "$@" ;;
  3) init=(); $resume || $init_supplied || init=(--init experiments/terra3r_stage2/latest.pt)
     exec "$python_cmd" -m train.train --stage 3 "${init[@]}" \
       --output experiments/terra3r_stage3 "$@" ;;
  *) printf 'Usage: %s [1|2|3 [train options]]\n' "$0" >&2; exit 2 ;;
esac
