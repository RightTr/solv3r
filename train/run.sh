#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
if (( $# == 0 )); then
  "$script_dir/run.sh" 1
  "$script_dir/run.sh" 2
  "$script_dir/run.sh" 3
  exit
fi
stage="$1"
shift
python_cmd="${PYTHON:-python}"
resume=false
for arg in "$@"; do
  [[ "$arg" == --resume || "$arg" == --resume=* ]] && resume=true
done

case "$stage" in
  1) exec "$python_cmd" -m train.train --stage 1 --steps 1000 --output experiments/terra3r_stage1 "$@" ;;
  2) init=(); $resume || init=(--init experiments/terra3r_stage1/latest.pt)
     exec "$python_cmd" -m train.train --stage 2 "${init[@]}" \
       --steps 3000 --lr 5e-5 --output experiments/terra3r_stage2 --gradient-checkpointing "$@" ;;
  3) init=(); $resume || init=(--init experiments/terra3r_stage2/latest.pt)
     exec "$python_cmd" -m train.train --stage 3 "${init[@]}" \
       --steps 3000 --lr 2e-5 --output experiments/terra3r_stage3 --gradient-checkpointing "$@" ;;
  *) printf 'Usage: %s [1|2|3 [train options]]\n' "$0" >&2; exit 2 ;;
esac
