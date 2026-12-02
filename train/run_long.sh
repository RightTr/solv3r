#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
python_cmd="${PYTHON:-/home/pi/miniconda3/envs/loger/bin/python}"
config="${TERRA_LONG_CONFIG:-$script_dir/config/long.json}"

run_stage() {
  local stage="$1"
  shift
  local output
  output="$("$python_cmd" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["stages"][sys.argv[2]].get("train",{}).get("output",c["paths"]["output"]))' "$config" "$stage")"
  local checkpoint_arg=()
  local arg next_is_output=false
  local explicit_checkpoint=false
  for arg in "$@"; do
    if $next_is_output; then
      output="$arg"
      next_is_output=false
    elif [[ "$arg" == --output ]]; then
      next_is_output=true
    elif [[ "$arg" == --output=* ]]; then
      output="${arg#--output=}"
    fi
    if [[ "$arg" == --resume || "$arg" == --resume=* || "$arg" == --init || "$arg" == --init=* ]]; then
      explicit_checkpoint=true
    fi
  done
  if $explicit_checkpoint; then
    :
  elif [[ -f "$output/latest.pt" ]]; then
    checkpoint_arg=(--resume "$output/latest.pt")
  elif (( stage > 1 )); then
    local previous
    previous="$("$python_cmd" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["stages"][sys.argv[2]].get("train",{}).get("output",c["paths"]["output"]))' "$config" "$((stage - 1))")"
    checkpoint_arg=(--init "$previous/latest.pt")
  fi
  "$python_cmd" -m train.train --config "$config" --stage "$stage" "${checkpoint_arg[@]}" "$@"
}

if (( $# == 0 )); then
  for stage in 1 2 3; do
    run_stage "$stage"
  done
else
  stage="$1"
  shift
  case "$stage" in
    1|2|3) run_stage "$stage" "$@" ;;
    *) printf 'Usage: %s [1|2|3 [train options]]\n' "$0" >&2; exit 2 ;;
  esac
fi
