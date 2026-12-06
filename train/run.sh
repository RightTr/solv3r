#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
module=train.train
config="$script_dir/config/default.json"
if [[ "${1:-}" == --canonical ]]; then
  mode="${2:-}"
  if [[ $# -lt 2 ]]; then
    echo 'Usage: train/run.sh --canonical {warmup|joint|auto} [options]' >&2
    exit 2
  fi
  shift 2
  case "$mode" in
    warmup) module=train.train_canonical; config="$script_dir/config/canonical_teacher.json" ;;
    joint) module=train.train_canonical; config="$script_dir/config/canonical_joint.json" ;;
    auto) exec "${PYTHON:-python}" -m train.canonical_pipeline "$@" ;;
    *) echo "Unknown canonical mode: $mode" >&2; exit 2 ;;
  esac
elif [[ "${1:-}" == 1 ]]; then
  shift
fi
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${GPUS:-2}" \
  -m "$module" --config "${TERRA_CONFIG:-$config}" "$@"
