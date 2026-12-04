#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
# Accept the former stage-1 invocation as an alias for the single training run.
if [[ "${1:-}" == 1 ]]; then shift; fi
"${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${GPUS:-2}" \
  -m train.train --config "${TERRA_CONFIG:-$script_dir/config/default.json}" "$@"
