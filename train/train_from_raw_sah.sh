#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TERRA_CONFIG="${TERRA_CONFIG:-$script_dir/config/stage2_from_raw_stage1.json}"
exec bash "$script_dir/run.sh" --stage 2 "$@"
