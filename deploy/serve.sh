#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source build/env.sh
source deploy/profile.sh
[[ $# == 0 ]] || { echo 'Use QV_PORT to select the local port.' >&2; exit 2; }
exec 9>work/inference.lock
flock -n 9 || { echo 'Another process owns this build.' >&2; exit 2; }
sha256sum --quiet -c work/graph/BUILD.sha256
"$QV_PYTHON" build/prepare.py --verify-model
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $apps ]] || { echo 'GPU workload detected; no processes were stopped.' >&2; exit 2; }
exec "$QV_PYTHON" -Bu "$QV_MLC/scripts/v100_qwen4_native_serve.py" \
    --model "$QV_MODEL" --lib "$QV_GRAPH" --fast-512k --port "${QV_PORT:-8092}"
