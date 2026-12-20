#!/usr/bin/env bash
# Standalone text benchmark. Does not start or stop any system service.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source build/env.sh
exec 9>work/inference.lock
flock -n 9 || { echo 'This build is busy.' >&2; exit 2; }
sha256sum --quiet -c work/graph/BUILD.sha256 work/graph/native-v2
export QV_Q8_PLANES=${QV_Q8_PLANES:-1} QV_REPACK_HEAD=${QV_REPACK_HEAD:-1}
export QV_Q8_RESERVE_MIB=${QV_Q8_RESERVE_MIB:-310}
source deploy/profile.sh
source deploy/prefill_tp2.sh
exec "$QV_PYTHON" -Bu tools/prefill_bench.py "$@"
