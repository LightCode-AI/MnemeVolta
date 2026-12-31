#!/usr/bin/env bash
set -euo pipefail
if [[ ${MV_MODEL-} == gemma4 ]]; then
    exec /bin/bash "${BASH_SOURCE[0]%/*}/gemma4.sh" serve "$@"
fi
# Keep any credential out of helper subprocesses. Preserve even an empty
# value: only an unset QV_API_KEY disables authentication.
if [[ -v QV_API_KEY ]]; then export -n QV_API_KEY; fi
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source build/env.sh
source deploy/profile.sh
[[ $# == 0 ]] || { echo 'Configure QV_PORT, QV_CONTEXT_CACHE_MIB, QV_VISION and optional QV_API_KEY via environment only.' >&2; exit 2; }
if [[ -v QV_CONTEXT_CACHE_MIB && ! $QV_CONTEXT_CACHE_MIB =~ ^[0123456789]+$ ]]; then
    echo 'QV_CONTEXT_CACHE_MIB must be a non-negative integer in MiB (0 disables caching).' >&2
    exit 2
fi
scripts="$QV_MLC/scripts"
server="$scripts/v100_qwen4_native_serve.py"
extra=()
case ${QV_VISION-0} in
    0) ;;
    1)
        projector="$QV_WORK/input/gguf/mmproj-F16.gguf"
        for file in "$scripts"/mneme_{image,vision}.py "$projector" "$MLC_LIBRARY_PATH/libmneme_vision.so"; do
            [[ -s $file ]] || { echo "Missing vision input: $file; see docs/BUILD.md." >&2; exit 2; }
        done
        extra=(--vision "$projector") ;;
    *) echo 'QV_VISION must be 0 or 1.' >&2; exit 2 ;;
esac
# tools/prepare.py copies the overlay once. Never pass a key to a legacy
# server that would silently ignore it and allow unauthenticated requests.
if [[ -v QV_API_KEY ]]; then
    if [[ ! -r $scripts/mneme_api.py || ! -r $scripts/mneme_chat.py ]] || ! grep -q 'validate_key(' "$server"; then
        echo 'Missing authentication support in the prepared overlay; see docs/DEPLOY.md.' >&2
        exit 2
    fi
fi
if [[ ! -f $scripts/mneme_cache.py || ! -r $scripts/mneme_cache.py ]]; then
    echo 'Missing mneme_cache.py; prepare a fresh overlay and rebuild the runtime. See docs/DEPLOY.md.' >&2
    exit 2
fi
exec 9>work/inference.lock
flock -n 9 || { echo 'Another process owns this build.' >&2; exit 2; }
sha256sum --quiet -c work/graph/BUILD.sha256
"$QV_PYTHON" build/prepare.py --verify-model
if [[ -f $QV_WORK/graph/native-v2 ]]; then
    echo 'Experimental v2 weights are restricted to the isolated text benchmark; HTTP deployment is not validated.' >&2
    exit 2
fi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $apps ]] || { echo 'GPU workload detected; no processes were stopped.' >&2; exit 2; }
if [[ -v QV_API_KEY ]]; then export QV_API_KEY; fi
exec "$QV_PYTHON" -Bu "$server" \
    --model "$QV_MODEL" --lib "$QV_GRAPH" --fast-512k --port "${QV_PORT:-8092}" "${extra[@]}"
