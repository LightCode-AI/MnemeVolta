#!/usr/bin/env bash
set -euo pipefail
# Keep any credential out of helper subprocesses. Preserve even an empty
# value: only an unset QV_API_KEY disables authentication.
if [[ -v QV_API_KEY ]]; then export -n QV_API_KEY; fi
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
usage() { echo 'Usage: bash deploy/serve.sh [qwen4|qwen38|qwen38-tp|qwen38-single]' >&2; exit 2; }
[[ $# -le 1 ]] || usage
profile=${1-qwen4}
lock_workspace() {
    exec 9>work/inference.lock
    flock -n 9 || { echo 'Another process owns this build.' >&2; exit 2; }
}
check_idle() {
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z $apps ]] || { echo 'GPU workload detected; no processes were stopped.' >&2; exit 2; }
}
case $profile in
    qwen4)
        if [[ -v QV_KV || -v QV_CONTEXT || -v QV_Q38_MODE ]]; then
            echo 'QV_KV, QV_CONTEXT and QV_Q38_MODE are Qwen3.8 only.' >&2; exit 2
        fi ;;
    qwen38|qwen38-tp|qwen38-single)
        python=work/venv-q38/bin/python
        [[ -x $python ]] || { echo 'Missing Qwen3.8 venv; see docs/BUILD.md.' >&2; exit 2; }
        extra=()
        if [[ $profile == qwen38-single ]]; then extra=(--single-gpu); fi
        if [[ $profile == qwen38-tp ]]; then extra=(--tp); fi
        if [[ -v QV_Q38_MODE ]]; then extra+=(--execution "$QV_Q38_MODE"); fi
        lock_workspace
        check_idle
        if [[ -v QV_API_KEY ]]; then export QV_API_KEY; fi
        exec "$python" -Bu overlay/mlc-qwen4-exp/scripts/q38_serve.py \
            --port "${QV_PORT:-8092}" "${extra[@]}" --context "${QV_CONTEXT-8192}" --kv "${QV_KV-fp16}" ;;
    *) usage ;;
esac
source build/env.sh
source deploy/profile.sh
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
lock_workspace
sha256sum --quiet -c work/graph/BUILD.sha256
"$QV_PYTHON" build/prepare.py --verify-model
check_idle
if [[ -v QV_API_KEY ]]; then export QV_API_KEY; fi
exec "$QV_PYTHON" -Bu "$server" \
    --model "$QV_MODEL" --lib "$QV_GRAPH" --fast-512k --port "${QV_PORT:-8092}" "${extra[@]}"
