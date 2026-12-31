#!/usr/bin/env bash
# Gemma shares the project inference lock with Qwen. No systemd changes.
set -euo pipefail
umask 077
if [[ -v QV_API_KEY ]];then export -n QV_API_KEY;fi
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=${MV_G4_WORK:-"$PWD/work/gemma4"}
src="$PWD/overlay/mlc-qwen4-exp/scripts"
gguf=${MV_G4_GGUF:-"$PWD/work/input/gguf"}
python=${MV_PYTHON:-"$PWD/.venv/bin/python"}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p work
exec 9>work/inference.lock
exec 7>"$out/inference.lock"
# A custom work directory may point to the project lock itself.
if ! flock -n 9 || { [[ ! "$out/inference.lock" -ef work/inference.lock ]] && ! flock -n 7; }; then
    echo "An inference or build job is running." >&2
    exit 2
fi
(cd "$out" && sha256sum --quiet -c native.sha256)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $apps ]] || { echo "GPU workload detected, no processes stopped." >&2;exit 2; }
args=(--model "$gguf/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
      --weights "$out" --lib "$out/libmneme_gemma4.so")
case ${MV_G4_MTP:-0} in
    0) ;;
    1|3) args+=(--draft "$gguf/mtp-gemma-4-26B-A4B-it.gguf" --proposals "$MV_G4_MTP");;
    *) echo "MV_G4_MTP must be 0, 1 or 3" >&2;exit 2;;
esac
case ${MV_G4_VISION:-0} in
    0) ;;
    1) args+=(--vision "$gguf/mmproj-Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf");;
    *) echo "MV_G4_VISION must be 0 or 1" >&2;exit 2;;
esac
case ${1:-serve} in
    serve)
        if [[ $# -gt 0 ]];then shift;fi
        if [[ -v QV_PORT ]];then args+=(--port "$QV_PORT");fi
        if [[ -v QV_API_KEY ]];then export QV_API_KEY;fi
        exec "$python" -Bu "$src/gemma4_native_serve.py" "${args[@]}" "$@";;
    bench)
        shift
        exec "$python" -Bu tools/gemma4_bench.py "${args[@]}" "$@";;
    retrieval)
        shift
        [[ ${MV_G4_MTP:-0} == 0 ]] || { echo 'Disable MTP for recall checks.' >&2;exit 2; }
        exec "$python" -Bu tools/gemma4_retrieval.py "${args[@]}" "$@";;
    *) echo "Usage: bash deploy/gemma4.sh [serve|bench|retrieval] [options]" >&2;exit 2;;
esac
