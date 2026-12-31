#!/usr/bin/env bash
# Build the native Gemma backend without loading the Qwen graph or starting a service.
set -euo pipefail
umask 077
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=${MV_G4_WORK:-"$PWD/work/gemma4"}
mkdir -p "$out"
exec 7>"$out/inference.lock"
flock -n 7 || { echo "Another process owns this Gemma build." >&2; exit 2; }
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PYTHONDONTWRITEBYTECODE=1
python=${MV_PYTHON:-"$PWD/.venv/bin/python"}
src=overlay/mlc-qwen4-exp
case ${1:-build} in
    build)
        [[ $# -le 1 ]] || { echo 'Gemma 4 build takes no extra arguments.' >&2;exit 2; }
        "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_70 --expt-relaxed-constexpr -lineinfo \
          -Xcompiler=-fPIC --shared "$src/cpp/gemma4/runtime.cu" -lcublas \
          -o "$out/libmneme_gemma4.so.new"
        mv "$out/libmneme_gemma4.so.new" "$out/libmneme_gemma4.so"
        (cd "$out" && sha256sum libmneme_gemma4.so > native.sha256)
        ;;
    test)
        [[ $# == 1 ]] || { echo 'Gemma 4 test takes no extra arguments.' >&2;exit 2; }
        "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_70 --expt-relaxed-constexpr -lineinfo \
          "$src/cpp/gemma4/verify_attention.cu" -lcublas -o "$out/verify_attention"
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        [[ -z $apps ]] || { echo 'GPU workload detected, no processes stopped.' >&2;exit 2; }
        export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        "$out/verify_attention"
        ;;
    check)
        shift
        if [[ ${1-} == --check ]]; then shift; fi
        "$python" -B "$src/scripts/gemma4_gguf.py" --gguf "${MV_G4_GGUF:-$PWD/work/input/gguf}" \
            --out "$out" "$@"
        ;;
    *) echo "Usage: bash build/gemma4.sh [build|test|check [--roles main mtp vision]]" >&2;exit 2;;
esac
