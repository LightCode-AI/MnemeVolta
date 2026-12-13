#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$QV_ROOT"
if (( $# > 1 )) || [[ $# == 1 && $1 != --check ]]; then
    echo '用法：bash build/pack.sh [--check]' >&2; exit 2
fi
for file in "$QV_PYTHON" "$QV_MLC/scripts/qwen4_native_gguf_pack.py" \
            "$QV_MLC/scripts/qwen4_gguf_to_mlc.py" "$TVM_LIBRARY_PATH/libtvm.so" \
            "$MLC_LIBRARY_PATH/libmlc_llm_module.so" \
            "$QV_WORK/input/hf"/{config.json,generation_config.json,tokenizer-compat/tokenizer.json}; do
    [[ -s $file ]] || { echo "缺少文件：$file，请参照 docs/BUILD.md" >&2; exit 2; }
done
export HF_HUB_OFFLINE=1 QWEN4_VOLTA_LONG_CACHE=1
exec "$QV_PYTHON" build/prepare.py "$@"
