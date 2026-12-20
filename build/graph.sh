#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$QV_ROOT"
[[ $# == 0 ]] || { echo '用法：bash build/graph.sh' >&2; exit 2; }
[[ ! -e work/graph && ! -L work/graph ]] || { echo '拒绝覆盖 work/graph' >&2; exit 2; }
libs=(work/tvm-build/libtvm{,_runtime}.so work/mlc-build/libmlc_llm{,_module}.so work/mlc-build/libmneme_vision.so)
metadata=(work/model/{mlc-chat-config.json,mlc-disk-tables.json,tokenizer.json,gguf-native-layout.json}
          work/model/shard-{0,1}/tensor-cache.json)
for file in "$QV_PYTHON" "$CUDA_HOME/bin/nvcc" "${libs[@]}" "${metadata[@]}"; do
    [[ -s $file ]] || { echo "缺少文件：$file" >&2; exit 2; }
done
"$QV_PYTHON" build/prepare.py --verify-model
unset MLC_MULTI_ARCH QWEN4_SM70_GDN_PROJECTED QWEN4_BATCH_VERIFY QWEN4_DEBUG
unset QWEN4_HOST_PLE_DECODE QWEN4_LOCAL_TOP1 QWEN4_NGRAM_SHARDS
export QWEN4_NATIVE_GGUF_LAYOUT="$QV_MODEL/gguf-native-layout.json"
export QWEN4_VOLTA_LONG_CACHE=1 MLC_MOE_GEMM_V2=0
unset QWEN4_PUSH_SHARED QWEN4_PUSH_RESIDUAL QWEN4_PUSH_NORM QWEN4_PUSH_COMBINE
unset QWEN4_TP2_BULK QWEN4_GDN_DEST
export MLC_MOE_FUSED_COMBINE=1
case ${QV_KERNELS-optimized} in
    optimized)
        export QWEN4_TP2_BULK=1 QWEN4_GDN_DEST=1
        export QWEN4_CAPTURE_TP2=1 QWEN4_SM70_GDN_FRONT=1 QWEN4_DFLASH2_TARGET=0
        export QWEN4_LOCAL_TOP1=0 QWEN4_PAIRED_DECODE=1
        export QWEN4_PUSH_SHARED=1 QWEN4_PUSH_RESIDUAL=1 QWEN4_PUSH_NORM=1 QWEN4_PUSH_COMBINE=1 ;;
    baseline)
        export QWEN4_CAPTURE_TP2=0 QWEN4_SM70_GDN_FRONT=0 QWEN4_DFLASH2_TARGET=1 QWEN4_PAIRED_DECODE=0 ;;
    *) echo 'QV_KERNELS must be optimized or baseline' >&2; exit 2 ;;
esac
export QWEN4_NATIVE_CAPTURE_WEIGHTS=1 QWEN4_VOLTA_ROUTER_TOPK=1 QWEN4_TP2_EXCHANGE=1
export QWEN4_NATIVE_ROUTED_SWIGLU=1 QWEN4_MHC_FUSED_SILU=1 QWEN4_MHC_FUSED_UP=1
export QWEN4_SM70_GDN_SERIAL_PIPE=1 QWEN4_SM70_QKV_NORM=1 QWEN4_SM70_GDN_V_TILE=16
export QWEN4_CAPTURE_FUSED=1 QWEN4_SM70_GDN_STEP=1
opt='flashinfer=0;cublas_gemm=0;faster_transformer=0;cudagraph=1;cutlass=0;ipc_allreduce_strategy=NONE'
device=cuda:1
case ${QV_OFFLINE_SM70-0} in
1)
    export CUDA_VISIBLE_DEVICES=''
    device='{"kind":"cuda","arch":"sm_70","thread_warp_size":32,"max_num_threads":1024,"max_threads_per_block":1024,"max_shared_memory_per_block":49152}' ;;
0)
"$QV_PYTHON" - <<'PY'
import tvm
for i in range(2):
    card = tvm.cuda(i)
    if not card.exist or str(card.compute_version) != '7.0':
        raise SystemExit(f'cuda:{i} 不可用或不是 SM70，请检查 CUDA_VISIBLE_DEVICES')
    print(i, card.device_name, card.compute_version)
PY
    ;;
*) echo 'QV_OFFLINE_SM70 must be 0 or 1' >&2; exit 2 ;;
esac
stage=$(mktemp -d "$QV_WORK/.graph-XXXXXXXX")
echo "编译日志：$stage/compile.log"
cp "$QV_MODEL/mlc-chat-config.json" "$stage/"
"$QV_PYTHON" -m mlc_llm compile "$stage/mlc-chat-config.json" --device "$device" --opt "$opt" \
    --output "$stage/${QV_GRAPH##*/}" 2>&1 | tee "$stage/compile.log"
test -s "$stage/${QV_GRAPH##*/}"
"$QV_PYTHON" - "$stage/${QV_GRAPH##*/}" "${QV_KERNELS-optimized}" <<'PY'
from pathlib import Path
import re
import sys
blob = Path(sys.argv[1]).read_bytes()
for symbol in (b'mlc.gguf_native.capture.tp2_write', b'mlc.gguf_native.capture.gdn_front',
               b'vm.builtin.mlc_qwen4_gdn_chunk_into', b'vm.builtin.mlc_qwen4_tp2_bulk',
               b'mlc.gguf_native.capture.gdn_tail', b'mlc.gguf_native.capture.router_weights',
               b'mlc.gguf_native.capture.parallel_gate', b'mlc.gguf_native.capture.parallel_down',
               b'vm.builtin.mlc_gguf_native_gate_prefill', b'mlc.gguf_native.capture.moe_tail', b'batch_decode_pair', b'batch_decode_b4', b'batch_decode_b8', b'batch_decode_b8_local'):
    if bool(re.search(rb'(?<![a-zA-Z0-9_])' + re.escape(symbol) + rb'(?![a-zA-Z0-9_])', blob)) != (sys.argv[2] == 'optimized'):
        raise SystemExit(f'Unexpected graph dispatch for {symbol!r}')
PY
printf '%s\n' "${QV_KERNELS-optimized}" > "$stage/kernels"
printf '%s\n' 'qwen4-tp2-wide-v2' > "$stage/runtime-abi"
schema=$("$QV_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["schema_version"])' "$QV_MODEL/gguf-native-layout.json")
[[ $schema == 1 || $schema == 2 ]] || { echo 'Unknown layout schema.' >&2; exit 2; }
if [[ $schema == 2 ]]; then
    [[ ${QV_KERNELS-optimized} == optimized ]] || { echo 'v2 requires optimized graph' >&2; exit 2; }
    sha256sum "$QV_MODEL/gguf-native-layout.json" > "$stage/native-v2"
    metadata+=(work/graph/native-v2)
fi
mv -nT -- "$stage" work/graph
[[ ! -d $stage ]] || { echo '目标目录已存在，未发布' >&2; exit 2; }
sha256sum work/graph/qwen4-v100-native.so work/graph/kernels work/graph/runtime-abi "${libs[@]}" "${metadata[@]}" > work/graph/BUILD.sha256
sha256sum -c work/graph/BUILD.sha256
