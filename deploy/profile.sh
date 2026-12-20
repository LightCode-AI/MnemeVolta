#!/usr/bin/env bash
# Source after build/env.sh. Match the ram64-512k kernel profile, not host paths.
for key in ${!MLC_NATIVE_@} ${!MLC_SEAL_@} ${!MLC_VOLTA_@} ${!MLC_QSA_@} ${!MLC_TP2_@}; do
    unset "$key"
done
unset MV_BOOST_PP MV_BOOST_MHC MV_BOOST_ATTN MV_BOOST_IO MV_BOOST_TG MV_GATE_FMA
unset MV_WRITE_FAST MV_TWIN_DENSE MV_TWIN_PLE MLC_GDN_PIPE_STAGES NCCL_BUFFSIZE
unset MV_DIRECT_EMBED MLC_NEXT_DEQUANT
unset MLC_NEXT_PP MLC_NEXT_TG MLC_NEXT_EXPAND MV_WRITE_FMA MV_MOE_FMA MV_PAIR_MHC
unset MV_SINGLE_2048 MV_SINGLE_6176 MV_SINGLE_HEAD MV_PAIR_2048 MV_PAIR_6176 MV_PAIR_HEAD
unset MLC_HOST_PLE_DECODE MLC_GDN_PIPE_COLUMNS MLC_DISK_TABLE_TRACE
# Pair the runtime with the compiled graph, including in the benchmark drivers.
if [[ ! -r ${QV_WORK:?source build/env.sh first}/graph/kernels ]]; then
    echo 'Missing graph profile; rebuild the runtime and graph in a fresh workspace.' >&2
    return 2
fi
if [[ ! -r $QV_WORK/graph/runtime-abi || $(<"$QV_WORK/graph/runtime-abi") != qwen4-tp2-wide-v2 ]]; then
    echo 'Mismatch: rebuild the runtime, graph and service together in a fresh workspace.' >&2
    return 2
fi
IFS= read -r compiled_kernels < "$QV_WORK/graph/kernels" || return 2
if [[ ${QV_KERNELS-$compiled_kernels} != "$compiled_kernels" ]]; then
    echo 'QV_KERNELS does not match the compiled graph.' >&2
    return 2
fi
case $compiled_kernels in
    optimized)
        export MLC_NATIVE_PARAM_ARENA=1 MLC_NATIVE_MAP_EMBED=1 MLC_NATIVE_DISABLE_REPACK=1
        export MLC_SEAL_COMPACT_WORKSPACE=1 MLC_TP2_EXCHANGE_SCHEDULE=overlap
        export MLC_NATIVE_Q8_PLANES=1 MLC_NATIVE_LOCAL_TOP1=0
        export MLC_NEXT_PP=1 MLC_NEXT_TG=4 MLC_NEXT_EXPAND=1
        export MV_BOOST_PP=67 MV_BOOST_MHC=2 MV_BOOST_ATTN=1 MV_BOOST_IO=1 MV_BOOST_TG=8 MV_GATE_FMA=1
        export MV_WRITE_FAST=2 MV_TWIN_DENSE=1 MLC_GDN_PIPE_STAGES=2 MLC_SEAL_SPLIT_FAST=1 MLC_VOLTA_BULK_PAIR=1
        export MLC_TP2_BULK=3 MLC_VOLTA_SCAN_V2=2
        export MV_TWIN_PLE=1 MLC_NATIVE_PLE_PARALLEL=2 MLC_NEXT_DEQUANT=1
        export MLC_QSA_TOP_V2=256 MV_DIRECT_EMBED=1
        export MV_WRITE_FMA=1 MV_MOE_FMA=1 MV_PAIR_MHC=3
        export MV_SINGLE_2048=14 MV_SINGLE_6176=4 MV_SINGLE_HEAD=14
        export MV_PAIR_2048=16 MV_PAIR_6176=7 MV_PAIR_HEAD=16 ;;
    baseline) export MLC_NATIVE_Q8_PLANES=0 ;;
    *) echo 'Unknown kernel profile.' >&2; return 2 ;;
esac
export QV_COMPILED_KERNELS="$compiled_kernels"
if [[ $compiled_kernels == optimized ]]; then
    # New manifest builds start on original blocks, without rewriting the head.
    planes_default=1
    if [[ -f $QV_WORK/graph/native-v2 ]]; then planes_default=0; fi
    case ${QV_Q8_PLANES-$planes_default} in
        0) export MLC_NATIVE_Q8_PLANES=0 MLC_NEXT_EXPAND=0 ;;
        1) export MLC_NATIVE_Q8_PLANES=1 MLC_NEXT_EXPAND="${QV_REPACK_HEAD-$planes_default}" ;;
        *) echo 'QV_Q8_PLANES must be 0 or 1' >&2; return 2 ;;
    esac
    [[ $MLC_NEXT_EXPAND == 0 || $MLC_NEXT_EXPAND == 1 ]] || return 2
    unset planes_default
fi
unset compiled_kernels
export MLC_NATIVE_SERVICE_PROFILE=ram64-512k MLC_TP2_EXCHANGE=1
export MLC_NATIVE_BLAS_PREFILL=1 MLC_NATIVE_DECODE_FAST=qwen4-dense MLC_NATIVE_DOWN_PAIR=1
export MLC_NATIVE_EXACT_GROUP=1 MLC_NATIVE_EXACT_Q8=tall MLC_NATIVE_EXACT_TILED=1
export MLC_NATIVE_GDN_STEP=2 MLC_NATIVE_GROUP_WMMA_V2=1 MLC_NATIVE_GROUP_WMMA_V3=1
export MLC_NATIVE_HOST64=1 MLC_NATIVE_IDENTITY_COLUMNS=1 MLC_NATIVE_MHC_PIPELINE=wide32
export MLC_NATIVE_MHC_UP_V3=1 MLC_NATIVE_MIX_VECTOR=1 MLC_NATIVE_PLE_PAGES=1
export MLC_NATIVE_PLE_READAHEAD=1 MLC_NATIVE_Q8_DIRECT=1 MLC_NATIVE_ROUTE_PAIR=1
export MLC_NATIVE_ROUTE_PAIR_V3=1 MLC_NATIVE_SHARE_MAPS=1 MLC_NATIVE_TC_MIN_ROWS=512
export MLC_NATIVE_WARP_ROUTER=merge MLC_NATIVE_WIDE_DOT=exact MLC_NATIVE_WMMA_PREFILL=1
export MLC_QSA_COMPACT_SORT=1 MLC_QSA_SHORT_SORT=1 MLC_QSA_SPLIT_TOP=1
export MLC_SEAL_BULK_SPLIT=1 MLC_SEAL_PAIR_GATHER=1 MLC_SEAL_REUSE_GATHER=1 MLC_SEAL_SPLIT_ENCODE=1
export MLC_VOLTA_BULK_FAST=h8w4 MLC_VOLTA_GATHER_SCAN=1 MLC_VOLTA_ROPE_TABLE=1 MLC_VOLTA_SCAN_FAST=1
export NCCL_P2P_DISABLE=1 NCCL_SOCKET_IFNAME=lo
if [[ $QV_COMPILED_KERNELS == optimized ]]; then
    export NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=8 NCCL_BUFFSIZE=524288
else
    export NCCL_PROTO=LL NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4
fi
