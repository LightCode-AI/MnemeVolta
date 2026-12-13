"""Exercise NCCL and the real PLE table in the MLC runtime without the TVM compiler."""

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np
import tvm
from tvm.runtime import disco
from tvm.runtime.disco import _ffi_api


class RawProcessSession(disco.ProcessSession):
    """Use raw PackedFunc references; avoid mutable Python attributes on DRef subclasses."""

    def get_global_func(self, name):
        ref = _ffi_api.SessionGetGlobalFunc(self, name)
        return lambda *args: self.call_packed(ref, *args)

    def _get_cached_method(self, name):
        return self.get_global_func(name)

    def _clear_ipc_memory_pool(self):
        name = "runtime.disco.cuda_ipc.cuda_ipc_memory_allocator_clear"
        if tvm.get_global_func(name, allow_missing=True) is not None:
            self.get_global_func(name)()

    def load_vm_module(self, path, device=None):
        return self.get_global_func("runtime.disco.load_vm_module")(path, device)

    def vm_function(self, module, name):
        ref = self.get_global_func("ffi.ModuleGetFunction")(module, name, False)
        return lambda *args: self.call_packed(ref, *args)


def load_mlc_runtime():
    return ctypes.CDLL(str(Path(os.environ["MLC_LIBRARY_PATH"]) / "libmlc_llm.so"))


def worker():
    runtime = load_mlc_runtime()
    assert runtime
    tvm.get_global_func("runtime.disco.WorkerProcess")(*map(int, sys.argv[1:]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ple-dir", type=Path, required=True)
    args = p.parse_args()
    runtime = load_mlc_runtime()
    assert runtime
    session = RawProcessSession(2, entrypoint="v100_distributed_ple_runtime")
    try:
        session.init_ccl("nccl", 0, 1)
        out = session.empty((8,), "float16")
        source = session.empty((8,), "float16")
        for rank in range(2):
            source.debug_copy_from(rank, np.full((8,), 1 + rank, dtype=np.float16))
        session.allreduce(source, out)
        for rank in range(2):
            np.testing.assert_array_equal(out.debug_get_from_remote(rank).numpy(), np.full(8, 3))

        key = "qwen4_ngram_table_0"
        opened = session.get_global_func("mlc.disk_table.open_for_model")(str(args.ple_dir.resolve()))
        ids = session.empty((4,), "int32")
        output = session.empty((4, 128), "float16")
        requested = np.array([0, 123456, 160003583, 123456], dtype=np.int32)
        for rank in range(2):
            if opened.debug_get_from_remote(rank) != 1:
                raise RuntimeError(f"worker {rank} did not open the PLE GGUF")
            ids.debug_copy_from(rank, requested)
        session.get_global_func("vm.builtin.mlc_disk_table_gather")(ids, key, output)
        result = [output.debug_get_from_remote(rank).numpy() for rank in range(2)]
        np.testing.assert_array_equal(result[0].view(np.uint16), result[1].view(np.uint16))
        np.testing.assert_array_equal(result[0][1], result[0][3])
        assert np.isfinite(result[0]).all()
        print(json.dumps({"status": "pass", "gpus": 2, "nccl_fp16_sum": 3,
                          "matched_rows": requested.tolist(), "output_dtype": str(result[0].dtype)},
                         indent=2))
    finally:
        session.shutdown()


if __name__ == "__main__":
    if len(sys.argv) == 6 and all(a.isdigit() for a in sys.argv[1:]):
        worker()
    else:
        main()
