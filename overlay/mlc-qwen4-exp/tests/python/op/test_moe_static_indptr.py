"""Regression for fixed-width speculative verification MoE routing."""

import numpy as np
import tvm
from tvm import relax
from tvm.relax.frontend import nn

from mlc_llm.op.moe_misc import get_indptr


def test_indptr_static_verify_batch():
    class Indptr(nn.Module):
        def forward(self, cumsum):
            return get_indptr(cumsum, 3, 8, inclusive=False, out_dtype="int32")

    mod, _ = Indptr().export_tvm({"forward": {"cumsum": nn.spec.Tensor([24], "int32")}})
    vm = relax.VirtualMachine(relax.build(mod, target="llvm"), tvm.cpu())
    raw = tvm.runtime.tensor(np.arange(1, 25, dtype=np.int32))
    np.testing.assert_array_equal(vm["forward"](raw).numpy(), [0, 8, 16, 24])
