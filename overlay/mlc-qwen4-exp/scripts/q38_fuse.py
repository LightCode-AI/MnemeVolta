# SPDX-License-Identifier: Apache-2.0
"""Small FP32 TP2 operations. The parallel reductions change summation order."""

from pathlib import Path
import cupy as cp
import numpy as np


@cp.memoize(for_each_device=True)
def _ops():
    source = Path(__file__).resolve().parents[1] / 'cpp/qwen38/fuse.cu'
    mod = cp.RawModule(code=source.read_text(encoding='utf-8'), options=('--std=c++17',))
    return {key: mod.get_function(key) for key in ('rms5120', 'swiglu', 'rates_q8')}


def norm(x, w):
    if (x.ndim != 2 or x.shape[1] != 5120 or w.shape != (5120,) or
            any(t.dtype != cp.float32 or not t.flags.c_contiguous or t.data.ptr % 16 for t in (x, w))):
        from q38_model import _norm
        return _norm(x, w)
    out = cp.empty_like(x)
    _ops()['rms5120']((len(x),), (256,), (x, w, out))
    return out


def swiglu(gate, up):
    """Consume the private gate projection buffer in place."""
    if gate.shape != up.shape or any(t.dtype != cp.float32 or not t.flags.c_contiguous for t in (gate, up)):
        raise ValueError('Expected matching contiguous FP32 matrices')
    n = gate.size
    _ops()['swiglu'](((n + 255) // 256,), (256,), (gate, up, np.int32(n)))
    return gate


def rates(x, a, b):
    if (x.shape != (1, 5120) or x.dtype != cp.float32 or not x.flags.c_contiguous or
            any(q != 8 or p.shape != (24, 5440) or p.dtype != cp.uint8 or p.data.ptr % 2
                or not p.flags.c_contiguous for p, q in (a, b))):
        from q38_model import _project
        return _project(x, a), _project(x, b)
    alpha = cp.empty((1, 24), cp.float32)
    beta = cp.empty_like(alpha)
    _ops()['rates_q8']((48,), (256,), (x, a[0], b[0], alpha, beta))
    return alpha, beta
