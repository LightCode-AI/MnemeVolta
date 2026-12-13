"""Opt-in V100 tests covering the C++ long-cache ABI and transactional causality."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

if os.environ.get("MLC_TEST_VOLTA_CACHE") != "1":
    pytest.skip("requires the experimental runtime and two V100 GPUs", allow_module_level=True)

import tvm

import mlc_llm  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from v100_distributed_ple_runtime import RawProcessSession  # noqa: E402


@pytest.fixture(scope="module")
def session():
    s = RawProcessSession(2, entrypoint="mlc_llm.cli.worker")
    s.init_ccl("nccl", 0, 1)
    try:
        yield s
    finally:
        s.shutdown()


def rpc(session, name, *args):
    return session.get_global_func(name)(*args)


def put(session, x):
    t = session.empty(x.shape, str(x.dtype))
    for i in range(2):
        t.debug_copy_from(i, x)
    return t


def append(session, cache, slot, values, tentative=False, *, start=0, selected_group=None):
    n = len(values)
    q = np.zeros((1, n, 8, 256), dtype=np.float16)
    k = np.zeros((1, n, 1, 256), dtype=np.float16)
    v = np.broadcast_to(np.array(values, dtype=np.float16)[None, :, None, None], (1,n,1,256)).copy()
    iq = np.zeros((1, n, 4, 128), dtype=np.float16)
    ik = np.zeros((1, n, 1, 128), dtype=np.float16)
    if selected_group is not None:
        iq[..., 0] = 1
        pos = np.arange(start, start + n)
        ik[0, pos // 4 == selected_group, 0, 0] = 8
    scale = np.ones((128,), dtype=np.float16)
    rpc(session, "mlc.qwen4_long_cache.begin", cache, slot, n, tentative)
    out = session.empty(q.shape, "float16")
    rpc(session, "vm.builtin.mlc_qwen4_long_attention", cache, 0,
        *(put(session, x) for x in (q, k, v, iq, ik, scale)), out)
    rpc(session, "mlc.qwen4_long_cache.end", cache)
    a = out.debug_get_from_remote(0).numpy()
    np.testing.assert_array_equal(a, out.debug_get_from_remote(1).numpy())
    return a.reshape(n, -1)[:, 0]


def test_two_slots_and_rejected_rows(session):
    cache = rpc(session, "vm.builtin.mlc_qwen4_long_cache_create", 1, 2, 4096,
                128, 10_000_000.0, 64, 2048, 1e-6, "float16")
    np.testing.assert_array_equal(append(session, cache, 0, [2, 6, 10]), [2, 4, 6])
    np.testing.assert_array_equal(append(session, cache, 1, [80, 120]), [80, 100])
    np.testing.assert_allclose(append(session, cache, 0, [14, 22, 9999], True)[:2], [8, 10.8], atol=0.01)
    rpc(session, "mlc.qwen4_long_cache.accept", cache, 2)
    np.testing.assert_array_equal(append(session, cache, 0, [18]), [12])
    np.testing.assert_array_equal(append(session, cache, 1, [100]), [100])
    rpc(session, "mlc.qwen4_long_cache.rollback", cache, 0, 1)
    np.testing.assert_allclose(append(session, cache, 0, [0]), [9], atol=0.01)
    lens = [rpc(session, "mlc.qwen4_long_cache.length", cache, i).debug_get_from_remote(0)
            for i in range(2)]
    assert lens == [6, 3]


@pytest.mark.parametrize("fmt", ["seal4", "seal42", "seal2"])
def test_sealed_chunk_and_wrap_transaction(session, fmt):
    def create(cache_format):
        return rpc(session, "vm.builtin.mlc_qwen4_long_cache_create", 1, 2, 896,
                   128, 10_000_000.0, 0, 4, 1e-6, cache_format)

    cache, oracle, dense = create(fmt), create(fmt), create("float16")
    # This index deliberately selects old group 48, not the all-zero tie at sink
    # group 0. Its value is far from both the sink and the current dense window.
    group = 48
    prompt = [64.0 if 192 <= i < 208 else 2.0 for i in range(607)]
    for chunk in range(0, len(prompt), 128):
        values = prompt[chunk:chunk + 128]
        append(session, cache, 0, values, start=chunk, selected_group=group)
    for chunk in range(0, len(prompt), 37):
        append(session, oracle, 0, prompt[chunk:chunk + 37], start=chunk, selected_group=group)
        append(session, dense, 0, prompt[chunk:chunk + 37], start=chunk, selected_group=group)
    np.testing.assert_array_equal(append(session, cache, 1, [70, 80]), [70, 75])
    candidates = [1.0, 100.0, 200.0, 300.0, -100.0, -200.0, -300.0, 2000.0]
    trial = append(session, cache, 0, candidates, True, start=607, selected_group=group)
    rpc(session, "mlc.qwen4_long_cache.accept", cache, 1)
    actual = append(session, oracle, 0, candidates[:1], start=607, selected_group=group)
    original = append(session, dense, 0, candidates[:1], start=607, selected_group=group)
    np.testing.assert_array_equal(original, [64])
    # A lossy two-bit codec is not required to reconstruct 64 exactly. This
    # separate bound still rejects a missing packed read (zero or a tail row).
    np.testing.assert_allclose(actual, original, atol=6.0, rtol=0)
    np.testing.assert_allclose(trial[:1], actual, atol=0.008, rtol=0)
    assert rpc(session, "mlc.qwen4_long_cache.length", cache, 0).debug_get_from_remote(0) == 608
    follow = [5.0, 7.0, 12.0, 8.0]
    np.testing.assert_allclose(append(session, cache, 0, follow, start=608, selected_group=group),
                               append(session, oracle, 0, follow, start=608, selected_group=group),
                               atol=0.008, rtol=0)
    np.testing.assert_allclose(append(session, cache, 1, [60]), [70], atol=0.008)


def test_seal4_bulk_append_preserves_per_row_visibility(session):
    def create(chunk):
        return rpc(session, "vm.builtin.mlc_qwen4_long_cache_create", 1, 2, 2048,
                   chunk, 10_000_000.0, 0, 4, 1e-6, "seal4")

    bulk, reference = create(1024), create(128)
    # Pick a group which crosses the seal boundary inside the bulk append.
    group = 48
    values = np.where((np.arange(1008) >= 192) & (np.arange(1008) < 208), 64, 2)
    actual = append(session, bulk, 0, values, selected_group=group)
    expected = np.concatenate([
        append(session, reference, 0, values[i:i + 128], start=i, selected_group=group)
        for i in range(0, len(values), 128)
    ])
    np.testing.assert_array_equal(actual, expected)
    for cache in (bulk, reference):
        np.testing.assert_array_equal(append(session, cache, 1, [70, 80]), [70, 75])
    trial = [9, 5, 8, 7, 1, 2, 3, 4]
    append(session, bulk, 0, trial, True, start=len(values), selected_group=group)
    rpc(session, "mlc.qwen4_long_cache.accept", bulk, 0)
    lhs = append(session, bulk, 0, trial, start=len(values), selected_group=group)
    rhs = append(session, reference, 0, trial, start=len(values), selected_group=group)
    np.testing.assert_array_equal(lhs, rhs)
