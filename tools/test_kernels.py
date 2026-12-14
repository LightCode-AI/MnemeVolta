"""Test the two-rank preparation contract without importing TVM or CUDA."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
from mneme_kernels import close_planes, plane_plan, prepare_planes


def params(rows):
    out = []
    for i, n in enumerate(rows):
        for field, shape in (('rows', [n, 2]), ('columns', [2048]), ('packed', [2176 * n])):
            out.append(dict(name=f'weight{i}.{field}', shape=shape))
    return out


class Ref:
    def __init__(self, a, b):
        self.values = (a, b)

    def debug_get_from_remote(self, rank):
        return self.values[rank]


class Target:
    def __init__(self):
        self.slots = [SimpleNamespace(index=i, length=0) for i in range(2)]
        self.config = {'quantization': 'gguf_q4_k_m'}
        self.params = params([6176] * 30 + [2048] * 40)
        self.cache = object()
        self.calls = []
        self.session = SimpleNamespace(_sync_worker=lambda rank: self.calls.append(('sync', rank)))
        self.free = Ref(1, 1)
        self.reserved = [Ref(1, 1), Ref(1, 1)]
        self.invalid = False

    def vm(self, name):
        assert name == '_metadata'
        return lambda: Ref(json.dumps({'params': self.params}), None)

    def call(self, name):
        if name == 'mlc.qwen4_long_cache.resident_bytes':
            return lambda cache, slot: self.reserved[slot]
        if name == 'vm.builtin.tuple_getitem':
            return lambda table, i: table[i]['shape']
        if name == 'mlc.gguf_native.planes.open':
            def open_slab(size):
                self.calls.append(('open', size))
                return self.free
            return open_slab
        if name == 'mlc.gguf_native.planes.prepare':
            def prepare(packed, rows, columns):
                n = rows[0]
                assert rows == [n, 2] and packed == [2176*n] and columns == [2048]
                self.calls.append(('prepare', n))
                return Ref(n, 0 if self.invalid else n)
            return prepare
        if name == 'mlc.gguf_native.planes.close':
            def close():
                self.calls.append(('close',))
                return Ref(1, 1)
            return close
        raise AssertionError(name)


@patch.dict('os.environ', MLC_NATIVE_Q8_PLANES='1', MLC_NEXT_EXPAND='0')
class KernelTests(unittest.TestCase):
    def test_selected_shapes_only(self):
        spec = params([6176, 4608, 2048, 2048, 2048])
        spec[-1]['shape'] = [42]
        spec[-5]['shape'] = [256]
        self.assertEqual(plane_plan(spec), [(2, 0, 1, 6176), (8, 6, 7, 2048)])
        with self.assertRaises(ValueError):
            plane_plan(spec + spec)

    def test_open_once_then_sync_both(self):
        target = Target()
        self.assertEqual(prepare_planes(target), 581427200)
        self.assertEqual(target.calls, [('open', 581427200)] + [('prepare', 6176)]*30 +
                         [('prepare', 2048)]*40 + [('sync', 0), ('sync', 1)])
        close_planes(target)
        self.assertEqual(target.calls[-1], ('close',))

    def test_low_memory_and_invalid_descriptors_release_both(self):
        for invalid in (False, True):
            target = Target()
            target.invalid = invalid
            if not invalid:
                target.free = Ref(0, 1)
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(prepare_planes(target), 0)
            self.assertEqual(target.calls[-1], ('close',))
            self.assertEqual(len(target.calls), 3 if invalid else 2)

    def test_slot_preconditions(self):
        target = Target()
        target.reserved[1] = Ref(1, 0)
        with self.assertRaisesRegex(RuntimeError, 'reserve both'):
            prepare_planes(target)
        target.slots[0].length = 1
        with self.assertRaisesRegex(RuntimeError, 'empty'):
            prepare_planes(target)
        self.assertEqual(target.calls, [])

    def test_baseline_never_opens_slab(self):
        with patch.dict('os.environ', MLC_NATIVE_Q8_PLANES='0'):
            self.assertEqual(prepare_planes(None), 0)


if __name__ == '__main__':
    unittest.main()
