"""CPU-only vision input, layout, integrity, and native boundary checks."""
import ctypes as ct
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
import mneme_vision as vision


class VisionTests(unittest.TestCase):
    def test_wrong_size_or_digest_before_loading_library(self):
        with patch.object(ct, 'CDLL') as load:
            with self.assertRaisesRegex(ValueError, 'size'):
                vision.Vision(__file__, __file__)
            with patch.object(vision, 'WEIGHTS_BYTES', Path(__file__).stat().st_size):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    vision.Vision(__file__, __file__)
            load.assert_not_called()

    def test_rgb_only(self):
        for data in (b'', bytes(vision.RGB_BYTES - 1), bytes(vision.RGB_BYTES + 1),
                     'x' * vision.RGB_BYTES, np.zeros(vision.RGB_BYTES, np.uint16)):
            with self.assertRaises(ValueError):
                vision._patches(data)

    def test_temporal_planes_and_merge_order(self):
        rgb = np.random.default_rng(42).integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        x = vision._patches(rgb.tobytes())
        self.assertEqual(x.shape, (1024, 1536))
        self.assertTrue(x.flags.c_contiguous)
        self.assertEqual(x.dtype, np.float16)
        np.testing.assert_array_equal(x[:, :768], x[:, 768:])
        for n in (0, 1, 2, 3, 4, 64, 1023):
            y, z = divmod(n // 4, 16)
            row, col = y * 32 + n % 4 // 2 * 16, z * 32 + n % 2 * 16
            crop = rgb[row:row + 16, col:col + 16].astype(np.float32)
            expected = (crop.transpose(2, 0, 1) / 127.5 - 1).astype(np.float16)
            np.testing.assert_array_equal(x[n, :768], expected.ravel())

    def test_positions_and_rope(self):
        table = np.broadcast_to(np.arange(48 * 48, dtype=np.float32)[:, None], (48 * 48, 1152))
        pos, rope = vision._positions(table)
        self.assertEqual((pos.shape, pos.dtype), ((1024, 1152), np.float16))
        self.assertEqual((rope.shape, rope.dtype), ((1024, 36, 2), np.float32))
        self.assertTrue(pos.flags.c_contiguous and rope.flags.c_contiguous)
        np.testing.assert_array_equal(pos[[0, 1, 2, -1], 0], np.float16([0, 47/31, 48*47/31, 2303]))
        np.testing.assert_allclose(rope[1, 18], [np.cos(1), np.sin(1)])
        np.testing.assert_allclose(rope[2, 0], [np.cos(1), np.sin(1)])

    def _open(self, lib, size=32709632):
        def init(weights, nbytes, aux, count, rope, arena, error):
            ct.cast(arena, ct.POINTER(ct.c_size_t))[0] = size
            if not size:
                error.value = b'cudaHostRegister failed'
                return None
            return 42

        lib.mneme_vision_open.side_effect = init
        with patch.object(vision, '_prepare', return_value=[np.zeros(1)] * 4), patch.object(ct, 'CDLL', return_value=lib):
            return vision.Vision(__file__, __file__)

    def test_startup_failure_and_arena_limit(self):
        lib = Mock()
        with self.assertRaisesRegex(RuntimeError, 'cudaHostRegister'):
            self._open(lib, 0)
        lib.mneme_vision_close.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'arena'):
            self._open(lib, (32 << 20) + 1)
        lib.mneme_vision_close.assert_called_once_with(42)

    def test_output_errors_and_close(self):
        lib = Mock()
        runner = self._open(lib)
        self.assertEqual(runner.arena_bytes, 32709632)
        data = bytes(vision.RGB_BYTES)
        for status, fill in ((-1, 1.), (0, np.nan), (0, 0.), (0, 1.)):
            def encode(handle, pixels, pos, output, error):
                self.assertEqual(handle, 42)
                out = np.ctypeslib.as_array((ct.c_uint16 * (256 * 2048)).from_address(output))
                out.view(np.float16).fill(fill)
                return status

            lib.mneme_vision_encode.side_effect = encode
            if status or fill != 1.:
                with self.assertRaises(RuntimeError):
                    runner.encode(data)
            else:
                out = runner.encode(data)
                self.assertEqual((out.shape, out.dtype), ((256, 2048), np.float16))
                self.assertTrue(out.flags.c_contiguous and (out == 1).all())
        runner.close()
        runner.close()
        lib.mneme_vision_close.assert_called_once_with(42)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            runner.encode(data)


if __name__ == '__main__':
    unittest.main()
