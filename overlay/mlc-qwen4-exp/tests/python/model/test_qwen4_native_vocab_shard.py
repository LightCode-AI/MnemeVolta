"""Checks that vocabulary sharding relocates native GGUF blocks verbatim."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from qwen4_native_shard_vocab import slice_packed


class NativeVocabShardTest(unittest.TestCase):
    def test_two_contiguous_ranks_preserve_row_types_and_bytes(self):
        rows = np.array([[0, 12], [144, 13], [320, 14], [530, 23]], dtype="int32")
        packed = np.arange(666, dtype="uint16").astype("uint8")
        left, lm = slice_packed(packed, rows, 0, 2, 256)
        right, rm = slice_packed(packed, rows, 2, 4, 256)
        np.testing.assert_array_equal(np.concatenate([left, right]), packed)
        np.testing.assert_array_equal(lm, [[0, 12], [144, 13]])
        np.testing.assert_array_equal(rm, [[0, 14], [210, 23]])

    def test_reorders_nonmonotonic_mixed_rows(self):
        rows = np.array([[176, 12], [0, 13]], dtype="int32")
        packed = np.concatenate([np.full(176, 2, dtype="uint8"), np.full(144, 7, dtype="uint8")])
        storage, desc = slice_packed(packed, rows, 0, 2, 256)
        np.testing.assert_array_equal(storage, np.concatenate([packed[176:], packed[:176]]))
        np.testing.assert_array_equal(desc, [[0, 12], [144, 13]])

    def test_bad_packed_offset_fails(self):
        with self.assertRaisesRegex(ValueError, "exceed packed data"):
            slice_packed(np.zeros(144, dtype="uint8"), np.array([[1, 12]], dtype="int32"), 0, 1, 256)


if __name__ == "__main__":
    unittest.main()
