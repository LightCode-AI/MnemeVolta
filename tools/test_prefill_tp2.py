"""No GPU required. Check dual-slot prefill accounting and profile isolation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prefill_bench as bench


class DeepPrefill(unittest.TestCase):
    def test_mailbox_size_and_coverage(self):
        self.assertEqual(bench.plan('0', 524288, 2), (12718080, 0, 0))
        self.assertEqual(bench.plan('mapped', 65536, 2), (13242368, 0, 0))
        self.assertEqual(bench.plan('mapped', 66048, 2), (13242368, 60, 0))
        self.assertEqual(bench.plan('mapped', 524288, 2), (13242368, 53760, 0))
        self.assertEqual(bench.plan('mapped-witness', 524288, 1), (13242368, 26880, 26880))
        self.assertEqual(bench.plan('mapped-witness', 81920, 2), (13242368, 1920, 1920))

    def test_bad_geometry(self):
        for mode, depth, count in [('0', 0, 2), ('mapped', 511, 2), ('mapped', 524800, 2),
                                   ('mapped', 512, 8), ('unknown', 65536, 2)]:
            with self.assertRaises(ValueError):
                bench.plan(mode, depth, count)

    def test_input_prefix_and_vocabulary(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = [Path(folder) / name for name in ('a.ids', 'b.ids')]
            a.write_text('1 2 3 4')
            b.write_text('1 2 3 5')
            with self.assertRaises(ValueError):
                bench.read_histories([a, b], 3, 6)
            with self.assertRaises(ValueError):
                bench.read_histories([a, b], 4, 5)
            with self.assertRaises(ValueError):
                bench.read_histories([a], 5, 6)
            self.assertEqual(bench.read_histories([a, b], 4, 6)[0], [[1, 2, 3, 4], [1, 2, 3, 5]])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux Bash profile')
    def test_graph_version_and_plane_defaults(self):
        code = '''set -eu
source deploy/profile.sh
printf '%s %s %s' "$QV_COMPILED_KERNELS" "$MLC_NATIVE_Q8_PLANES" "$MLC_NEXT_EXPAND"
'''
        with tempfile.TemporaryDirectory() as folder:
            graph = Path(folder) / 'graph'
            graph.mkdir()
            (graph / 'kernels').write_text('optimized\n')
            marker = graph / 'runtime-abi'
            env = dict(PATH=os.environ['PATH'], QV_WORK=folder)
            marker.write_text('paired-tp2-boost3\n')
            result = subprocess.run(['bash', '-c', code], cwd=ROOT, capture_output=True, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'Mismatch', result.stderr)
            marker.write_text('qwen4-tp2-wide-v2\n')
            for v2, override, expected in [(False, {}, 'optimized 1 1'), (True, {}, 'optimized 0 0'),
                                           (True, dict(QV_Q8_PLANES='1', QV_REPACK_HEAD='1'), 'optimized 1 1')]:
                if v2:
                    (graph / 'native-v2').touch()
                out = subprocess.check_output(['bash', '-c', code], cwd=ROOT, text=True,
                                              env={**env, **override})
                self.assertEqual(out, expected)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux Bash profile')
    def test_environment(self):
        code = '''set -eu
source deploy/prefill_tp2.sh
printf '%s %s %s %s' "$MLC_QSA_PREFILL_TP2" "$MLC_QSA_SCORE50" "$MLC_SEAL_BOUNDED" "$MLC_DECODE8_COMPACT"
'''
        env = dict(PATH=os.environ['PATH'], QV_COMPILED_KERNELS='optimized',
                   NCCL_P2P_DISABLE='1', MLC_TP2_BULK='3', MV_DIRECT_EMBED='1')
        for key, value in [('off', '0 0 0 0'), ('mapped', 'mapped 4 1 0'),
                           ('mapped-witness', 'mapped-witness 4 1 0')]:
            out = subprocess.check_output(['bash', '-c', code], cwd=ROOT, text=True,
                                          env=dict(env, QV_TP2_PREFILL=key))
            self.assertEqual(out, value)
        for changed in [dict(QV_TP2_PREFILL='other'), dict(NCCL_P2P_DISABLE='0'),
                        dict(QV_COMPILED_KERNELS='baseline')]:
            r = subprocess.run(['bash', '-c', code], cwd=ROOT, capture_output=True,
                               env={**env, **changed})
            self.assertNotEqual(r.returncode, 0)


if __name__ == '__main__':
    unittest.main()
