"""Synthetic tests; no data, package installs or network access required."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder))
import roi_union as api
roi = api.roi


def put(root, key, payload):
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def pinned(inv):
    return inv, roi.digest(inv)


class UnionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name)
        self.ref, self.a, self.b, self.out = (self.top / n for n in ('ref', 'a', 'b', 'out'))
        self.header = dict(zarr_format=2, shape=[5, 6, 19], chunks=[2, 3, 4], order='C',
                           dtype='|u1', fill_value=7, compressor=None, filters=None, dimension_separator='/')
        for d in (self.ref, self.a):
            put(d, '.zarray', json.dumps(self.header).encode())
        for i in [0, 1, 2, 4]:
            for d in (self.ref, self.b if i == 1 else self.a):
                put(d, '0/0/' + str(i), bytes([i]) * 24)
        self.windows = [self.window(0, 7), self.window(5, 12), self.window(18, 19)]

    def window(self, lo, hi, **kw):
        return pinned(roi.build_inventory(self.ref, [0, 0, lo], [2, 3, hi], **kw))

    def run_union(self):
        return api.repair_union(self.windows, [self.a, self.b], self.out)

    def test_write_once_global_origin_and_restore(self):
        hits = []
        original = roi._write_verified
        def meter(path, data):
            hits.append(path.name)
            original(path, data)
        with patch.object(roi, '_write_verified', meter):
            report = self.run_union()
        self.assertEqual(report['references'], 5)
        self.assertEqual(report['unique'], 4)
        self.assertEqual(report['bytes_copied'], 96)
        self.assertEqual(report['bytes_recovered'], 24)
        self.assertCountEqual(hits, ['0', '1', '2', '4', '.zarray', 'coverage.json'])
        plan = api.verify(self.out, self.windows)
        api.require_box(plan, [0, 0, 0], [2, 3, 12])
        self.assertEqual((self.out / 'array/0/0/4').read_bytes(), bytes([4]) * 24)
        self.assertEqual((self.out / 'array/0/0/0').read_bytes(), bytes(24))

    def test_uncovered_even_between_two_good_windows(self):
        self.run_union()
        plan = api.verify(self.out, self.windows)
        for start, stop, margin in [(0, 19, 0), (12, 13, 0), (10, 12, [0, 0, 1])]:
            with self.assertRaisesRegex(ValueError, 'coverage'):
                api.require_box(plan, [0, 0, start], [2, 3, stop], margin)
        with self.assertRaises(ValueError):
            api.require_box(plan, [0, 0, 18], [2, 3, 20])

    def test_unknown_blocks_entire_union(self):
        self.windows.append(self.window(12, 16))
        put(self.a, '0/0/3', bytes(24))
        self.assertEqual(self.run_union()['status'], 'blocked')
        self.assertFalse(self.out.exists())

    def test_sparse_fill_ignores_stale_data(self):
        self.windows.append(self.window(12, 16, absent=['0/0/3']))
        put(self.a, '0/0/3', bytes(24))
        self.assertEqual(self.run_union()['counts']['absent'], 1)
        plan = api.verify(self.out, self.windows)
        api.require_box(plan, [0, 0, 0], [2, 3, 19])
        self.assertFalse((self.out/'array/0/0/3').exists())
        put(self.out/'array', '0/0/3', bytes(24))
        with self.assertRaisesRegex(ValueError, 'output'):
            api.verify(self.out, self.windows)

    def test_unknown_and_verified_clash(self):
        inv = copy.deepcopy(self.windows[0][0])
        inv['chunks']['0/0/1'] = 'unknown'
        self.windows.append(pinned(inv))
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.run_union()

    def test_conflicting_pinned_digests(self):
        inv = self.windows[1][0]
        inv['chunks']['0/0/1'] = '0' * 64
        self.windows[1] = pinned(inv)
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.run_union()

    def test_bad_pin_and_extra_keys(self):
        inv = self.windows[0][0]
        inv['chunks']['../danger'] = 'absent'
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.run_union()
        self.windows[0] = pinned(inv)
        with self.assertRaisesRegex(ValueError, 'extra'):
            self.run_union()
        self.assertFalse(self.out.exists())

    def test_mismatched_metadata(self):
        inv = self.windows[1][0]
        inv['zarray'] += ' '
        self.windows[1] = pinned(inv)
        with self.assertRaisesRegex(ValueError, 'headers'):
            self.run_union()

    def test_reject_copy_header_and_existing_output(self):
        put(self.b, '.zarray', b'{}')
        with self.assertRaisesRegex(ValueError, 'copy'):
            self.run_union()
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, 'new path'):
            self.run_union()

    def test_failure_after_writes(self):
        original = roi._write_verified
        def fail(path, data):
            if path.name == 'coverage.json':
                raise OSError('injected metadata failure')
            original(path, data)
        with patch.object(roi, '_write_verified', fail):
            with self.assertRaisesRegex(OSError, 'injected'):
                self.run_union()
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.top.glob('.union-*')))

    def test_corrupt_with_and_without_replacement(self):
        put(self.a, '0/0/1', b'!' * 24)
        put(self.a, '0/0/2', b'!')
        report = self.run_union()
        self.assertEqual(report['counts']['corrupt'], 1)
        self.assertEqual(report['counts']['recovered'], 1)
        self.assertFalse(self.out.exists())
        put(self.b, '0/0/2', bytes([2])*24)
        self.assertEqual(self.run_union()['counts']['recovered'], 2)

    def test_verifier_detects_data_and_index_tampering(self):
        self.run_union()
        put(self.out/'array', '0/0/4', bytes(24))
        with self.assertRaisesRegex(ValueError, 'output mismatch'):
            api.verify(self.out, self.windows)
        put(self.out, 'coverage.json', b'{}')
        with self.assertRaisesRegex(ValueError, 'coverage mismatch'):
            api.verify(self.out, self.windows)

    def test_dot_separator_and_margin(self):
        self.header.pop('dimension_separator')
        put(self.ref, '.zarray', json.dumps(self.header).encode())
        put(self.ref, '0.0.4', b'f'*24)
        put(self.b, '0.0.4', b'f'*24)
        self.windows = [self.window(18, 19, margin=[0,0,1])]
        api.repair_union(self.windows, [self.b], self.out)
        self.assertEqual((self.out/'array/0.0.4').read_bytes(), b'f'*24)
        api.verify(self.out, self.windows)

    def test_cli_partial_and_success(self):
        cmd = [sys.executable, '-I', '-B', str(folder/'roi_union.py'), str(self.out), '--copy', str(self.a)]
        for i,(inv,pin) in enumerate(self.windows):
            p = self.top / (str(i) + '.json')
            p.write_bytes(roi._encoded(inv))
            cmd += ['--window', str(p), pin]
        r = subprocess.run(cmd, capture_output=True)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertFalse(self.out.exists())
        r = subprocess.run(cmd + ['--copy', str(self.b)], capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)['unique'], 4)
        api.verify(self.out, self.windows)


if __name__ == '__main__':
    unittest.main(verbosity=2)
