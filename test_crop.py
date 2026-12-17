"""Compact Zarr export tests using only synthetic arrays and NumPy."""
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roi_crop as crop
roi = crop.roi


class CropTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name).resolve()
        self.src, self.dest = self.top / "package", self.top / "output"
        self.ref = np.arange(5 * 6 * 7, dtype="u1").reshape(5, 6, 7)
        self.low = [1, 2, 1]
        self.high = [5, 6, 6]

    def source(self, sep="/", absent=None, fill=91, limit=None):
        store = self.top / "reference"
        store.mkdir()
        chunks = [3, 4, 4]
        meta = dict(shape=list(self.ref.shape), chunks=chunks, dimension_separator=sep,
                    zarr_format=2, order="C", compressor=None, filters=None,
                    dtype="|u1", fill_value=fill)
        (store / ".zarray").write_text(json.dumps(meta))
        for idx in itertools.product(range(2), repeat=3):
            block = np.full(chunks, 222, np.uint8)
            box = tuple(slice(i*c, (i+1)*c) for i, c in zip(idx, chunks))
            if idx == absent:
                self.ref[box] = fill
                continue
            view = self.ref[box]
            block[tuple(slice(n) for n in view.shape)] = view
            path = store / sep.join(map(str, idx))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(block.tobytes())
        inv = roi.build_inventory(store, [0]*3, limit or list(self.ref.shape), complete=True)
        self.windows = [(inv, roi.digest(inv))]
        report = crop.union.repair_union(self.windows, [store], self.src)
        self.assertEqual(report["status"], "ok")

    def read(self, dest):
        root = dest / "array"
        header = json.loads((root / ".zarray").read_bytes())
        sep = header["dimension_separator"]
        pitch = header["chunks"]
        arr = np.full(header["shape"], header["fill_value"] or 0, np.uint8)
        for f in root.rglob("*"):
            if f.is_file() and f.name != ".zarray":
                key = map(int, f.relative_to(root).as_posix().split(sep))
                part = arr[tuple(slice(i*c, (i+1)*c) for i, c in zip(key, pitch))]
                block = np.frombuffer(f.read_bytes(), np.uint8).reshape(pitch)
                part[:] = block[tuple(slice(n) for n in part.shape)]
        return arr

    def test_all_signed_permutations(self):
        self.source(sep=".", fill=None)
        for n, (order, signs) in enumerate(itertools.product(
                itertools.permutations(range(3)), itertools.product([-1, 1], repeat=3))):
            dest = self.top / str(n)
            axes = [s * (v + 1) for s, v in zip(signs, order)]
            with self.subTest(axes=axes):
                meta = crop.export(self.src, self.windows, dest, self.low, self.high,
                                   axes=axes, chunks=(3, 2, 4))
                a = self.read(dest)
                expected = self.ref[1:5, 2:6, 1:6].transpose(order)
                expected = expected[tuple(slice(None, None, step) for step in signs)]
                np.testing.assert_array_equal(a, expected)
                here = np.indices(a.shape).reshape(3, -1).T
                points = crop.transform(meta, here)
                np.testing.assert_array_equal(a.ravel(), self.ref[tuple(points.astype(int).T)])
                np.testing.assert_array_equal(crop.transform(meta, points, inverse=True), here)
                q = [0.125, 1.5, 2.25]
                np.testing.assert_array_equal(crop.transform(meta, crop.transform(meta, q), inverse=True), q)

    def test_clip_and_axis_specific_margins(self):
        self.source()
        meta = crop.export(self.src, self.windows, self.dest, self.low, self.high,
                           margin=[4, 1, 0], chunks=[8, 2, 1])
        np.testing.assert_array_equal(self.read(self.dest), self.ref[:, 1:, 1:6])
        self.assertEqual(meta["origin_zyx"], [0, 1, 1])
        self.assertEqual(meta["clipped_stop_zyx"], [5, 6, 6])
        self.assertEqual(meta, json.loads((self.dest / "transform.json").read_bytes()))
        for point in ([-1, 0, 0], [5, 2, 0], [1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                crop.transform(meta, point)

    def test_source_fill_inside_mixed_tile(self):
        self.source(absent=(0, 0, 0))
        crop.export(self.src, self.windows, self.dest, [0]*3, self.high, axes=[2, 1, -3])
        np.testing.assert_array_equal(self.read(self.dest), self.ref[:, :, 5::-1].transpose(1, 0, 2))

    def test_all_fill_stays_sparse(self):
        self.source(absent=(0, 0, 0))
        meta = crop.export(self.src, self.windows, self.dest, [0]*3, [2]*3, chunks=(1, 1, 1))
        self.assertEqual(meta["payload_bytes"], 0)
        np.testing.assert_array_equal(self.read(self.dest), np.full((2, 2, 2), 91, np.uint8))

    def test_refuse_gap_in_margin(self):
        self.source(limit=[3, 4, 4])
        with self.assertRaisesRegex(ValueError, "outside verified coverage"):
            crop.export(self.src, self.windows, self.dest, [0]*3, [3, 4, 4], margin=1)
        self.assertFalse(self.dest.exists())

    def test_corruption_blocks_export(self):
        self.source()
        (self.src / "array" / "0/0/0").write_bytes(bytes(48))
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            crop.export(self.src, self.windows, self.dest, self.low, self.high)
        self.assertFalse(self.dest.exists())

    def test_invalid_export_parameters(self):
        self.source()
        for arg in ({"chunks": [1, 0, 2]}, {"axes": [1, -1, 3]}, {"axes": [0, 1, 2]},
                    {"axes": [1, 2, 3.0]}, {"margin": -1}):
            with self.assertRaises(ValueError):
                crop.export(self.src, self.windows, self.dest, self.low, self.high, **arg)
        self.assertFalse(self.dest.exists())

    def test_refuse_overwrite_or_nested_destination(self):
        self.source()
        self.dest.mkdir()
        for path in (self.dest, self.src / "subdir"):
            with self.assertRaises(ValueError):
                crop.export(self.src, self.windows, path, self.low, self.high)

    def test_failed_write_leaves_no_crop(self):
        self.source()
        with patch.object(roi, "_write_verified", side_effect=OSError("test")):
            with self.assertRaises(OSError):
                crop.export(self.src, self.windows, self.dest, self.low, self.high)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
