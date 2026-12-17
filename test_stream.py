"""Synthetic tests and reproducible local PHerc0211 replay. No network access."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from roi_stream import Stream, union

roi = union.roi
PIN = "adb2b887abfe61854d55264ca0e0b9e9b9ae25e3a9306d8ba772c086909e0994"


def reference_box(inv, copies):
    # Independent materialization for the test only. Use literal pinned SHA values.
    header = json.loads(inv["zarray"])
    chunks = np.array(header["chunks"])
    start = np.array(inv["start"])
    stop = np.array(inv["stop"])
    first = start // chunks
    count = (stop - 1) // chunks - first + 1
    data = np.empty(count * chunks, np.uint8)
    for index in np.ndindex(tuple(count)):
        key = "/".join(map(str, index + first))
        for root in copies:
            path = root/key
            if not path.is_file():
                continue
            block = path.read_bytes()
            if hashlib.sha256(block).hexdigest() == inv["chunks"][key]:
                break
        else:
            raise ValueError("unavailable reference block")
        offset = index * chunks
        dest = tuple(slice(a, a+b) for a,b in zip(offset, chunks))
        data[dest] = np.frombuffer(block, np.uint8).reshape(chunks)
    return data[tuple(slice(a,b) for a,b in zip(start % chunks, stop - first*chunks))]


def surface_geometry(folder):
    from vesuvius.tifxyz_label_transfer.io import load_surface
    from vesuvius.tifxyz_label_transfer.self_render_tifxyz import surface_tile_geometry
    for key, pin in {
        "meta.json": "226a79efac5de59e45f21eba9488d70d98ca58881c05a6e64a6f7a104468ac20",
        "x.tif": "f0e5b5ddffa853112e730f43b02693cff69f7abbef12b16068786735fd774a6d",
        "y.tif": "258708247c94bec01c4563e66e14f9689421e6ce1ee51f6d50c566267a188d4e",
        "z.tif": "f8dc5b4c3a7e54bc27945d002bc3f7a617ee6be76ff960bde1653da2550b42ca",
    }.items():
        roi._require(hashlib.sha256(roi._read_file(folder/key)).hexdigest()==pin,
                     "unexpected surface revision")
    xyz, n, valid = surface_tile_geometry(
        load_surface(folder), (1720,6000), (688,1248,640,5248))
    roi._require(valid.all(), "unexpected gap in reference surface")
    # Match the coordinate system and float32 round trip of the previous Villa replay.
    origin = np.array([7936,3072,2304])
    pos = (xyz[:,:,::-1] - origin).astype(np.float32).astype(float) + origin
    return pos, (-n[:,:,::-1]).astype(np.float32).astype(float)


def replay(copies, surface=None):
    data = (HERE / "overlap" / "regions.json").read_bytes()
    roi._require(hashlib.sha256(data).hexdigest() == PIN, "unexpected reference file")
    obj = json.loads(data)
    windows = []
    for box in obj["boxes"]:
        keys, _, _ = roi._grid(obj["header"], box["start"], box["stop"], [0]*3)
        inv = dict(format="roi-v1", zarray=obj["header"], start=box["start"],
                   stop=box["stop"], margin=[0]*3, chunks={k: obj["blocks"][k] for k in keys})
        windows.append((inv, box["pin"]))
    copies = [roi._source(root) for root in copies]
    streams = [Stream(windows, copies, cache=k) for k in [0, 64, 64]]
    names = ["box_no_retention", "box_lru", "sparse_lru"]
    if surface:
        pos, normal = surface_geometry(surface)
        with (HERE / "overlap" / "ventanas.csv").open(newline="", encoding="utf-8-sig") as f:
            regions = list(csv.DictReader(f))
        roi._require(len(regions)==len(windows), "reference count mismatch")
        streams.append(Stream(windows, copies, cache=64))
        names.append("surface_lru")
    totals = [0]*len(streams)
    diff = [0]*len(streams)
    peak = [0.]*len(streams)
    for ix,(inv, _) in enumerate(windows):
        lo, hi = inv["start"], inv["stop"]
        for i in [0, 1]:
            actual = streams[i].read(lo, hi)
            if i == 0:
                expected = reference_box(inv, copies)
            diff[i] += int(np.count_nonzero(actual != expected))
            totals[i] += actual.size
            del actual
        # A continuous diagonal probe ribbon spanning each complete bounding box.
        # These are deterministic test coordinates, not a traced papyrus surface.
        t = np.linspace(0., 1., 1024)[:, None]
        s = np.linspace(-1., 1., 32)[None, :]
        extent = (np.array(hi) - np.array(lo) - 1)
        frac = np.stack(np.broadcast_arrays(t, t + .25*s*t*(1-t), t - .5*s*t*(1-t)), axis=-1)
        points = np.array(lo) + frac * extent
        actual = streams[2].sample(points)
        truth = map_coordinates(expected, (points-lo).transpose(2, 0, 1),
                                order=1, output=np.float64, prefilter=False)
        peak[2] = max(peak[2], float(np.max(np.abs(actual-truth))))
        diff[2] += int(np.count_nonzero(np.rint(actual) != np.rint(truth)))
        totals[2] += truth.size
        if surface:
            row = regions[ix]
            x, y = int(row["u"])-640, int(row["v"])-688
            cut = np.s_[y:y+int(row["height"]), x:x+int(row["width"])]
            h = hashlib.sha256()
            for delta in range(-8,9):
                points = pos[cut] + delta*normal[cut]
                actual = streams[3].sample(points)
                truth = map_coordinates(expected, (points-lo).transpose(2, 0, 1),
                                        order=1, output=np.float64, prefilter=False)
                peak[3] = max(peak[3], float(np.max(np.abs(actual-truth))))
                diff[3] += int(np.count_nonzero(np.rint(actual) != np.rint(truth)))
                totals[3] += actual.size
                h.update(np.rint(actual).astype(np.uint8).tobytes())
            roi._require(h.hexdigest()==row["sha_values"], "Villa surface hash mismatch")
        del expected
    roi._require(not any(diff) and max(peak) < 1e-9, "reference mismatch")
    roi._require(streams[2].stats["loads"] < streams[1].stats["loads"] <
                 streams[0].stats["loads"], "unexpected block counts")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "windows", "cache_chunks", "loads", "cache_hits",
                     "secondary_loads", "payload_bytes", "samples", "different_u8",
                     "max_abs_error_bound"])
    for i, reader in enumerate(streams):
        stats = reader.stats
        writer.writerow([names[i], len(windows), reader._limit, stats["loads"], stats["hits"],
                         stats["loads"] - stats["copy_0"], stats["payload_bytes"], totals[i],
                         diff[i], "1e-9" if i>=2 else "0"])


class TestStream(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.a, self.b = root/"a", root/"b"
        self.header = dict(zarr_format=2, shape=[5,7,9], chunks=[3,4,5], order="C",
                           dtype="|u1", compressor=None, filters=None, fill_value=77)
        self.volume = np.arange(6*8*10).reshape(6,8,10).astype(np.uint8)
        for folder in (self.a, self.b):
            folder.mkdir()
            (folder/".zarray").write_text(json.dumps(self.header))
            for idx in itertools.product(range(2),repeat=3):
                slices = tuple(slice(i*c,(i+1)*c) for i,c in zip(idx,self.header["chunks"]))
                (folder/".".join(map(str,idx))).write_bytes(self.volume[slices].tobytes())
        self.load_inventory()

    def load_inventory(self, **kw):
        self.inv = roi.build_inventory(self.a,[0]*3,self.header["shape"],**kw)
        self.pairs = [(self.inv,roi.digest(self.inv))]

    def test_partial_read_and_backup(self):
        (self.a/"0.0.0").unlink()
        (self.a/"1.1.1").write_bytes(b"X"*60)
        s = Stream(self.pairs, [self.a,self.b])
        self.assertTrue(np.array_equal(s.read([1,1,1],[5,7,9]), self.volume[1:5,1:7,1:9]))
        self.assertEqual((s.stats["missing"],s.stats["corrupt"],s.stats["copy_1"]), (1,1,2))
        self.assertEqual(s.stats["payload_bytes"],9*60)

    def test_eviction_and_clear(self):
        s = Stream(self.pairs, [self.a], cache=1)
        for x in [0,1,7,2]:
            s.sample([0,0,x])
        self.assertEqual((s.stats["loads"],s.stats["hits"]), (3,1))
        s.clear()
        s.sample([0,0,0])
        self.assertEqual(s.stats["loads"],4)
        s = Stream(self.pairs,[self.a],cache=0)
        s.sample([[0,0,0],[1,1,1]]*20)
        self.assertEqual(s.stats["loads"],1)

    def test_unknown_and_zero_weight(self):
        (self.a/"1.1.1").unlink()
        self.load_inventory()
        s = Stream(self.pairs,[self.a,self.b])
        self.assertEqual(float(s.sample([2,3,4])),self.volume[2,3,4])
        self.assertEqual(s.stats["loads"],1)
        with self.assertRaisesRegex(ValueError,"outside verified"):
            s.sample([2.25,3.5,4.125])
        with self.assertRaisesRegex(ValueError,"outside verified"):
            s.read([0,0,0],[5,7,9])

    def test_missing_and_wrong_length(self):
        (self.a/"1.1.1").unlink()
        (self.b/"1.1.1").write_bytes(b"X")
        s = Stream(self.pairs,[self.a,self.b])
        with self.assertRaisesRegex(ValueError,"no verified"):
            s.sample([2.5,3.5,4.5])

    def test_sparse_fill(self):
        (self.a/"1.1.1").unlink()
        self.load_inventory(absent=["1.1.1"])
        s = Stream(self.pairs,[self.a,self.b])
        self.assertEqual(s.sample([4,6,8]),77)
        self.assertTrue((s.read([3,4,5],[5,7,9])==77).all())
        self.assertEqual(s.stats["loads"],0)
        self.assertEqual(s.stats["fill"],2)

    def test_scipy_batched_and_limits(self):
        s = Stream(self.pairs,[self.a])
        p = np.random.default_rng(42).random((7,13,3))*[4,6,8]
        p[0,:3] = [[4,6,8],[2.5,3.5,4.5],[0,0,0]]
        expected = map_coordinates(self.volume,p.transpose(2,0,1),order=1,output=np.float64)
        np.testing.assert_allclose(s.sample(p,batch=11),expected,rtol=0,atol=1e-12)
        self.assertEqual(s.sample(np.empty((0,3))).shape,(0,))
        self.assertEqual(s.sample([2,3,4]).shape,())

    def test_gaps_between_regions(self):
        boxes = []
        for start in ([0,0,0],[3,4,5]):
            inv = roi.build_inventory(self.a,start,[x+1 for x in start])
            boxes.append((inv,roi.digest(inv)))
        s = Stream(boxes,[self.a])
        self.assertTrue(np.array_equal(s.sample([[0,0,0],[3,4,5]]),
                                       [self.volume[0,0,0],self.volume[3,4,5]]))
        self.assertEqual(s.stats["loads"],2)
        with self.assertRaisesRegex(ValueError,"outside verified"):
            s.read([0,0,0],[4,5,6])

    def test_invalid_inputs(self):
        s = Stream(self.pairs,[self.a])
        for p in ([-.01,0,0],[4,6,8.1],[np.inf,0,0],[0,np.nan,0],[1,2],["1","2","3"]):
            with self.assertRaises(ValueError):
                s.sample(p)
        with self.assertRaises(ValueError):
            s.sample([1,2,3],batch=0)
        with self.assertRaises(ValueError):
            Stream(self.pairs,[self.a],cache=-1)
        with self.assertRaises(ValueError):
            s.read([0,0,0],[0,1,1])
        self.assertFalse(s.stats)

    def test_pin_and_header(self):
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            Stream([(self.inv,"0"*64)],[self.a])
        (self.b/".zarray").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"mismatch"):
            Stream(self.pairs,[self.a,self.b])


if __name__ == "__main__":
    if "--copy" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--copy", dest="copies", type=Path, action="append", required=True)
        parser.add_argument("--surface", type=Path)
        args = parser.parse_args()
        replay(args.copies, args.surface)
    else:
        unittest.main()
