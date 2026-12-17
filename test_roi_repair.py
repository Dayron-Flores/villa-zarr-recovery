"""Offline synthetic checks. Run with python -B -m unittest -v."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import roi_repair as roi


def put(root, key, data):
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


class RegionTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.ref, self.a, self.b, self.out = (self.root / p for p in ("ref", "a", "b", "out"))
        self.meta = {"zarr_format": 2, "shape": [3, 5, 11], "chunks": [2, 3, 4],
                     "compressor": None, "dtype": "|u1", "order": "C", "fill_value": 7,
                     "filters": None, "dimension_separator": "/"}
        self.header = json.dumps(self.meta, indent=1).encode()
        for root in (self.ref, self.a):
            put(root, ".zarray", self.header)
        self.data = bytes(range(24))
        put(self.ref, "0/0/0", self.data)
        put(self.ref, "0/0/1", b"x" * 24)
        put(self.a, "0/0/0", self.data)
        put(self.b, "0/0/1", b"x" * 24)
        self.start, self.stop = (0, 0, 0), (2, 3, 11)

    def inventory(self, **kw):
        return roi.build_inventory(self.ref, self.start, self.stop, **kw)

    def restore(self, inv, target=None, pin=None):
        return roi.repair(inv, [self.a, self.b], target or self.out,
                          expected_sha256=pin or roi.digest(inv))

    def test_partial_copies_legitimate_sparse_fill_and_unrelated_files(self):
        put(self.a, "0/0/2", b"!" * 24)  # stale local data at a confirmed sparse key
        put(self.a, "1/1/0", b"?" * 24)  # outside the region
        before = snapshot(self.root)
        inv = self.inventory(absent=["0/0/2"])
        result = self.restore(inv)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["counts"], dict(present=1, recovered=1, absent=1,
                                                missing=0, corrupt=0, unknown=0))
        self.assertEqual(result["bytes_copied"], 48)
        self.assertEqual(result["bytes_recovered"], 24)
        self.assertEqual(result["chunks"][1]["attempts"], ["missing", "verified"])
        self.assertEqual(snapshot(self.out), snapshot(self.ref))
        self.assertEqual(before, {k: v for k, v in snapshot(self.root).items() if k.parts[0] != "out"})

    def test_unknown_reference_blocks_even_if_copy_has_data(self):
        put(self.a, "0/0/2", self.data)
        result = self.restore(self.inventory())
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["counts"]["unknown"], 1)
        self.assertEqual(result["bytes_copied"], 0)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".roi-*")))

    def test_truncated_and_same_length_corrupt_recovered(self):
        put(self.a, "0/0/0", b"short")
        put(self.a, "0/0/1", b"y" * 24)
        put(self.b, "0/0/0", self.data)
        result = self.restore(self.inventory(complete=True))
        self.assertEqual(result["counts"]["recovered"], 2)
        for row in result["chunks"][:2]:
            self.assertEqual(row["attempts"], ["corrupt", "verified"])
        self.assertEqual(snapshot(self.out), snapshot(self.ref))

    def test_unrecoverable_missing_and_corrupt_block_publication(self):
        put(self.ref, "0/0/2", self.data)
        put(self.b, "0/0/1", b"y" * 24)
        result = self.restore(self.inventory())
        self.assertEqual(result["counts"]["missing"], 1)
        self.assertEqual(result["counts"]["corrupt"], 1)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.out.exists())

    def test_zyx_anisotropic_margin_clipped_at_edges(self):
        inv = roi.build_inventory(self.ref, (2, 4, 8), (3, 5, 11), (1, 0, 1), complete=True)
        self.assertEqual(set(inv["chunks"]), {"0/1/1", "0/1/2", "1/1/1", "1/1/2"})
        self.restore(inv)
        self.assertEqual(snapshot(self.out), {Path(".zarray"): self.header})

    def test_dot_separator_and_global_offset(self):
        self.meta.pop("dimension_separator")
        put(self.ref, ".zarray", json.dumps(self.meta).encode())
        for root in (self.ref, self.b):
            put(root, "1.1.2", self.data)
        inv = roi.build_inventory(self.ref, (2, 4, 10), (3, 5, 11))
        result = roi.repair(inv, [self.b], self.out, expected_sha256=roi.digest(inv))
        self.assertEqual(result["bytes_copied"], 24)
        self.assertEqual((self.out / "1.1.2").read_bytes(), self.data)

    def test_null_fill_is_undefined(self):
        self.meta["fill_value"] = None
        put(self.ref, ".zarray", json.dumps(self.meta).encode())
        self.assertEqual(self.inventory(complete=True)["chunks"]["0/0/2"], "unknown")

    def test_pinned_inventory_and_grid_integrity(self):
        inv = self.inventory(complete=True)
        pin = roi.digest(inv)
        del inv["chunks"]["0/0/1"]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.restore(inv, pin=pin)
        with self.assertRaisesRegex(ValueError, "keys"):
            self.restore(inv)
        inv["chunks"]["../fake"] = "absent"
        with self.assertRaisesRegex(ValueError, "keys"):
            self.restore(inv)
        self.assertFalse(self.out.exists())

    def test_invalid_claims_and_bad_reference(self):
        for absent in (["0/0/0"], ["1/1/2"]):
            with self.assertRaises(ValueError):
                self.inventory(absent=absent)
        put(self.ref, "0/0/1", b"short")
        with self.assertRaises(ValueError):
            self.inventory()

    def test_existing_destination_or_nested_output_rejected(self):
        self.out.mkdir()
        for target in (self.out, self.a / "dest", self.b / "new", self.ref / "new"):
            with self.assertRaises(ValueError):
                self.restore(self.inventory(complete=True), target)
        self.assertEqual(snapshot(self.out), {})

    def test_invalid_bounds_and_unsupported_layout(self):
        with self.assertRaises(ValueError):
            roi.build_inventory(self.ref, (0, 0, 0), (4, 5, 11))
        with self.assertRaises(ValueError):
            self.inventory(margin=-1)
        self.meta["compressor"] = {"id": "zlib"}
        put(self.ref, ".zarray", json.dumps(self.meta).encode())
        with self.assertRaises(ValueError):
            self.inventory()

    def test_incompatible_copy_metadata(self):
        put(self.b, ".zarray", self.header + b"\n")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.restore(self.inventory(complete=True))
        self.assertFalse(self.out.exists())

    def test_existing_input_files_and_inventory_never_overwritten(self):
        inv = self.inventory(complete=True)
        pin = self.root / "pin.json"
        pin.write_bytes(b"keep me")
        before = snapshot(self.root)
        for target in (pin, self.a / "0/0/0", self.b / "0/0/1", self.ref / ".zarray"):
            with self.assertRaises(ValueError):
                self.restore(inv, target)
        cmd = [sys.executable, "-I", "-B", roi.__file__, "inventory", self.ref, pin,
               "--start", "0", "0", "0", "--stop", "2", "3", "11"]
        proc = subprocess.run(cmd, capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(snapshot(self.root), before)

    def link(self, path, target, directory=False):
        try:
            path.symlink_to(target, target_is_directory=directory)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("OS does not grant symlink creation")
            raise

    def test_chunk_and_metadata_links_rejected_even_when_bytes_match(self):
        inv = self.inventory(complete=True)
        alias = self.root / "alias"
        alias.mkdir()
        self.link(alias / ".zarray", self.ref / ".zarray")
        with self.assertRaisesRegex(ValueError, "links"):
            roi.build_inventory(alias, self.start, self.stop)
        self.link(self.a / "0/0/1", self.b / "0/0/1")
        with self.assertRaisesRegex(ValueError, "links"):
            self.restore(inv)
        self.assertFalse(self.out.exists())

    def test_output_parent_link_and_dangling_destination_rejected(self):
        inv = self.inventory(complete=True)
        alias = self.root / "alias"
        self.link(alias, self.a, directory=True)
        self.link(self.out, self.a / "missing", directory=True)
        for target in (alias / "new", self.out):
            with self.assertRaisesRegex(ValueError, "links"):
                self.restore(inv, target)
        self.assertFalse((self.a / "new").exists())
        self.assertFalse((self.a / "missing").exists())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes unavailable")
    def test_named_pipe_rejected_before_it_is_opened(self):
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(ValueError, "regular file"):
            roi._read_file(self.root / "pipe")

    def test_staged_readback_mismatch_prevents_publication(self):
        inv = self.inventory(complete=True)
        original_read = roi._read_file

        def faulty_read(path, size=None):
            data = original_read(path, size)
            if any(part.startswith(".roi-") for part in path.parts) and path.name == "1":
                return b"!" * len(data)
            return data

        with patch.object(roi, "_read_file", side_effect=faulty_read):
            with self.assertRaisesRegex(ValueError, "output verification failed"):
                self.restore(inv)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".roi-*")))

    def test_cli(self):
        cmd = [sys.executable, "-I", "-B", roi.__file__]
        path = self.root / "pin.json"
        for policy, code in (([], 3), (["--absent", "0/0/2"], 0)):
            path = path.with_suffix("." + str(code))
            emit = subprocess.run(cmd + ["inventory", self.ref, path, "--start", "0", "0", "1",
                                         "--stop", "2", "3", "11", "--margin", "0", *policy],
                                  text=True, capture_output=True, check=True)
            pin = emit.stdout.strip()
            self.assertEqual(pin, hashlib.sha256(path.read_bytes()).hexdigest())
            proc = subprocess.run(cmd + ["repair", path, self.out, self.a, self.b, "--sha256", pin],
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, code, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["status"], "ok" if not code else "blocked")
            self.assertEqual(self.out.exists(), not code)


if __name__ == "__main__":
    unittest.main()
