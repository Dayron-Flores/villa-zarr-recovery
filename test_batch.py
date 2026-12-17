"""No scans required. Exercise the batch release logic against exhaustive search."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import roi_batch as api


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        primary, spare = [self.root / name for name in ("local","spare")]
        self.primary, self.spare = primary, spare
        self.dest = self.root / "ready"
        for path in (primary,spare):
            path.mkdir()
            (path/".zarray").write_text(json.dumps(dict(zarr_format=2, shape=[1,1,7],
                chunks=[1,1,1], order="C", dtype="|u1", fill_value=0, compressor=None, filters=None)))
        for x in range(7):
            (spare/f"0.0.{x}").write_bytes(bytes([x+1]))
        (primary/"0.0.0").write_bytes(b"\x01")
        (primary/"0.0.1").write_bytes(b"\x99")
        self.windows = []
        for a,b in [(0,1),(0,4),(1,3),(2,5),(5,7),(4,6),(4,5)]:
            inv=api.roi.build_inventory(spare,[0,0,a],[1,1,b])
            self.windows.append((inv,api.roi.digest(inv)))

    def test_exact_on_all_caps(self):
        for cap in range(7):
            plan=api.plan_batch(self.windows,self.primary,cap)
            sets=[set(inv["chunks"])-{"0.0.0"} for inv, _ in self.windows]
            best=max(sum(req<=set(keys) for req in sets) for keys in
                     itertools.combinations([f"0.0.{x}" for x in range(1,7)],cap))
            self.assertEqual(len(plan["ready"]),best)
            self.assertLessEqual(plan["replacement_bytes"],cap)

    def test_zero_spares_and_gap(self):
        report=api.assemble_batch(self.windows,self.primary,[],self.dest)
        self.assertEqual(report["ready"],[0])
        plan=api.union.verify(self.dest,self.windows[:1])
        with self.assertRaises(ValueError):
            api.union.require_box(plan,[0,0,0],[1,1,2])

    def test_known_bad_and_missing_are_repaired(self):
        result=api.assemble_batch(self.windows,self.primary,[self.spare],self.dest,6)
        self.assertEqual(result["status"],"ok")
        self.assertEqual(result["replacement_bytes"],6)
        self.assertEqual((self.dest/"array"/"0.0.1").read_bytes(),b"\x02")

    def test_no_backup_rejects_bad_primary(self):
        result=api.assemble_batch(self.windows,self.primary,[],self.dest,6)
        self.assertEqual(result["status"],"blocked")
        self.assertFalse(self.dest.exists())

    def test_empty(self):
        self.assertEqual(api.assemble_batch(self.windows[1:],self.primary,[],self.dest)["status"],"empty")
        self.assertFalse(self.dest.exists())

    def test_unknown_is_never_filled(self):
        inv=api.roi.build_inventory(self.primary,[0,0,2],[1,1,3])
        plan=api.plan_batch([(inv,api.roi.digest(inv))],self.primary,99)
        self.assertEqual(plan["unknown"],[0])
        self.assertFalse(plan["ready"])

    def test_limits_and_pin(self):
        for cap in (True, -3, 0.1):
            with self.assertRaises(ValueError):
                api.plan_batch(self.windows,self.primary,cap)
        with self.assertRaises(ValueError):
            api.plan_batch(self.windows,self.primary,2,max_states=1)
        with self.assertRaises(ValueError):
            api.plan_batch([(self.windows[0][0],"wrong")],self.primary)

if __name__=="__main__":
    unittest.main()
