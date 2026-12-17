"""Reproduce the PHerc0211 primary-only and capped three-cache experiments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roi_batch as batch
roi = batch.roi


def pinned():
    raw = (HERE / "overlap/regions.json").read_bytes()
    roi._require(hashlib.sha256(raw).hexdigest() ==
                 "adb2b887abfe61854d55264ca0e0b9e9b9ae25e3a9306d8ba772c086909e0994", "bad layout")
    obj = json.loads(raw)
    windows = []
    for box in obj["boxes"]:
        keys, _, _ = roi._grid(obj["header"], box["start"], box["stop"], [0]*3)
        inv = dict(format="roi-v1", zarray=obj["header"], start=box["start"],
                   stop=box["stop"], margin=[0]*3, chunks={k: obj["blocks"][k] for k in keys})
        windows.append((inv, box["pin"]))
    batch.union.coverage(windows)
    return obj, windows


def run(root, copies):
    obj, windows = pinned()
    roots = [roi._source(x) for x in copies]
    local = [root / str(i) for i in range(3)]
    for dest in local:
        dest.mkdir()
        (dest / ".zarray").write_bytes(obj["header"].encode())
    for k, want in obj["blocks"].items():
        for copy in roots:
            b = roi._read(copy, k, 128**3)
            if batch.union._valid(b, want):
                output = local[obj['sources'][k]] / k
                output.parent.mkdir(exist_ok=True, parents=True)
                output.write_bytes(b)
                break
        else:
            raise ValueError("no verified local copy of " + k)
    old = batch.union.repair_union(windows, local[:1], root / "all")
    roi._require(old["status"] == "blocked" and not (root/"all").exists(), "unexpected success")
    rows = []
    for n in range(11):
        with tempfile.TemporaryDirectory(dir=root) as run_dir:
            dest = Path(run_dir) / ("cap" + str(n))
            result = batch.assemble_batch(windows, local[0], local[1:], dest, n*128**3)
            roi._require(result["status"] == "ok" and not result["unknown"], "unexpected status")
            # Naive comparator buys missing keys in the pinned request order.
            first = list(dict.fromkeys(k for inv, _ in windows for k in inv["chunks"]
                                       if obj["sources"][k]))[:n]
            done = sum(all(not obj["sources"][k] or k in first for k in inv["chunks"])
                       for inv, _ in windows)
            subset = [windows[i] for i in result["ready"]]
            plan = batch.union.verify(dest, subset)
            for inv, _ in subset:
                batch.union.require_box(plan, inv["start"], inv["stop"])
            rows.append(dict(budget_bytes=n*128**3, all_or_nothing_primary=0,
                             native_order_ready=done, scheduled=len(subset), deferred=len(windows)-len(subset),
                             replacement_bytes=result["replacement_bytes"], verified_chunks=len(plan["chunks"]),
                             replacement_keys=" ".join(result["keys"])))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--copy", type=Path, action="append", required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as name:
        records = run(Path(name), args.copy)
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
