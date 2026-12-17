"""Compare independent Zarr exports on real PHerc0211 CT data, strictly offline."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np
from vc_reader.reader import ZarrReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roi_crop as crop
roi = crop.roi
PIN = "adb2b887abfe61854d55264ca0e0b9e9b9ae25e3a9306d8ba772c086909e0994"


def view(path, start, shape):
    reader = ZarrReader.open(path, offline=True, cache_writes=False, threads=1)
    return reader.read_region(start, tuple(shape))


def measure_slice(root, windows, src, lo, hi, ref, row):
    """Keep 8x64x64 chunks fixed and vary which axis is first in storage."""
    x = ref.shape[2] // 2
    expected = ref[:, :, x]
    for mode, axes in (("native", [1, 2, 3]), ("x_first", [-3, 1, 2])):
        target = root / mode
        meta = crop.export(src, windows, target, lo, hi, axes=axes, chunks=(8, 64, 64))
        idx = 2 if mode == "native" else 0
        start, shape = [0]*3, list(meta["shape"])
        start[idx] = x if idx == 2 else ref.shape[2] - 1 - x
        shape[idx] = 1
        stop = [a + b for a, b in zip(start, shape)]
        folder = target / "array"
        image = view(folder, start, shape).squeeze(axis=idx)
        roi._require(np.array_equal(image, expected), "sagittal view mismatch")
        keys, _, _ = roi._grid((folder / ".zarray").read_bytes(), start, stop, [0]*3)
        row[mode+"_plane_blocks"] = len(keys)
        row[mode+"_plane_bytes"] = sum((folder / key).stat().st_size for key in keys)
        row[mode+"_plane_pixels"] = image.size
        row[mode+"_array_bytes"] = meta["payload_bytes"]


def run(root, copies, obj, box, index):
    lo, hi = box["start"], box["stop"]
    keys, _, _ = roi._grid(obj["header"], lo, hi, [0]*3)
    inv = dict(format="roi-v1", zarray=obj["header"], start=lo, stop=hi,
               margin=[0]*3, chunks={k: obj["blocks"][k] for k in keys})
    windows = [(inv, box["pin"])]
    src = root / "original"
    result = crop.union.repair_union(windows, copies, src)
    roi._require(result["status"] == "ok", "missing input")
    ref = view(src / "array", lo, [b-a for a, b in zip(lo, hi)])
    row = dict(window=index, voxels=ref.size, source_bytes=result["bytes_copied"])
    for mode, axes in (("crop", [1, 2, 3]), ("oriented", [-3, 1, 2])):
        bundle = root / mode
        report = crop.export(src, windows, bundle, lo, hi, axes=axes)
        meta = roi._loads((bundle / "transform.json").read_bytes())
        roi._require(meta == report, "transform mismatch")
        saved = sum(p.stat().st_size for p in (bundle / "array").rglob("*")
                    if p.is_file() and p.name != ".zarray")
        roi._require(saved == meta["payload_bytes"], "write accounting mismatch")
        data = view(bundle / "array", [0]*3, meta["shape"])
        original = data if mode == "crop" else data[::-1].transpose(1, 2, 0)
        errors = int(np.count_nonzero(original != ref))
        roi._require(ref.shape == original.shape and errors == 0, "voxel mismatch")
        row[mode+"_bytes"] = saved
        row[mode+"_errors"] = errors
        row[mode+"_sha256"] = hashlib.sha256(data.tobytes()).hexdigest()
        points = np.random.default_rng(index).integers(lo, hi, (1024, 3))
        local = crop.transform(meta, points, inverse=True).astype(np.int64)
        roi._require(np.array_equal(crop.transform(meta, local), points), "coordinate mismatch")
        roi._require(np.array_equal(ref[tuple((points-lo).T)], data[tuple(local.T)]), "value mismatch")
        row[mode+"_points"] = len(points)
    measure_slice(root, windows, src, lo, hi, ref, row)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", type=Path, action="append", required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = roi._new(args.output, [roi._source(d) for d in args.copy])
    payload = (HERE / "overlap" / "regions.json").read_bytes().replace(b"\r\n", b"\n")
    roi._require(hashlib.sha256(payload).hexdigest() == PIN, "footprints differ")
    obj = roi._loads(payload)
    rows = []
    for n, box in enumerate(obj["boxes"]):
        with tempfile.TemporaryDirectory() as work:
            rows.append(run(Path(work).resolve(), args.copy, obj, box, n))
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print({k:sum(r[k] for r in rows) for k in rows[0] if not k.endswith("sha256") and k != "window"})
