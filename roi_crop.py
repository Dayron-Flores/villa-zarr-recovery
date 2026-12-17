"""Crop and optionally reorient a verified union as a compact Zarr v2 array."""
import argparse
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_union as union
roi = union.roi


def _axes(axes):
    axes = list(axes)
    roi._require(len(axes) == 3 and all(type(i) is int for i in axes) and
                 sorted(map(abs, axes)) == [1, 2, 3], "expected signed permutation of 1 2 3")
    return [abs(i) - 1 for i in axes]


def transform(meta, points, *, inverse=False):
    """Map local voxel centers to global ZYX, or back with inverse=True."""
    roi._require(meta["format"] == "roi-crop-v1", "unknown transform format")
    axes = meta["axes"]
    order = _axes(axes)
    origin = np.asarray(meta["origin_zyx"], dtype=np.int64)
    sign = np.sign(axes)
    size = np.asarray(meta["shape"])
    p = np.asarray(points, dtype=np.float64)
    roi._require(p.ndim and p.shape[-1] == 3, "expected (..., 3) coordinates")
    q = (p - origin)[..., order] * sign if inverse else p
    roi._require(np.all((q >= 0) & (q <= size - 1)), "point outside crop")
    return q if inverse else origin + (q * sign)[..., np.argsort(order)]


def export(package, windows, destination, start, stop, *, margin=0,
           axes=(1, 2, 3), chunks=(64, 64, 64)):
    """Materialize one covered box. Each output axis selects ±1 (Z), ±2 (Y) or ±3 (X)."""
    src = roi._source(package)
    dest = roi._new(destination, [src])
    axes = list(axes)
    order = _axes(axes)
    start, stop = roi._triple(start), roi._triple(stop)
    margin = roi._triple([margin] * 3 if type(margin) is int else margin)
    chunks = roi._triple(chunks)
    roi._require(min(chunks) > 0, "positive chunk dimensions required")
    plan = union.verify(src, windows)
    union.require_box(plan, start, stop, margin)
    header = roi._loads(plan["zarray"])
    sep = header.get("dimension_separator", ".")
    fill = header["fill_value"]
    pitch = header["chunks"]
    low = [max(0, n - m) for n, m in zip(start, margin)]
    high = [min(n, v + m) for n, v, m in zip(header["shape"], stop, margin)]
    size = [high[i] - low[i] for i in order]
    chunks = [min(a, b) for a, b in zip(chunks, size)]
    origin = low.copy()
    for i, axis in zip(order, axes):
        if axis < 0:
            origin[i] = high[i] - 1
    meta = dict(format="roi-crop-v1", axes=axes, origin_zyx=origin, shape=size,
                start_zyx=start, stop_zyx=stop, margin_zyx=margin,
                clipped_start_zyx=low, clipped_stop_zyx=high,
                coverage_sha256=roi.digest(plan))
    out_header = dict(header, shape=size, chunks=chunks)

    @lru_cache(maxsize=8)
    def read(index):
        key = sep.join(map(str, index))
        want = plan["chunks"][key]
        if want == "absent":
            return None
        data = roi._read(src / "array", key, math.prod(pitch))
        roi._require(union._valid(data, want), "input changed: " + key)
        return np.frombuffer(data, np.uint8).reshape(pitch)

    source_chunks = [chunks[order.index(i)] for i in range(3)]
    def build(index):
        # Work in source order until the entire output tile has been populated.
        bounds = [None] * 3
        for j, i in enumerate(order):
            a = chunks[j] * index[j]
            b = min(a + chunks[j], size[j])
            bounds[i] = (low[i] + a, low[i] + b) if axes[j] > 0 else (high[i] - b, high[i] - a)
        ranges = [range(a // c, (b - 1) // c + 1) for (a, b), c in zip(bounds, pitch)]
        tile = np.full(source_chunks, fill or 0, np.uint8)
        present = False
        for key in itertools.product(*ranges):
            block = read(key)
            if block is None:
                continue
            present = True
            dst_slices, src_slices = [], []
            for (a, b), n, c in zip(bounds, key, pitch):
                base = n * c
                left, right = max(a, base), min(b, base + c)
                dst_slices.append(slice(left - a, right - a))
                src_slices.append(slice(left - base, right - base))
            tile[tuple(dst_slices)] = block[tuple(src_slices)]
        if not present:
            return None
        for j, i in enumerate(order):
            if axes[j] < 0:
                # Reflect valid cells only. Edge padding stays at the end.
                sel = [slice(None)] * 3
                sel[i] = slice(0, bounds[i][1] - bounds[i][0])
                view = tile[tuple(sel)]
                view[:] = np.flip(view, axis=i).copy()
        return tile.transpose(order).tobytes()

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "crop"
        root = stage / "array"
        root.mkdir(parents=True)
        payload = 0
        grid = [range((n + c - 1) // c) for n, c in zip(size, chunks)]
        for idx in itertools.product(*grid):
            data = build(idx)
            if data is not None:
                path = root / sep.join(map(str, idx))
                path.parent.mkdir(parents=True, exist_ok=True)
                roi._write_verified(path, data)
                payload += len(data)
        meta.update(payload_bytes=payload)
        roi._write_verified(root / ".zarray", roi._encoded(out_header))
        roi._write_verified(stage / "transform.json", roi._encoded(meta))
        roi._new(dest, [src])
        stage.rename(dest)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package")
    parser.add_argument("destination")
    parser.add_argument("--window", nargs=2, action="append", required=True, metavar=("INVENTORY", "SHA256"))
    for name in ("start", "stop", "margin", "axes", "chunks"):
        default = {"margin": [0]*3, "axes": [1, 2, 3], "chunks": [64]*3}.get(name)
        parser.add_argument("--"+name, nargs=3, type=int, default=default, required=default is None)
    a = vars(parser.parse_args())
    try:
        pairs = [(roi._loads(roi._read_file(Path(path))), pin) for path, pin in a.pop("window")]
        print(json.dumps(export(windows=pairs, **a), indent=2))
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as err:
        parser.error(str(err))
