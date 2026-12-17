"""Read pinned local Zarr v2 regions and sample sparse trilinear footprints in RAM."""
from collections import Counter, OrderedDict
import itertools
import math

import numpy as np
import roi_union as union

roi = union.roi


class Stream:
    """One reader per worker. Recreate it when changing scan or revision."""

    def __init__(self, windows, copies, cache=32):
        roi._require(type(cache) is int and cache >= 0, "cache must be a nonnegative block count")
        plan = union.coverage(windows)
        self._plan = plan
        self._roots = [roi._source(root) for root in copies]
        roi._require(self._roots, "no local sources")
        header = plan["zarray"]
        for root in self._roots:
            try:
                meta = roi._read_file(root / ".zarray")
            except FileNotFoundError:
                continue  # Raw partial caches may contain just the numbered keys.
            roi._require(meta == header.encode("utf-8"), "copy .zarray mismatch")
        spec = roi._loads(header)
        self.shape = tuple(spec["shape"])
        self.chunks = tuple(spec["chunks"])
        self._size = math.prod(self.chunks)
        self._sep = spec.get("dimension_separator", ".")
        self._fill = spec["fill_value"]
        self._grid_shape = tuple((n + c - 1) // c for n, c in zip(self.shape, self.chunks))
        roi._require(max(self.shape) <= 2**52 and
                     max(self._size, math.prod(self._grid_shape)) <= np.iinfo(np.intp).max,
                     "array exceeds supported indexing range")
        self._limit = cache
        self._lru = OrderedDict()
        self.stats = Counter()

    def clear(self):
        """Drop retained blocks without resetting read counters."""
        self._lru.clear()

    def _block(self, index):
        key = self._sep.join(str(int(i)) for i in index)
        wanted = self._plan["chunks"].get(key, "unknown")
        roi._require(wanted != "unknown", "outside verified coverage: " + key)
        if wanted == "absent":
            self.stats["fill"] += 1
            return np.broadcast_to(np.uint8(self._fill), self.chunks)
        if key in self._lru:
            self._lru.move_to_end(key)
            self.stats["hits"] += 1
            return self._lru[key]
        for i, root in enumerate(self._roots):
            data = roi._read(root, key, self._size)
            if data is None:
                self.stats["missing"] += 1
                continue
            self.stats["payload_bytes"] += len(data)
            if not union._valid(data, wanted):
                self.stats["corrupt"] += 1
                continue
            block = np.frombuffer(data, np.uint8).reshape(self.chunks)
            self.stats["loads"] += 1
            self.stats[f"copy_{i}"] += 1
            if self._limit:
                self._lru[key] = block
                while len(self._lru) > self._limit:
                    self._lru.popitem(last=False)
            return block
        raise ValueError("no verified local copy: " + key)

    def read(self, start, stop):
        """Copy an integer ZYX box [start, stop) directly into a uint8 array."""
        lo, hi = roi._triple(start), roi._triple(stop)
        union.require_box(self._plan, lo, hi)
        result = np.empty(tuple(b-a for a, b in zip(lo, hi)), np.uint8)
        axes = [range(a//c, (b-1)//c + 1) for a, b, c in zip(lo, hi, self.chunks)]
        for idx in itertools.product(*axes):
            src, dst = [], []
            for a, b, c, i in zip(lo, hi, self.chunks, idx):
                origin = c * i
                left, right = max(a, origin), min(b, origin+c)
                src.append(slice(left-origin, right-origin))
                dst.append(slice(left-a, right-a))
            result[tuple(dst)] = self._block(idx)[tuple(src)]
        return result

    def _gather(self, zyx):
        # Resolve all active corners in a batch by chunk, once per distinct key.
        chunk_ids = np.ravel_multi_index(tuple(zyx // np.array(self.chunks)[:, None]),
                                         self._grid_shape)
        order = np.argsort(chunk_ids, kind="stable")
        cuts = np.flatnonzero(np.diff(chunk_ids[order])) + 1
        values = np.empty(len(order), dtype=np.uint8)
        for group in np.split(order, cuts):
            idx = np.unravel_index(chunk_ids[group[0]], self._grid_shape)
            local = tuple(zyx[d, group] - idx[d]*self.chunks[d] for d in range(3))
            values[group] = self._block(idx)[local]
        return values

    def sample(self, points, batch=65536):
        """Return floating-point trilinear samples at (..., 3) global ZYX voxel centres."""
        roi._require(type(batch) is int and batch > 0, "batch must be a positive integer")
        points = np.asarray(points)
        roi._require(points.ndim >= 1 and points.shape[-1] == 3 and points.dtype.kind in "iuf",
                     "expected real (..., 3) points in ZYX")
        out = np.empty(points.shape[:-1], np.float64)
        source = points.reshape(-1, 3)
        dest = out.reshape(-1)
        for first in range(0, len(source), batch):
            pos = source[first:first+batch].astype(np.float64, copy=False).T
            roi._require(np.isfinite(pos).all() and (pos >= 0).all() and
                         (pos <= (np.array(self.shape)-1)[:, None]).all(),
                         "sample outside voxel centres")
            base = np.floor(pos).astype(np.intp)
            frac = pos - base
            # Integer positions need one neighbour on that axis, including the last voxel.
            corners = np.arange(8)[:, None]
            active = np.ones((8, pos.shape[1]), bool)
            for d, bit in enumerate((4, 2, 1)):
                active &= ((corners & bit) == 0) | (frac[d] != 0)
            code, target = np.nonzero(active)
            offs = (code[None, :] >> np.array([[2], [1], [0]])) & 1
            vals = self._gather(base[:, target] + offs).astype(np.float64)
            for d in range(3):
                t = frac[d, target]
                vals *= np.where(offs[d], t, 1.0 - t)
            dest[first:first+pos.shape[1]] = np.bincount(target, weights=vals,
                                                          minlength=pos.shape[1])
        return out
