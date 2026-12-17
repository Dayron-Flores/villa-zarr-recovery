"""Rebuild one region of a sparse Zarr v2 array from verified local chunks."""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _loads(data):
    return json.loads(data, object_pairs_hook=_unique)


def _encoded(inventory):
    return json.dumps(inventory, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(inventory):
    """SHA-256 of canonical JSON. Pin this value separately from the inventory."""
    return hashlib.sha256(_encoded(inventory)).hexdigest()


def _local(path):
    path = Path(path)
    _require(not str(path).startswith(("//", "\\\\")), "use a local path")
    _require(".." not in path.parts, "use a path without '..'")
    path = path.absolute()
    if os.name == "nt":
        _require(all(":" not in p and not p.endswith((" ", ".")) for p in path.parts[1:]),
                 "use plain Windows filenames")
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            break
        _require(not stat.S_ISLNK(info.st_mode) and
                 not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                 "links and reparse points are unsupported")
    return path


def _source(path):
    path = _local(path)
    _require(path.is_dir(), "source must be an array directory")
    return path


def _new(path, sources):
    path = _local(path)
    _require(path.parent.is_dir() and not path.exists(), "use a new path in an existing folder")
    _require(not any(path.is_relative_to(root) for root in sources), "output inside a source")
    for parent in path.parents:
        _require(not any(parent.samefile(root) for root in sources), "output aliases a source")
        try:
            (parent / ".zarray").lstat()
        except FileNotFoundError:
            continue
        raise ValueError("output inside an array")
    return path


def _read_file(path, size=None):
    """Reject special files or links, and detect input changes during a read."""
    path = _local(path)
    before = path.lstat()
    _require(stat.S_ISREG(before.st_mode), "expected a regular file")
    if size is not None and before.st_size != size:
        return b""

    def open_local(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0))

    with open(path, "rb", opener=open_local) as stream:
        check = os.fstat(stream.fileno())
        _require(os.path.samestat(before, check), "input changed before opening")
        data = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
    _require(len(data) == before.st_size == after.st_size and
             before.st_mtime_ns == after.st_mtime_ns, "input changed during read")
    return data


def _write_verified(path, data):
    """Create exclusively and read back the bytes before accepting the file."""
    path = _local(path)
    with path.open("xb") as stream:
        _require(stream.write(data) == len(data), "short write")
    _require(_read_file(path) == data, "output verification failed")


def _triple(values):
    values = list(values)
    _require(len(values) == 3 and all(type(x) is int and x >= 0 for x in values),
             "expected three nonnegative integers in ZYX order")
    return values


def _grid(header, start, stop, margin):
    meta = _loads(header)
    _require(isinstance(meta, dict) and meta.get("zarr_format") == 2, "expected Zarr v2")
    _require(meta.get("dtype") == "|u1" and meta.get("order") == "C" and
             meta["compressor"] is None and meta["filters"] in (None, []),
             "expected uncompressed, unfiltered, C-order |u1")
    fill = meta["fill_value"]
    _require(fill is None or (type(fill) is int and 0 <= fill <= 255), "invalid uint8 fill")
    sep = meta.get("dimension_separator", ".")
    _require(sep in (".", "/"), "unsupported dimension separator")
    shape, chunks = _triple(meta["shape"]), _triple(meta["chunks"])
    ranges = []
    for a, b, m, n, c in zip(_triple(start), _triple(stop), _triple(margin), shape, chunks):
        _require(a < b <= n and c > 0, "invalid region, shape or chunk size")
        ranges.append(range(max(a - m, 0) // c, (min(b + m, n) - 1) // c + 1))
    keys = [sep.join(map(str, index)) for index in itertools.product(*ranges)]
    return keys, math.prod(chunks), fill


def _read(root, key, size):
    try:
        return _read_file(root / key, size)
    except FileNotFoundError:
        return None


def build_inventory(reference, start, stop, margin=0, *, absent=(), complete=False):
    """Record each required chunk from an independent, trusted local reference."""
    root = _source(reference)
    header = _read_file(root / ".zarray").decode("utf-8")
    start, stop = _triple(start), _triple(stop)
    margin = _triple([margin] * 3 if type(margin) is int else margin)
    keys, size, fill = _grid(header, start, stop, margin)
    absent = set(absent)
    _require(type(complete) is bool and not (absent and complete), "choose one absence policy")
    _require(absent.issubset(keys), "declared absence outside the requested grid")
    entries = {}
    for key in keys:
        data = _read(root, key, size)
        if data is None:
            known = complete or key in absent
            entries[key] = "absent" if known and fill is not None else "unknown"
        else:
            _require(data and key not in absent, "bad reference length or conflicting absence: " + key)
            entries[key] = hashlib.sha256(data).hexdigest()
    return {"format": "roi-v1", "zarray": header, "start": start, "stop": stop,
            "margin": margin, "chunks": entries}


def repair(inventory, copies, destination, *, expected_sha256):
    """Write a new array only when all required chunks can be accounted for."""
    _require(digest(inventory) == expected_sha256, "inventory SHA-256 mismatch")
    _require(inventory["format"] == "roi-v1", "unsupported inventory")
    header = inventory["zarray"]
    _require(isinstance(header, str), "expected the original .zarray text")
    keys, size, fill = _grid(header, inventory["start"], inventory["stop"], inventory["margin"])
    entries = inventory["chunks"]
    _require(isinstance(entries, dict) and entries.keys() == set(keys), "incomplete or extra keys")
    roots = [_source(x) for x in copies]
    _require(roots, "provide at least one local copy")
    dest = _new(destination, roots)
    for root in roots:
        try:
            meta = _read_file(root / ".zarray")
        except FileNotFoundError:
            continue
        _require(meta == header.encode("utf-8"), "copy .zarray mismatch")

    counts = dict.fromkeys(("present", "recovered", "absent", "unknown", "missing", "corrupt"), 0)
    rows = []
    report = {"inventory_sha256": expected_sha256, "counts": counts, "chunks": rows,
              "status": "blocked", "bytes_copied": 0, "bytes_recovered": 0}
    with tempfile.TemporaryDirectory(prefix=".roi-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "array"
        stage.mkdir()
        for key in keys:
            wanted = entries[key]
            row = {"key": key, "source": None, "attempts": []}
            if wanted in ("absent", "unknown"):
                _require(wanted != "absent" or fill is not None, "undefined fill for absent chunk")
                state = wanted
            else:
                _require(re.fullmatch("[0-9a-f]{64}", wanted), "invalid chunk SHA-256")
                state = "missing"
                for i, root in enumerate(roots):
                    data = _read(root, key, size)
                    if data is None:
                        row["attempts"].append("missing")
                    elif not data or hashlib.sha256(data).hexdigest() != wanted:
                        row["attempts"].append("corrupt")
                        state = "corrupt"
                    else:
                        row["attempts"].append("verified")
                        row["source"] = i
                        state = "present" if i == 0 else "recovered"
                        target = stage / key
                        target.parent.mkdir(parents=True, exist_ok=True)
                        _write_verified(target, data)
                        break
            counts[state] += 1
            row["status"] = state
            rows.append(row)
        if not (counts["missing"] or counts["corrupt"] or counts["unknown"]):
            _write_verified(stage / ".zarray", header.encode("utf-8"))
            _new(dest, roots)
            stage.rename(dest)
            report.update(status="ok", bytes_copied=size * (counts["present"] + counts["recovered"]),
                          bytes_recovered=size * counts["recovered"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("inventory", help="pin an independent reference region")
    create.add_argument("reference")
    create.add_argument("output")
    create.add_argument("--start", type=int, nargs=3, required=True, metavar=("Z", "Y", "X"))
    create.add_argument("--stop", type=int, nargs=3, required=True, metavar=("Z", "Y", "X"))
    create.add_argument("--margin", type=int, nargs="+", default=[0], help="one or three voxel counts")
    policy = create.add_mutually_exclusive_group()
    policy.add_argument("--absent", action="append", default=[], help="confirmed absent key, repeatable")
    policy.add_argument("--complete", action="store_true", help="assert complete regional reference")
    restore = commands.add_parser("repair", help="assemble a verified array in a new directory")
    restore.add_argument("inventory")
    restore.add_argument("destination")
    restore.add_argument("copies", nargs="+")
    restore.add_argument("--sha256", required=True, help="independently pinned inventory digest")
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            output = _new(args.output, [_source(args.reference)])
            margin = args.margin[0] if len(args.margin) == 1 else args.margin
            inv = build_inventory(args.reference, args.start, args.stop, margin,
                                  absent=args.absent, complete=args.complete)
            _write_verified(output, _encoded(inv))
            print(digest(inv))
            return 0
        inv = _loads(_read_file(args.inventory))
        report = repair(inv, args.copies, args.destination, expected_sha256=args.sha256)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "ok" else 3
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
