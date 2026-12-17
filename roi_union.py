"""One partial Zarr v2 array for multiple independently pinned regions.

Import the companion roi_repair.py from the original release. Single writer on
stable local paths only. Check each whole interpolation footprint with require_box.
Raw Zarr readers cannot tell an unrequested key from known sparse fill.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

def _companion():
    # Keep isolated mode (-I) and load only the reviewed core, beside this file.
    import importlib.util
    folder = Path(__file__).resolve().parent
    core = folder / "roi_repair.py"
    content = core.read_bytes().replace(b"\r\n", b"\n")
    expected = "8b46c61aad31ba9767141dff637392e6c1418b9186bddbc5405ce95f56b904d6"
    if hashlib.sha256(content).hexdigest() != expected:
        raise ImportError("unexpected roi_repair.py revision")
    spec = importlib.util.spec_from_file_location("roi_repair", core)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


roi = _companion()


def coverage(windows):
    """Combine [(roi-v1 inventory, independent SHA-256), ...] at chunk granularity."""
    merged = {}
    pins = []
    header = None
    references = 0
    for inv, pin in windows:
        roi._require(roi.digest(inv) == pin, "inventory SHA-256 mismatch")
        roi._require(inv["format"] == "roi-v1", "unsupported inventory")
        text = inv["zarray"]
        roi._require(isinstance(text, str), "expected original header")
        if header is None:
            header = text
        roi._require(header == text, "inconsistent headers")
        keys, _, fill = roi._grid(text, inv["start"], inv["stop"], inv["margin"])
        entries = inv["chunks"]
        roi._require(isinstance(entries, dict) and entries.keys() == set(keys),
                     "incomplete or extra keys")
        for key in keys:
            value = entries[key]
            roi._require(isinstance(value, str) and
                         (value in ("unknown", "absent") or re.fullmatch("[0-9a-f]{64}", value)),
                         "invalid chunk digest")
            roi._require(value != "absent" or fill is not None, "undefined fill")
            roi._require(merged.setdefault(key, value) == value, "conflict for " + key)
        pins.append(pin)
        references += len(keys)
    roi._require(pins, "no regions")
    return {"format": "roi-union-v1", "zarray": header, "chunks": merged,
            "inventory_sha256": pins, "references": references}


def require_box(plan, start, stop, margin=0):
    """Reject uncovered chunks. Coordinates are integer ZYX and stop is exclusive."""
    roi._require(plan["format"] == "roi-union-v1", "unsupported coverage")
    pad = [margin] * 3 if type(margin) is int else margin
    keys, _, _ = roi._grid(plan["zarray"], start, stop, pad)
    for key in keys:
        roi._require(plan["chunks"].get(key, "unknown") != "unknown",
                     "outside verified coverage: " + key)


def _valid(data, want):
    return bool(data) and hashlib.sha256(data).hexdigest() == want


def verify(package, windows):
    """Rebuild the plan from trusted inputs and verify coverage and payload on disk."""
    dest = roi._source(package)
    plan = coverage(windows)
    roi._require(roi._read_file(dest / "coverage.json") == roi._encoded(plan),
                 "coverage mismatch")
    root = roi._source(dest / "array")
    roi._require(roi._read_file(root / ".zarray") == plan["zarray"].encode("utf-8"),
                 "header mismatch")
    size = math.prod(roi._loads(plan["zarray"])["chunks"])
    for key, want in plan["chunks"].items():
        data = roi._read(root, key, size)
        roi._require((data is None if want == "absent" else _valid(data, want)),
                     "output mismatch: " + key)
    return plan


def repair_union(windows, copies, destination):
    """Commit array/ and coverage.json together, only if every region is complete."""
    plan = coverage(windows)
    header = plan["zarray"].encode("utf-8")
    size = math.prod(roi._loads(header)["chunks"])
    roots = [roi._source(d) for d in copies]
    roi._require(roots, "no local sources")
    dest = roi._new(destination, roots)
    for root in roots:
        try:
            meta = roi._read_file(root / ".zarray")
        except FileNotFoundError:
            continue
        roi._require(meta == header, "copy .zarray mismatch")
    counts = dict.fromkeys(("present", "recovered", "absent", "missing", "unknown", "corrupt"), 0)
    report = {"coverage_sha256": roi.digest(plan), "counts": counts, "status": "blocked",
              "references": plan["references"], "unique": len(plan["chunks"]),
              "chunks": [], "bytes_copied": 0, "bytes_recovered": 0}
    with tempfile.TemporaryDirectory(prefix=".union-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "bundle"
        array = stage / "array"
        array.mkdir(parents=True)
        for key, want in plan["chunks"].items():
            row = {"key": key, "attempts": [], "source": None}
            if want in ("absent", "unknown"):
                state = want
            else:
                state = "missing"
                for i, root in enumerate(roots):
                    data = roi._read(root, key, size)
                    if data is None:
                        row["attempts"].append("missing")
                    elif not _valid(data, want):
                        state = "corrupt"
                        row["attempts"].append("corrupt")
                    else:
                        row["source"] = i
                        row["attempts"].append("verified")
                        state = "recovered" if i else "present"
                        path = array / key
                        path.parent.mkdir(parents=True, exist_ok=True)
                        roi._write_verified(path, data)
                        break
            row["status"] = state
            counts[state] += 1
            report["chunks"].append(row)
        if not (counts["missing"] or counts["unknown"] or counts["corrupt"]):
            roi._write_verified(array / ".zarray", header)
            roi._write_verified(stage / "coverage.json", roi._encoded(plan))
            roi._new(dest, roots)
            stage.rename(dest)
            report.update(status="ok", bytes_copied=size * (counts["present"] + counts["recovered"]),
                          bytes_recovered=size * counts["recovered"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination")
    parser.add_argument("--window", nargs=2, metavar=("INVENTORY", "SHA256"),
                        required=True, action="append")
    parser.add_argument("--copy", dest="copies", required=True, action="append")
    args = parser.parse_args()
    try:
        windows = [(roi._loads(roi._read_file(Path(p))), pin) for p, pin in args.window]
        result = repair_union(windows, args.copies, args.destination)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "ok" else 3
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())


