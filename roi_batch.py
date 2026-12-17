"""Release complete Zarr windows first and budget distinct missing payloads."""
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_union as union
roi = union.roi


def plan_batch(windows, primary, spare_bytes=0, *, max_states=50000):
    """Maximise the number of complete footprints given a primary and a byte cap.

    All blocks have the same encoded size. A required replacement is charged
    once per key, even when shared. A plan assumes the spare has the payload.
    assemble_batch rechecks this before committing. Use immutable sources.
    """
    roi._require(type(spare_bytes) is int and spare_bytes >= 0, "invalid spare budget")
    roi._require(type(max_states) is int and max_states > 0, "invalid search bound")
    windows = list(windows)
    coverage = union.coverage(windows)
    size = math.prod(roi._loads(coverage["zarray"])["chunks"])
    root = roi._source(primary)
    try:
        header = roi._read_file(root / ".zarray")
    except FileNotFoundError:
        pass
    else:
        roi._require(header == coverage["zarray"].encode(), "unexpected primary metadata")
    needs = set()
    for key, want in coverage["chunks"].items():
        if want in ("unknown", "absent"):
            continue
        if not union._valid(roi._read(root, key, size), want):
            needs.add(key)
    demands = {}
    unknown = []
    for i, (inv, _) in enumerate(windows):
        if "unknown" in inv["chunks"].values():
            unknown.append(i)
        else:
            demands[i] = frozenset(needs.intersection(inv["chunks"]))
    capacity = spare_bytes // size
    # Every optimal useful purchase is a union of whole-window demands.
    reachable = {frozenset()}
    all_needed = frozenset().union(*demands.values())
    if len(all_needed) <= capacity:
        reachable.add(all_needed)
    else:
        for addition in sorted(set(demands.values()), key=lambda e: (len(e), sorted(e))):
            if not addition or len(addition) > capacity:
                continue
            for state in tuple(reachable):
                candidate = state | addition
                if len(candidate) <= capacity:
                    reachable.add(candidate)
                    roi._require(len(reachable) <= max_states, "split job or lower byte budget")
    def score(keys):
        return (-sum(v <= keys for v in demands.values()), len(keys), sorted(keys))
    keys = min(reachable, key=score)
    ready = [i for i, v in demands.items() if v <= keys]
    return dict(ready=ready, deferred=[i for i in demands if i not in ready],
                unknown=unknown, keys=sorted(keys), budget=spare_bytes,
                replacement_bytes=len(keys)*size, states=len(reachable))


def assemble_batch(windows, primary, spares, destination, spare_bytes=0):
    """Materialize one verified union of the ready subset. Never fills a gap."""
    windows = list(windows)
    report = plan_batch(windows, primary, spare_bytes)
    if not report["ready"]:
        return dict(report, status="empty")
    chosen = [windows[i] for i in report["ready"]]
    result = union.repair_union(chosen, [primary, *spares], destination)
    if result["status"] == "ok":
        union.verify(destination, chosen)
        roi._require(result["bytes_recovered"] == report["replacement_bytes"],
                     "primary changed while running")
    return dict(report, status=result["status"], assembly=result)
