# A single verified array for overlapping regions

`roi_union.py` is an optional companion to `roi_repair.py`. Place both files in the same folder and run with Python 3.10 or later. This revision accepts the reviewed core with SHA-256 `8b46c61aad31ba9767141dff637392e6c1418b9186bddbc5405ce95f56b904d6` after converting CRLF to LF. The implementation and synthetic tests require only the standard library.

## Build the union

Prepare one roi-v1 inventory per region with the core's inventory command. Store the resulting SHA-256 pins independently. Every region must refer to the **same scan, scale, array and revision**. Comparing headers and overlapping hashes detects many mismatches. Two disjoint inventories with identical headers cannot prove that they belong to the same scan.

```sh
python -I -B roi_union.py combined --copy primary/0 --copy secondary/0 \
  --window left.json PIN_LEFT --window right.json PIN_RIGHT
```

Replace the example pins with the independently recorded values. Add more copies and windows by repeating the corresponding options. Choose a new destination under an existing local directory, outside the source trees. Use one writer, stable local paths and trusted inputs. Keep the report on standard output separately from the arrays. The program resolves all paths locally. It supports the same uncompressed, unfiltered three-dimensional C-order uint8 Zarr v2 arrays as the core, with full-size physical edge chunks.

A successful invocation commits two items in the same directory.

- `combined/array/` contains the exact source header and one verified file per stored chunk, using the original global indices.
- `combined/coverage.json` lists the original inventory pins and the allowed keys. Each key has a SHA-256 or the explicit state `absent` for confirmed source fill. Unlisted keys have unknown coverage.

If overlapping inventories disagree on a digest or state, or an input digest or header fails verification, the operation rejects the request. A missing, corrupt or unknown required chunk blocks the whole result. Confirmed source fill stays sparse. A physical zero block remains a stored chunk with its own hash. Exit codes are 0 for success, 3 for blocked recovery and 2 for invalid input or an I/O failure. As with the core, exclusive writes, immediate readback and staging reduce partial results. The program does not guarantee persistence after power loss.

## Check the full interpolation footprint

**Ordinary readers can silently return fill outside verified coverage.** The sidecar alone does not change Villa. Call the guard before reading each footprint. Include the neighbors required by interpolation, any smoothing kernel and every depth offset. When a large box contains gaps, split it into smaller covered boxes. The check is at whole-chunk granularity, including the rest of each verified chunk. Start and stop are integer ZYX coordinates in source voxels. Stop is exclusive.

```python
from pathlib import Path
import json
from roi_union import repair_union, verify, require_box

def prepare(pinned_files, copies, destination, integer_footprints):
    windows = [(json.loads(Path(path).read_bytes()), pin) for path, pin in pinned_files]
    report = repair_union(windows, copies, destination)
    if report["status"] != "ok":
        raise RuntimeError(report["counts"])
    plan = verify(destination, windows)
    for start, stop in integer_footprints:
        require_box(plan, start, stop)
    return Path(destination) / "array"
```

Use the plan returned by `verify` and keep the bundle unchanged while reading. The optional fourth argument to `require_box` expands the queried box by an integer or three ZYX margins, clipped at array boundaries. The same guard can verify any later integer footprint against the plan. To reopen the bundle, call `verify` again with the original independently pinned inventories. It reconstructs the plan, verifies its exact encoded form, rechecks all payloads and confirms that declared sparse chunks have no file. The sidecar and a digest created by the same run cannot substitute for independent inputs.

## Tests

```sh
python -I -B test_union.py
```

The tests exercise overlapping and disjoint regions, duplicate writes, out-of-coverage reads, fill, unknowns, corruption and fallback, atomic output, metadata integrity, readback tampering and command-line behavior. The optional local benchmark uses project-specific paths and is separate from the reusable implementation.
