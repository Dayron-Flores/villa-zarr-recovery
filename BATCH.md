# Recover what is ready while waiting for other chunks

A single unresolved chunk stops the strict [union](UNION.md). When the windows can be delivered separately, [roi_batch.py](roi_batch.py) finds the subset available on a primary mirror and writes just those complete windows in a verified bundle. It returns the zero-based window numbers. Read only the released coverage and preserve the original pins. A failure to find a replacement in the backup blocks the planned bundle. Run with zero budget for a primary-only release.

```python
import json
from pathlib import Path
from roi_batch import assemble_batch, plan_batch
from roi_union import verify, require_box

# paths_and_pins contains (inventory filename, independently recorded SHA-256).
def recover(paths_and_pins, primary, backup, new_folder):
    windows = [(json.loads(Path(p).read_bytes()), digest) for p, digest in paths_and_pins]
    cap = 12 * 1024**2
    proposal = plan_batch(windows, primary, spare_bytes=cap)
    print(proposal["keys"])
    report = assemble_batch(windows, primary, [backup], new_folder, spare_bytes=cap)
    if report["status"] == "ok":
        chosen = [windows[i] for i in report["ready"]]
        plan = verify(new_folder, chosen)
        for inv, _ in chosen:
            require_box(plan, inv["start"], inv["stop"], inv["margin"])
    return report
```

The scheduler searches distinct unions of missing-key sets. Any useful choice of replacement keys can discard keys that finish no window. This makes the search exact for the number of complete requested windows when a valid replacement is available for every priced key. It breaks ties by smaller payload and then key order. Unknown source states stay excluded. With nonuniform access costs this is not a time optimizer. It defaults to a maximum of 50,000 states and raises on overflow. Split large jobs or lower the budget. The primary is read for planning and again for assembly. This is most useful when access to the backups is limited. The cap counts verified distinct replacement bytes. It excludes reads of unusable copies, primary reads, metadata and local output traffic. Use stable local files throughout.

## What changes on PHerc0211

The [replay](batch_replay.py) redistributes 342 verified blocks into three temporary copies using the recorded split in [regions.json](overlap/regions.json). It makes no network requests. Supply one complete directory or repeat the option for partial sources. Use a temporary volume with about 2 GiB free.

```sh
python -I -B batch_replay.py --copy /path/to/level/0 > replay.csv
```

Strict recovery of the entire batch from the first mirror alone yielded no array. The new primary-only route released 11 of the 32 windows. With a 12 MiB backup payload, scheduled delivery released 17 windows versus 15 when fetching distinct missing keys in request order. The [eleven tested caps](batch_results.csv) include three ties. They are separate runs and savings should not be added across caps. The comparator uses the same primary, key order within each request and budget. Each successful output was reopened from its pinned subset.

## Known fill at an actual scan boundary

Run `python -I -B sparse_replay.py --fetch` to request the public object listing for one prefix and a single 2 MiB data block. For an offline rerun supply `--local listing.xml block.bin`. The [script](sparse_replay.py) verifies the complete non-truncated list for PHerc0211 at block prefix 75/30 and the hash of block 11. Block 10 is absent and the array defines fill as zero. A synthetic stale copy of block 11 in that slot would introduce 81,920 nonzero voxels. Without evidence for the missing slot the tool blocked the output. With confirmed source absence the regenerated array kept it sparse, while the actual neighbor remained byte-identical. [Result](sparse_results.json)

Only use confirmed absence from the same authoritative source and revision. A missing file in a partial cache or a failed network request alone is insufficient. The replay uses the public level and data credit in the [scan demo](demo/README.md).
