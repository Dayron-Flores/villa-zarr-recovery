# Exporting compact CT windows and changing the viewing axis

[roi_crop.py](roi_crop.py) turns a [verified union](UNION.md) into a complete local Zarr v2 array. This helps if a colleague needs just one subvolume, or if you want to inspect a cross-section along a different axis in Villa. The crop can start and stop inside a source block. You can map picked voxel coordinates back to the original scan.

## Two comparisons on real data

We used the [32 fixed windows](overlap/README.md) from PHerc0211. Each window is the bounding box of a surface sampling footprint. Villa reopened every array offline. See [all per-window measurements](crop_results.csv).

**1. Reduce the size of independent exports.** Keeping the original global grid requires carrying all 128³ source blocks that touch each window. Repacking each exact box with output chunks of at most 64³ saved 829.03 MiB across the 32 exports. All 32 were smaller.

| Metric summed over independent windows | Original block layout | Compact crop |
|---|---:|---:|
| Chunk payload in bytes | 1,298,137,088 | 428,834,816 |
| Voxel values compared | 287,807,595 | 287,807,595 |
| Differences from the verified source | 0 | 0 |

The 66.97% reduction measures output payload, including physical edge padding. It excludes headers, sidecars, intermediate writes and the input union. Overlapping windows are counted independently in both columns. This comparison applies to sending each crop separately. If all consumers share a filesystem, keeping a single [union](UNION.md) can avoid repeated assembly. Small chunks may increase filesystem overhead.

**2. Read sagittal sections with a smaller block footprint.** For each box we exported two arrays with the same nominal 8 × 64 × 64 chunk size. One kept ZYX storage. The other put reversed X first, followed by Z and Y. We read the same central X plane from both using Villa. This brought the total payload of the blocks intersecting those planes down by 86.36%. Every window improved.

| Metric for 32 planes | Z first | Reversed X first |
|---|---:|---:|
| Intersecting blocks | 3,234 | 441 |
| Bytes in those blocks | 105,545,728 | 14,397,440 |
| Pixels identical to the source | 1,374,537 | 1,374,537 |

We summed the file sizes of the exact block keys intersecting each plane. The result describes the storage footprint. The reader may cache or prefetch blocks. These figures cannot predict elapsed time or bytes actually read. The short axis may be smaller than 64 voxels, in which case we clip the chunk dimension. Each orientation has a different amount of edge padding. Optimizing for X planes can make Z planes more expensive.

In a separate full-volume check at 64³, undoing the permutation and reflection recovered every one of the 287,807,595 voxel values. We also verified 1,024 random voxel coordinates per box in both layouts, including the corresponding values after the coordinate round trip.

## Usage

Use Python 3.10+ and NumPy, with the three companion modules in the same directory. Repeat the same inventory and pin arguments in the same order used to build the union. Always obtain the SHA-256 pins independently of the files they protect.

```sh
python -I -B roi_crop.py combined local-copy \
  --window left.json PIN_LEFT --window right.json PIN_RIGHT \
  --start 8240 3400 3760 --stop 8420 3580 3850 --margin 8 4 2
```

Replace the example coordinates with a covered box. The input coordinates are global source voxels in ZYX order, start inclusive and stop exclusive. Margins extend both sides, clipped at the source boundaries. The union must cover all blocks touched by the resulting box. `union.verify` checks the whole package before the export and `require_box` rejects unlisted blocks. Confirmed sparse fill is preserved. Stored blocks are rechecked on use. A cache holds up to eight source blocks.

To make X the first axis for sagittal viewing, change the output path and add the two options below.

```sh
python -I -B roi_crop.py combined sagittal \
  --window left.json PIN_LEFT --window right.json PIN_RIGHT \
  --start 8240 3400 3760 --stop 8420 3580 3850 --margin 8 4 2 \
  --axes -3 1 2 --chunks 8 64 64
```

The three signed numbers describe output axes in order. Absolute values 1, 2 and 3 select source Z, Y and X. A negative sign reverses that dimension. The default is `1 2 3`. Chunk sizes refer to output axes. The export only copies, transposes and reflects samples. It never interpolates. Select a new destination outside the source package in an existing folder. Use one writer on stable local paths.

Open `sagittal/array` as a level of a Zarr v2 volume. Keep the adjacent `transform.json` with it. An ordinary reader sees local array coordinates and will not automatically restore the global mapping. The sidecar records the source coverage digest, requested bounds and margins, effective clipped bounds, orientation, array shape and source index at local zero. It describes voxel coordinates at one source level. No voxel spacing or world-space transform is inferred.

```python
import json
from pathlib import Path
import numpy as np
from vc_reader.reader import ZarrReader
from roi_crop import transform

folder = Path("sagittal")
meta = json.loads((folder / "transform.json").read_bytes())
volume = ZarrReader.open(folder / "array", offline=True, cache_writes=False)
plane = volume.read_region([0, 0, 0], (1, *meta["shape"][1:]))
local = [[0, 0, 0], [0, 5.5, 2]]
global_zyx = transform(meta, local)
np.testing.assert_allclose(transform(meta, global_zyx, inverse=True), local)
```

The mapping accepts integer and fractional voxel centers within the array. Negative axes may change handedness. A mesh, normal or physical spacing must be transformed consistently before reusing it. The software does not modify mesh files.

## Reproduction

The [nine synthetic tests](test_crop.py) include all 48 signed permutations on asymmetric arrays, clipped margins, physical edge padding, sparse fill, uncovered neighbors, input corruption, write failures and output conflicts. The tests passed on Windows and Linux.

```sh
python -I -B test_crop.py
```

The [real-data replay](crop_replay.py) needs the same public PHerc0211 level and 342 blocks as [the overlap example](overlap/README.md). Provide a local directory containing the level, or repeat `--copy` for several partial mirrors. The script runs offline, verifies each inventory pin and processes one box at a time in a temporary directory. We used Linux, Python 3.14.10, NumPy 2.4.6 and [Villa 62b2fde](https://github.com/ScrollPrize/villa/tree/62b2fde3dd2e3f73c70c51be7a9d943bd8565173/vc_reader).

```sh
python -I -B crop_replay.py --copy /path/to/level/0 replayed.csv
cmp crop_results.csv replayed.csv
```

These comparisons test storage and coordinate fidelity on one public scan. They do not measure ink recognition. CT data by G. Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. See [dataset credit and terms](https://scrollprize.org/data#how-to-cite). No CT arrays are included here.
