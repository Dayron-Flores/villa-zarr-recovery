# Read verified CT regions and follow a surface in memory

[The reader](roi_stream.py) takes the same trusted region inventories as [the union writer](UNION.md). It serves dense ZYX boxes and sparse samples directly from local copies, with no intermediate Zarr output. It does not modify the source folders or fetch missing data.

## Measured effects on PHerc0211

We replayed the [32 public reference footprints](overlap/README.md) with three local caches containing different portions of the same volume. Each chunk holds 2 MiB. Payload counts measure bytes returned to the reader by files, excluding headers, inventory creation and independent correctness checks. They do not measure physical disk traffic, network traffic or elapsed time.

| Request | Retained blocks | Verified block loads | From later copies | Payload | Output checked |
|---|---:|---:|---:|---:|---:|
| 32 dense boxes | 0 | 619 | 71 | 1,238 MiB | 287,807,595 voxels |
| Same boxes | 64 | 429 | 44 | 858 MiB | 287,807,595 voxels |
| Surface, 17 planes | 64 | 268 | 36 | 536 MiB | 32,924,784 intensities |
| Diagonal probe ribbons | 64 | 212 | 27 | 424 MiB | 1,048,576 intensities |

1. **Read boxes from incomplete copies.** Reusing verified blocks across consecutive requests saved 380 MiB of payload reads (30.7%). Both dense runs matched independent box construction byte for byte. Neither run wrote an intermediate array. Processing the windows separately with zero retention is the baseline. The [union writer](overlap/README.md) can write all 342 distinct blocks once if persistent output is needed.
2. **Sample only the trilinear footprint.** For the same surface with the same 64-block budget, evaluating only corners with nonzero weight saved a further 322 MiB of reads (37.5%) compared with loading the 32 enclosing boxes. The sparse sampler returned the 17 surface intensities per pixel needed for rendering. It omits off-surface voxels required for a dense volume. The 32 rounded window hashes matched the [previous Villa render](overlap/ventanas.csv). All samples agreed with independent SciPy interpolation to absolute error below 1e-9, with zero differences after rounding to uint8.

The diagonal probe uses deterministic artificial coordinates covering the extent of each real CT box. This separate control makes the sampler testable without surface software. It passed the same SciPy checks. [Measured CSV](stream_results.csv) · [Test and replay code](test_stream.py).

These measurements concern input fidelity and requested payload. Sampling can be CPU intensive. Actual savings depend on surface shape, window order and cache size. No improvement in text legibility has been measured.

## Use from Python

Run from the kit directory with Python 3.10+ and NumPy installed. Pin each inventory independently following the [recovery instructions](README.md). Never use a digest newly computed from an unverified input as the trust anchor.

```python
import json
from pathlib import Path
from roi_stream import Stream

# region.json covers the example box and its interpolation neighbours.
inventory = json.loads(Path("region.json").read_text())
pin = Path("trusted.sha256").read_text().strip()
reader = Stream([(inventory, pin)], ["primary/0", "backup/0"], cache=64)
volume = reader.read([128, 256, 384], [256, 384, 512])
values = reader.sample([[128.25, 258.5, 385.0], [130.0, 257.0, 386.25]])
print(volume.shape, values, reader.stats)
reader.clear()
```

- Use global ZYX voxel centres at a single scale. Dense bounds are integer triples with exclusive stops. Sparse points have shape `(..., 3)` and return float64 values of shape `(...,)`. Reverse the last axis of XYZ coordinates before sampling.
- Coverage is validated at chunk granularity with `roi_union.coverage`. All windows must come from the same trusted array revision. The reader accepts uncompressed, unfiltered Zarr v2 3D C-order uint8 chunks, with full physical edge chunks. A raw cache may omit the header. If present it must match exactly.
- Unknown or uncovered required keys raise an exception. Missing or corrupt local blocks are retried in order with the next source. An explicitly confirmed sparse absence uses the pinned fill value. A sample at an integer voxel does not require the following voxel. A fractional coordinate requires every corner with nonzero weight. Out-of-volume coordinates are rejected.
- Use one reader per worker with immutable local sources. The least recently used block is evicted at capacity. A cache of 64 chunks here retains up to 128 MiB of payload. Additional memory is needed for arrays, temporary reads and interpolation. The optional `batch` argument to `sample` bounds the number of points processed together. Use smaller batches or request smaller boxes to reduce temporary memory.

## Reproduce

For the nine synthetic tests install NumPy and SciPy. They cover boundary voxels, unknown gaps, missing neighbours, nonzero fill, changed headers, corrupt and missing copies, trilinear interpolation and eviction. Running them requires no scans.

```sh
python -I -B test_stream.py
```

Use the same local level-0 copies as the [overlap experiment](overlap/README.md) for the dense and diagonal replay. Pin checks use the SHA-256 of [regions.json](overlap/regions.json). Repeat the copy argument for additional caches. A complete copy alone will give zero secondary loads.

```sh
python -I -B test_stream.py --copy /path/to/level/0
```

For the 17-plane surface replay add the public tifxyz folder with its original `meta.json`, `x.tif`, `y.tif` and `z.tif`. The test pins the four hashes. Use a Villa Python installation providing `vesuvius.tifxyz_label_transfer`. The recorded run used [Villa revision 62b2fde](https://github.com/ScrollPrize/villa/tree/62b2fde3dd2e3f73c70c51be7a9d943bd8565173), Python 3.14.10, NumPy 2.4.6 and SciPy 1.18.0. It uses Villa's surface geometry, the same coordinate rounding as the original render, offsets −8 through +8 and a SciPy order-1 reference. The reader receives only points, inventories and local source paths. All output is printed to standard output.

```sh
python -I -B test_stream.py --copy /cache/a --copy /cache/b --copy /cache/c --surface /path/to/mesh.tifxyz
```

The public scan is PHerc0211, volume `20250821151803`. The [reference mesh metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/meta.json) and three TIFFs come from the same public mesh folder. Data credit goes to G. Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. [Data and citation](https://scrollprize.org/data#how-to-cite). The test includes no scan volumes or meshes.
