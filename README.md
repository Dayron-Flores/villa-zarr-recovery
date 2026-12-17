# Recover and read partial papyrus scans in Villa

A missing CT block can look like blank material. A misplaced one can look like plausible fibers. This toolkit rebuilds usable Zarr regions from local copies, reads sparse surface samples directly, and exports smaller volumes with reversible coordinates.

![Identical sections from the source, damaged copy and repaired cache for three public CT volumes](demo/comparison.png)

In this [controlled three-scan comparison](demo/README.md) the middle column contains simulated faults. Every voxel in the restored cubes matched the public reference. CT imagery by G. Angelotti et al., Vesuvius Challenge, CC BY-NC 4.0. The comparison uses central slices of PHerc0211, PHerc0846A and PHerc0846B.

## Ten changes in one workflow

The first two changes target faults. The next four deliver complete inputs to Villa. The last four change what a renderer reads or what a reviewer receives. Choose the route appropriate to your task. The savings have different baselines and cannot be summed.

| # | Operation and measured comparison | Reproduce |
|---|---|---|
| 1 | Recover both missing and same-size misplaced blocks from a second cache. Villa read 12,526,493 differing voxels before recovery and zero after, across 50,331,648 voxels. | [Three scans](demo/README.md) |
| 2 | Preserve verified source fill in the presence of a stale file. On a PHerc0211 boundary test, 81,920 spurious nonzero values became zero and the real neighbor was unchanged. | [Sparse edge](BATCH.md#known-fill-at-an-actual-scan-boundary) |
| 3 | Share payload across 32 overlapping PHerc0211 windows. Writes fell from 619 chunks to 342, saving 554 MiB. | [Union](overlap/README.md) |
| 4 | Block requests outside recovered coverage before sampling. The guard accepted the 342 covered positions and rejected all 603 gaps in the enclosing prism. Ordinary reads can silently return fill. Calling the guard is necessary. | [Guard](UNION.md) · [Check](check_results.py) |
| 5 | Release independently complete windows while others wait. The primary alone yielded 11 immediately usable windows instead of one blocked batch. | [Partial delivery](BATCH.md) |
| 6 | Schedule shared replacements under a byte limit. At 12 MiB, 17 windows became ready versus 15 in input order. | [All 11 budgets](batch_results.csv) |
| 7 | Serve boxes in memory across partial sources with a 64-block cache. Verified block loads fell from 619 to 429 with 287,807,595 matching values. | [Reader](STREAM.md) |
| 8 | Load only trilinear neighbors touched by surface samples. The same cache needed 268 loads versus 429 for enclosing boxes. All 32,924,784 rounded samples matched the reference. | [Surface replay](STREAM.md) |
| 9 | Export self-contained crops with their global origins. Separate delivery payload fell from 1,298,137,088 to 428,834,816 bytes with zero voxel differences. | [Crops](CROP.md) |
| 10 | Reorient output chunks for sagittal access with a reversible axis transform. The 32 sections intersected 441 chunks instead of 3,234. All 1,374,537 pixels matched. | [Axis layout](CROP.md) |

These are measured improvements to inputs and access patterns. They establish neither increased letter recognition nor speedups for every workload. The last eight use the same public PHerc0211 segment. Timing, block footprints, and actual storage-device traffic are different quantities. No upstream change to Villa is required.

## Try it locally

Use a trusted workstation and Python 3.10 or later. The core repair, union, batch and evidence checks need only the standard library. The in-memory reader and crop exporter use NumPy. Install NumPy and SciPy in a separate Python environment to run the full synthetic suite. Replays using Villa have additional dependencies in their respective guides.

```sh
python -I -B check_results.py
python -I -B overlap/replay.py
python -B -m unittest discover -v
```

The first command checks reported totals and all 945 coverage decisions. The second runs a tiny offline reconstruction with the original overlap geometry. The suite passed 57 tests on Linux. On Windows 54 passed and three link or special-file tests were skipped. The scan experiments are separate from these tests. See [measurements on the public data](overlap/README.md) and [usage with verified inventories](#recover-one-region).

The [MIT license](LICENSE) covers the original software and documentation. The scan-derived comparison retains its [source credit and terms](demo/README.md#interpretation-and-data-credit). No CT arrays, private search outputs or model weights are distributed. Dayron Flores developed this package with OpenAI Codex assistance.

## Recover one region

Use `roi_repair.py` when two or more local caches each hold part of the same volume. It builds a new Zarr array using only blocks whose bytes match an independently recorded SHA-256 inventory. A single cache also works. The program uses Python 3.10+ and its standard library. It makes no network requests and leaves the input directories unchanged.

**The result covers one region only.** Its shape and indices match the original array so existing global coordinates still work. Outside the requested box and margin, ordinary Zarr readers can return fill values for data that was never copied. Never substitute this directory for the whole volume.

The [three-scan replay](demo/README.md) shows the central CT slices in Villa before and after two controlled cache faults per scan. All 50,331,648 voxel values in the rebuilt regions matched the source.

## 1. Pin a trusted reference

Use a separate, verified local snapshot of the same array revision. Each array path points directly at a Zarr v2 level, such as a directory named `0` that contains `.zarray`. Coordinates are integer voxels in Z, Y, X order at that level. The start is included and the stop is excluded.

```sh
python -I -B roi_repair.py inventory reference/0 region.json --start 128 256 384 --stop 256 384 512 --margin 8
```

In this example, provide a volume large enough for the requested box. The command includes each chunk that intersects the box expanded by eight voxels on every side, clipped to the volume. Supply three values such as `--margin 4 8 8` for different margins by axis.

Save the printed SHA-256 separately from the JSON. It covers the original array header, box, margin and per-key states or hashes. The CLI writes canonical JSON, so the file's SHA-256 matches the printed value. The digest checks whether the inventory changed. Trust in the original values comes from the independently verified reference. Inventories made from a damaged cache can certify damaged data.

Choose the evidence for missing keys carefully.

- By default each key missing from the reference is **unknown**. This blocks reconstruction even when a cache contains bytes at that key.
- Use `--absent 1/2/3` for an exact key independently confirmed absent in the source region, repeating the option as needed. The key must be within the expanded grid and missing from the reference. Use dots for a dot-separated array.
- Use `--complete` only if you have already verified that the reference contains every stored object from the source in this region. This treats every missing key as source fill. A partial mirror cannot establish that fact.

The [Zarr v2 specification](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#chunks) assigns the declared fill value to an absent chunk. A null fill leaves its contents undefined. Such a missing key remains unknown under either option. A stored all-zero block still needs an exact hash match.

## 2. Rebuild from local copies

Replace `PINNED_SHA256` with the saved 64-character digest. Use a new destination whose parent already exists. The input copies are searched in order. The first is the primary cache.

```sh
python -I -B roi_repair.py repair region.json rebuilt cache-a/0 cache-b/0 --sha256 PINNED_SHA256
```

The JSON report goes to standard output. Save it with the inventory outside the source trees. For each key, `source` is the zero-based copy index or null. The `attempts` list records missing files, bad sizes or hashes, and the first verified match. A known source absence stays sparse even if a stale cache contains that key.

| Exit | Result |
|---|---|
| 0 | All required blocks verified or confirmed as source fill. The new array is ready at `rebuilt`. |
| 3 | At least one key is unknown, missing from every copy, or corrupt with no verified replacement. No destination is created. |
| 2 | Invalid input, incompatible metadata, digest mismatch, existing destination or file error. Read the error on standard error. |

`present` counts primary-cache matches. `recovered` counts blocks supplied by later copies. `bytes_copied` and `bytes_recovered` count chunk bytes in the completed output, excluding metadata. Both are zero when the operation is blocked. The tool creates each staged file exclusively and reads it back before publishing the directory. This adds local reads and does not guarantee persistence after power loss.

## 3. Use the region in Villa

Pass the output directory to a reader that accepts a standalone Zarr array. Keep the same source-level coordinates and restrict every sample to the verified region, including interpolation neighbors and all depth offsets. For a renderer expecting level-0 XYZ positions, use a level-0 array and convert the box axes accordingly. If your application needs a pyramid, registration metadata or a wider footprint, use the original source or prepare an appropriate larger inventory before rendering.

## Scope and checks

- Supported arrays are three-dimensional, uncompressed, unfiltered Zarr v2, C-order `|u1`, with slash or dot keys. Edge chunks use the full encoded chunk size. The output contains the original `.zarray` and verified chunks. It omits group metadata, attributes and other levels.
- Copies may contain just the chunk tree. When present, each copy's `.zarray` must be byte-identical to the reference. Keep all inputs local and stationary. Use plain paths without parent traversal, symbolic links or reparse points, and a single writer in a trusted working directory. Allow space for the staged array.
- This operation recovers bytes already present in local copies. It cannot infer missing measurements, certify physical coverage, establish registration or diagnose a source pyramid.

Run the synthetic tests from this directory.

```sh
python -B -m unittest -v test_roi_repair
```

The tests cover sparse fill, unknown and corrupt keys, partial copies, asymmetric margins, boundary chunks, inventory tampering, destination safety, links, special files, failed readback and CLI behavior. All 18 passed on Ubuntu. On Windows 15 passed and three were skipped because the account could not create symbolic links and named pipes were unavailable through the tested API. These are controlled software checks. Evaluate rendering separately on the intended data.
