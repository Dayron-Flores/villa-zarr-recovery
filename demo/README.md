# Recovering a damaged local CT region in Villa

Villa read **all 50,331,648 voxels exactly** after six faulty blocks were replaced from a second local copy. Before recovery, 12,526,493 voxel values differed from the original scans. We introduced the faults deliberately in disposable caches. The public source files were intact.

![Source, simulated damage and rebuilt XY sections of three papyri](comparison.png)

| Scan | Different voxels before | Different voxels after | Different pixels in the illustrated XY slice before | After |
|---|---:|---:|---:|---:|
| PHerc0211 | 4,171,465 | 0 | 32,587 | 0 |
| PHerc0846A | 4,176,663 | 0 | 32,629 | 0 |
| PHerc0846B | 4,178,365 | 0 | 32,639 | 0 |
| **Total** | **12,526,493** | **0** | **97,855** | **0** |

[Results and array hashes](results.csv) · [Pinned inputs](inputs.json) · [Replay script](replay.py) · [Recovery tool](../README.md)

## What changed

For each 9.362 µm level-0 volume, we chose the 2 × 2 × 2 block grid centered on the block boundary nearest the volume midpoint in each axis. Each block contains 128³ unsigned bytes. This gives a 256³ region with no added margin. The figure shows the central axial slice of the original volume within each region, with a common intensity range and no smoothing.

1. We recorded SHA-256 values for the eight public blocks and the original array header before constructing two test copies. The reference stays separate from both recovery inputs.
2. In the primary copy we omitted the upper-left block on the displayed slice and placed a duplicate of the upper-right block at the lower right. This second fault preserves the file size. The backup held only the two correct replacements.
3. Villa's offline `ZarrReader.read_region` returned zero fill for the missing block and incorrect but plausible data for the misplaced one. In all three runs the repair tool blocked output when given only the primary copy.
4. With both copies, the tool reused six blocks per region and recovered two. The script verified the 27 output files against their source SHA-256 values, then compared each entire region through Villa. A second offline run reproduced the same CSV byte for byte.

**Backup payload fell from a calculated 48 MiB for a full recopy to 12 MiB for the six replacements.** That saves 36 MiB, or 75%, of the bytes needed from a backup for this fault pattern. Reconstruction still reads the primary cache, including the misplaced blocks, and writes all 48 MiB of chunk payload to new directories. The comparison excludes metadata, inventory generation, test setup and validation. It measures neither runtime nor a reduction in total disk traffic.

## Reproduce locally

We used Linux, Python 3.14.10, NumPy 2.4.6, Matplotlib 3.11.0 and the native Python reader from [Villa 62b2fde](https://github.com/ScrollPrize/villa/tree/62b2fde3dd2e3f73c70c51be7a9d943bd8565173/vc_reader). Use the interpreter in an environment with these packages installed. From the directory containing this README, choose a local cache and a fresh output folder.

```sh
python -I -B replay.py public-cache first-run --fetch
python -I -B replay.py public-cache offline-run
cmp results.csv offline-run/results.csv
```

Only the optional `--fetch` step accesses the [public S3 bucket](https://github.com/ScrollPrize/open-data). An empty cache requires 50,332,365 bytes of object payload, including three headers. A 49 MiB cap applies per run. Existing objects are checked and never overwritten. For an entirely offline run, first supply the [listed objects](inputs.json) at `public-cache/<sample>/<key>`, including each `.zarray`. The output contains a new CSV and chart. The two test caches and rebuilt array are temporary.

## Interpretation and data credit

These are three fixed regions with controlled local damage. The result establishes fidelity to known source bytes. It does not estimate an error rate for real caches or demonstrate improvement in letter recognition. A trusted inventory and a valid replacement for every damaged block are required.

CT data by G. Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. See the [dataset citation and license](https://scrollprize.org/data#how-to-cite). The figure uses cropped central slices with simulated damage in the middle column under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original scan arrays are excluded. The code and documentation were prepared with OpenAI Codex assistance.
