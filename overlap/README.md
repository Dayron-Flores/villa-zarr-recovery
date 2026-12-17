# Recover 32 regions of PHerc0211 with one write per chunk

These 32 windows follow a 4,112 × 471 pixel rectangle of public segment `20261028201525-crop1711-lines123-v9` on scan `20250821151803`. We took 17 samples per pixel at integer offsets −8 through +8 along the surface normal. For each of the 16 × 2 windows we bounded the entire trilinear footprint, including the upper neighbor. The rectangle starts at u=866, v=722. Each column spans 257 pixels. The two rows span 236 and 235 pixels.

**21 windows needed more than one of three existing caches.** These caches held different portions of the scan by design. Their contents were kept intact. We froze the input windows and source hashes before comparing the two reconstruction methods. The first, second and third caches supplied 303, 18 and 21 distinct blocks. Processing one window at a time writes shared blocks repeatedly.

| Measured quantity | Separate arrays | Combined array |
|---|---:|---:|
| Data block writes | 619 | 342 |
| Payload, excluding headers and coverage file | 1,238 MiB | 684 MiB |
| Median local assembly time, four trials | 1.191 s | 0.606 s |
| 8-bit differences against SciPy on a previously assembled reference | 0 | 0 |

The combined output saved 554 MiB of writes (44.75%). The rectangular bounding prism holds 945 block positions. 603 fall outside the requested union. The coverage guard rejected a box in this gap. A raw Zarr reader can still report fill there. Use [the coverage check](../UNION.md) before sampling. The timings are a small local observation with alternating order and warm caches. They include hashing and immediate readback. They exclude inventory preparation, final re-verification, rendering, cleanup and durable synchronization. Performance on other storage will vary.

[Per-window verification](ventanas.csv) · [Payload and coverage totals](resultados.json) · [Local assembly timings](assembly.csv) · [Window bounds and pinned SHA-256 values](regions.json)

## Replay the write counts

Run from the root of the extracted package on Python 3.10 or later. No network connection or scientific dependencies are needed.

```sh
python -I -B overlap/replay.py
```

This replays the measured block layout using 8³ synthetic blocks in place of 128³ CT blocks. It retains the distribution across three caches and checks the physical write counts and the rejected gap. It does not process a scan.

To repeat the byte counts on a local copy of the real scan, supply the directory for level 0 of `PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr`. Repeat the option for multiple partial copies. All 342 listed chunks and the original metadata revision are required. The script creates temporary outputs, verifies the combined output from the original pins and checks all 32 boxes. No source data is deleted.

```sh
python -I -B overlap/replay.py --copy /path/to/level/0
```

The replay measures payload and coverage. The per-window render comparison was a separate run using Villa's vc_reader and SciPy on the same scan. All 32 window hashes matched the earlier per-window output. These tests establish input fidelity and do not assess legibility. The [controlled cache fault experiment](../demo/README.md) covers missing and misplaced blocks separately.

Data credit goes to G. Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. [Data and citation](https://scrollprize.org/data#how-to-cite) · [Public repository](https://github.com/ScrollPrize/open-data). No volumetric scan data is included in this replay.
