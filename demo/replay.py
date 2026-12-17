"""Reproduce the three-region recovery experiment on pinned public CT data."""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vc_reader.reader import ZarrReader

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("roi_repair", HERE.parent / "roi_repair.py")
roi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(roi)
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CHUNK = 128
BYTES = CHUNK ** 3


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def obtain(cache, cases, fetch):
    total = 0
    opener = build_opener(ProxyHandler({}), NoRedirect())
    for sample, case in cases.items():
        check(re.fullmatch(r"PHerc[0-9]+[AB]?", sample), "bad sample")
        check(re.fullmatch(sample + r"/volumes/\d{14}-9\.362um-1\.2m-113keV-masked\.zarr/0/",
                           case["path"]), "unexpected volume path")
        for key, pin in case["sha256"].items():
            check(key == ".zarray" or re.fullmatch(r"\d+/\d+/\d+", key), "bad key")
            file = roi._local(cache / sample / key)
            if fetch and not file.exists():
                limit = 2048 if key == ".zarray" else BYTES
                check(total + limit <= 49 * 1024**2, "transfer cap reached")
                with opener.open(S3 + case["path"] + key, timeout=60) as response:
                    check(response.status == 200 and int(response.headers["Content-Length"]) <= limit,
                          "unexpected object size")
                    data = response.read(limit + 1)
                total += len(data)
                check(len(data) <= limit and sha(data) == pin, "source bytes changed")
                file.parent.mkdir(parents=True, exist_ok=True)
                roi._write_verified(file, data)
            check(file.is_file() and sha(roi._read_file(file)) == pin, "missing or changed " + sample + "/" + key)
    print("New source bytes transferred:", total)


def key_at(origin, offset):
    return "/".join(str(a+b) for a, b in zip(origin, offset))


def cube(folder, start):
    reader = ZarrReader.open(folder, offline=True, cache_writes=False)
    return reader.read_region(start, (256, 256, 256))


def run_case(sample, case, ref, tmp):
    origin = case["origin"]
    start = [k * CHUNK for k in origin]
    stop = [k + 256 for k in start]
    z = case["slice"] - start[0]
    plane = z // CHUNK
    missing = key_at(origin, (plane, 0, 0))
    wrong = key_at(origin, (plane, 1, 1))
    substitute = key_at(origin, (plane, 0, 1))
    keys = [key_at(origin, o) for o in itertools.product(range(2), repeat=3)]
    check(set(keys + [".zarray"]) == set(case["sha256"]), "grid differs from source pins")

    # Pin the official source before creating either damaged replica.
    inv = roi.build_inventory(ref, start, stop)
    pin = roi.digest(inv)
    check(all(inv["chunks"][k] == case["sha256"][k] for k in keys), "bad inventory")
    primary, spare, dest = [tmp / name for name in ("primary", "spare", "rebuilt")]
    for folder in (primary, spare):
        folder.mkdir()
        shutil.copyfile(ref / ".zarray", folder / ".zarray")
    for k in keys:
        if k != missing:
            (primary / k).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ref / (substitute if k == wrong else k), primary / k)
        if k in (missing, wrong):
            (spare / k).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ref / k, spare / k)

    baseline = cube(ref, start)
    damaged = cube(primary, start)
    check(not damaged[z, :128, :128].any(), "expected zero fill")
    check(np.array_equal(damaged[z, 128:, 128:], baseline[z, :128, 128:]), "wrong-block control")
    failed = roi.repair(inv, [primary], tmp / "blocked", expected_sha256=pin)
    check(failed["status"] == "blocked" and failed["counts"]["missing"] == 1 and
          failed["counts"]["corrupt"] == 1 and not (tmp / "blocked").exists(), "unexpected publication")
    result = roi.repair(inv, [primary, spare], dest, expected_sha256=pin)
    check(result["status"] == "ok" and result["counts"]["present"] == 6 and
          result["counts"]["recovered"] == 2, "unexpected recovery")
    check(all(sha((dest / k).read_bytes()) == val for k, val in case["sha256"].items()),
          "reconstructed objects differ from pinned source")
    recovered = cube(dest, start)
    check(np.array_equal(baseline, recovered), "Villa replay mismatch")
    full, spare_bytes = result["bytes_copied"], result["bytes_recovered"]
    check(full == 8 * BYTES and spare_bytes == 2 * BYTES, "byte accounting mismatch")
    row = dict(sample=sample, start_zyx=" ".join(map(str, start)), z_global=case["slice"],
               missing_key=missing, wrong_key=wrong, copied_from_key=substitute,
               voxels=baseline.size, voxel_errors_before=int(np.count_nonzero(damaged != baseline)),
               voxel_errors_after=int(np.count_nonzero(recovered != baseline)),
               xy_errors_before=int(np.count_nonzero(damaged[z] != baseline[z])),
               xy_errors_after=int(np.count_nonzero(recovered[z] != baseline[z])),
               full_backup_bytes=full, selective_backup_bytes=spare_bytes,
               backup_bytes_avoided=full-spare_bytes, output_chunk_bytes=full,
               inventory_sha256=pin, original_cube_sha256=sha(baseline.tobytes()),
               damaged_cube_sha256=sha(damaged.tobytes()), repaired_cube_sha256=sha(recovered.tobytes()))
    return row, [a[z].copy() for a in (baseline, damaged, recovered)]


def figure(rows, slices, file):
    dark, muted, green = "#152e39", "#435965", "#086953"
    fig = plt.figure(figsize=(12, 10.6), facecolor="#f9faf7")
    def label(x, y, text, size, color=dark, weight="normal", **style):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight, **style)
    label(.04, .949, "Recovery of missing and misplaced CT blocks", 21, weight="bold")
    label(.04, .915, "Central XY section of each scan   /   256 × 256 pixels   /   9.362 µm per voxel   /   fixed grayscale 0–255", 11, muted)
    xs = [.17, .395, .62]
    for col, title in enumerate(("Source", "Damaged copy", "Rebuilt copy")):
        label(xs[col]+.106, .864, title, 13, weight="bold", ha="center")
    label(.86, .864, "XY errors", 12, weight="bold")
    for i, (row, images) in enumerate(zip(rows, slices)):
        y = .603 - i * .253
        label(.04, y+.131, row["sample"], 12, weight="bold")
        label(.04, y+.108, "z = " + f"{row['z_global']:,}", 10, muted)
        for x, image in zip(xs, images):
            ax = fig.add_axes((x, y, .212, .24))
            ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_axis_off()
        label(.86, y+.145, f"{row['xy_errors_before']:,}", 16, weight="bold")
        label(.86, y+.121, "before", 10, muted)
        label(.86, y+.085, str(row["xy_errors_after"]), 16, green, "bold")
        label(.86, y+.062, "after", 10, green)
    label(.04, .062, "In the simulated failure, the top-left block is missing and the bottom-right block repeats its upper neighbor.", 10, muted)
    label(.04, .035, "CT data by G. Angelotti et al., Vesuvius Challenge – CT Scans of Herculaneum Papyri (CC BY-NC 4.0).  Central crops shown.", 9, muted)
    fig.savefig(file, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="directory for the pinned public objects")
    p.add_argument("output", type=Path, help="new directory for the CSV and figure")
    p.add_argument("--fetch", action="store_true", help="retrieve missing pinned inputs from public S3")
    args = p.parse_args()
    cases = json.loads(roi._read_file(HERE / "inputs.json"))
    cache = roi._local(args.cache)
    if args.fetch:
        cache.mkdir(parents=True, exist_ok=True)
    output = roi._new(args.output, [roi._source(cache)])
    obtain(cache, cases, args.fetch)
    rows, slices = [], []
    for sample, case in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            row, panels = run_case(sample, case, cache / sample, Path(tmp).resolve())
        rows.append(row)
        slices.append(panels)
        print(sample, row["voxel_errors_before"], "voxel differences before,", row["voxel_errors_after"], "after")
    output.mkdir()
    with (output / "results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (output / "comparison.png").open("xb") as stream:
        figure(rows, slices, stream)


if __name__ == "__main__":
    main()
