"""One source-confirmed missing chunk, beside a real edge of PHerc0211."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from urllib.request import build_opener, HTTPRedirectHandler
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roi_repair as roi

HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PREFIX = "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0/"
EDGE = "75/30/11"
FILL = "75/30/10"
PIN = "4cf50cb68efe7ed70d5bf71d2ec0af2eb0413e5efc89ea595521cdd895445a21"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def read(url, limit):
    with build_opener(NoRedirect).open(url, timeout=30) as f:
        b = f.read(limit + 1)
        roi._require(len(b) <= limit and f.status == 200, "unexpected response")
        return b


def reproduce(folder, listing, block):
    header = json.loads((HERE / "overlap/regions.json").read_bytes())["header"].encode()
    roi._require(hashlib.sha256(header).hexdigest() ==
                 "c754c949661243c8e60a4b3212d924882908f480c8249d8f9557eb83c84856c4", "wrong header")
    doc = ET.fromstring(listing)
    keys = [x.text for x in doc.findall(".//{*}Key")]
    roi._require(doc.findtext("{*}IsTruncated") == "false" and
                 doc.findtext("{*}Prefix") == PREFIX + "75/30/" and
                 set(keys) == {PREFIX+"75/30/"+str(i) for i in range(11,46)}, "listing changed")
    roi._require(len(block) == 128**3 and hashlib.sha256(block).hexdigest() == PIN, "edge changed")
    for child in ("reference", "stale"):
        dest = folder / child
        (dest / "75/30").mkdir(parents=True)
        (dest / ".zarray").write_bytes(header)
        (dest / EDGE).write_bytes(block)
    (folder / "stale" / FILL).write_bytes(block)
    start, stop = [75*128,30*128,10*128],[76*128,31*128,12*128]
    for known in (False, True):
        inv = roi.build_inventory(folder/"reference", start, stop, absent=[FILL] if known else [])
        out = folder/str(known)
        report = roi.repair(inv, [folder/"stale"], out, expected_sha256=roi.digest(inv))
        if not known:
            roi._require(report["status"]=="blocked" and not out.exists(), "unknown accepted")
        else:
            roi._require(report["status"]=="ok" and not (out/FILL).exists() and
                         (out/EDGE).read_bytes()==block, "wrong sparse output")
    return dict(scan="PHerc0211", confirmed_keys=len(keys), source_fill=FILL, neighbor=EDGE,
                stale_nonzero=len(block)-block.count(0), after_nonzero=0, unknown_blocked=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fetch", action="store_true")
    source.add_argument("--local", nargs=2, type=Path, metavar=("S3_LIST_XML","EDGE_BYTES"))
    args = parser.parse_args()
    if args.fetch:
        listing = read(HOST+"?"+urlencode({"list-type":2,"prefix":PREFIX+"75/30/"}), 2**18)
        block = read(HOST+PREFIX+EDGE, 128**3)
    else:
        listing, block = (x.read_bytes() for x in args.local)
    with tempfile.TemporaryDirectory() as name:
        print(json.dumps(reproduce(Path(name), listing, block)))
