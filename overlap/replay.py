"""Compare separate and shared partial arrays on 32 fixed PHerc0211 footprints."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import roi_union as union

roi = union.roi
PIN = 'adb2b887abfe61854d55264ca0e0b9e9b9ae25e3a9306d8ba772c086909e0994'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def example(root, obj):
    """Same pattern of block overlaps, with tiny reproducible synthetic blocks."""
    paths = [root / str(i) for i in range(3)]
    meta = json.loads(obj['header'])
    meta['chunks'] = [8] * 3
    meta['shape'] = [(n + 15) // 16 for n in meta['shape']]
    obj['header'] = json.dumps(meta, sort_keys=True)
    for path in paths:
        path.mkdir()
        (path / '.zarray').write_bytes(obj['header'].encode())
    for key, source in obj['sources'].items():
        target = paths[source] / key
        target.parent.mkdir(parents=True, exist_ok=True)
        data = hashlib.shake_256(key.encode()).digest(512)
        target.write_bytes(data)
        obj['blocks'][key] = hashlib.sha256(data).hexdigest()
    for box in obj['boxes']:
        box['start'] = [v // 16 for v in box['start']]
        box['stop'] = [(v + 15) // 16 for v in box['stop']]
    return paths


def run(root, copies):
    data = (here / 'regions.json').read_bytes()
    check(hashlib.sha256(data).hexdigest() == PIN, 'unexpected footprint file')
    obj = json.loads(data)
    synthetic = not copies
    if synthetic:
        copies = example(root, obj)
    windows = []
    for box in obj['boxes']:
        keys, _, _ = roi._grid(obj['header'], box['start'], box['stop'], [0]*3)
        inv = dict(format='roi-v1', zarray=obj['header'], start=box['start'],
                   stop=box['stop'], margin=[0]*3, chunks={k: obj['blocks'][k] for k in keys})
        windows.append((inv, roi.digest(inv) if synthetic else box['pin']))
    writes = collections.Counter()
    size = collections.Counter()
    real = roi._write_verified
    mode = 'separate'

    def meter(path, data):
        if path.name.isdigit():
            writes[mode] += 1
            size[mode] += len(data)
        return real(path, data)

    with patch.object(roi, '_write_verified', meter):
        for inv, pin in windows:
            with tempfile.TemporaryDirectory(dir=root) as part:
                result = roi.repair(inv, copies, Path(part) / 'region', expected_sha256=pin)
                check(result['status'] == 'ok', 'missing separate input')
        mode = 'union'
        shared = root / 'shared'
        result = union.repair_union(windows, copies, shared)
        check(result['status'] == 'ok', 'missing union input')
    plan = union.verify(shared, windows)
    for inv, _ in windows:
        union.require_box(plan, inv['start'], inv['stop'])
    check(writes == {'separate': 619, 'union': 342}, 'unexpected write counts')
    check(len(windows) == 32 and len(plan['chunks']) == 342, 'coverage mismatch')
    try:
        index = [63, 25, 19]
        pitch = 8 if synthetic else 128
        low = [v * pitch for v in index]
        union.require_box(plan, low, [a+1 for a in low])
    except ValueError as exc:
        check('outside verified coverage' in str(exc), 'invalid negative control')
    else:
        raise ValueError('uncovered coordinate accepted')
    print(json.dumps(dict(mode='synthetic' if synthetic else 'local PHerc0211',
                          windows=len(windows), writes=writes, data_bytes=size,
                          uncovered_box_rejected=True), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--copy', type=Path, action='append', help='local array root, repeat as needed')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        run(Path(work), args.copy)

