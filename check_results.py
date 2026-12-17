"""Fast checks against committed evidence. No dependencies or network."""
import csv
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from batch_replay import pinned, batch
check = batch.roi._require


def table(path):
    with (HERE/path).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def total(rows, field):
    return sum(int(r[field]) for r in rows)


def main():
    demo = table("demo/results.csv")
    check(len(demo)==3 and total(demo,"voxel_errors_before")==12526493 and
          total(demo,"voxel_errors_after")==0, "recovery counts")
    sparse = json.loads((HERE / "sparse_results.json").read_bytes())
    check(sparse["unknown_blocked"] and sparse["stale_nonzero"]==81920 and
          sparse["after_nonzero"]==0,"sparse results")
    obj,windows=pinned()
    plan=batch.union.coverage(windows)
    check(len(windows)==32 and len(plan["chunks"])==342 and plan["references"]==619,
          "unexpected layout")
    # Check every position in the prism against the independent source key list.
    lo=[min(w["start"][i] for w,_ in windows) for i in range(3)]
    hi=[max(w["stop"][i] for w,_ in windows) for i in range(3)]
    keys=batch.roi._grid(plan["zarray"],lo,hi,[0]*3)[0]
    accepted=set()
    for k in keys:
        v=[int(x)*128 for x in k.split("/")]
        try:
            batch.union.require_box(plan,v,[x+1 for x in v])
        except ValueError as err:
            check("outside verified coverage" in str(err),"bad geometry")
        else:
            accepted.add(k)
    check(len(keys)==945 and accepted==set(obj["blocks"]), "coverage disagreement")
    print("Coverage guard:", len(accepted),"accepted,",len(keys)-len(accepted),"rejected")
    trials=table("batch_results.csv")
    check(len(trials)==11 and all(int(t["scheduled"])+int(t["deferred"])==32 and
          int(t["replacement_bytes"])<=int(t["budget_bytes"]) for t in trials),"caps")
    check([int(t["scheduled"]) for t in trials]==[11,12,13,14,15,16,17,17,18,19,20],"batch")
    stream=table("stream_results.csv")
    check([int(s["loads"]) for s in stream]==[619,429,212,268]
          and total(stream,"different_u8")==0,"read counts")
    vals=table("overlap/ventanas.csv")
    check(total(vals,"samples")==int(stream[-1]["samples"])==32924784
          and total(vals,"different_u8")==0,"samples")
    crops=table("crop_results.csv")
    check(len(crops)==32 and total(crops,"voxels")==287807595 and
          total(crops,"crop_errors")==total(crops,"oriented_errors")==0,"crop fidelity")
    check([total(crops,k) for k in ("source_bytes","crop_bytes","native_plane_blocks",
          "x_first_plane_blocks","x_first_plane_pixels")]==[1298137088,428834816,3234,441,1374537],"exports")
    print("Evidence totals agree. Run the scan replays to verify original data.")

if __name__=="__main__":
    main()
