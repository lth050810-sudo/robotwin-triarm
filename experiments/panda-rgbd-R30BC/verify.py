"""Recount paired predictions, physical streaks, fold membership, copies of RGB, and exact input hashes."""
import gzip
import hashlib
from pathlib import Path
import json
from collections import Counter
import numpy as np

J=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def main():
    data=read(J/"dataset.json")
    ledger=read(J/"ledger.json")
    results=read(J/"results.json")
    planned=read(J.parent/"panda-adjacent-R28/pairs.json")["admitted"]
    assert len(ledger)==len(planned)==28
    verdicts={d["idx"]:d for d in data}
    hashes={}
    duplicates={}
    for idx,(p,attempts) in enumerate(zip(planned,ledger)):
        assert [a["attempt"] for a in attempts]==list(range(1,len(attempts)+1)) and len(attempts)<=3
        assert [r["idx"] for r in attempts]==[idx]*len(attempts)
        assert sum(bool(r["passed"]) for r in attempts)==int(idx in verdicts)
        if idx not in verdicts:
            continue
        item=verdicts[idx]
        d=J/item["folder"]
        assert attempts[-1]["passed"] and item["layout"]==p["layout"]
        with gzip.open(d/"stable-evidence.json.gz","rt") as stream:
            evidence=json.load(stream)[-100:]
        assert len(evidence)==100 and [r["step"] for r in evidence]==list(range(item["stable_end"]-99,item["stable_end"]+1))
        for r in evidence:
            assert r["states"]==["FREE","HELD","HELD"] and abs(r["gap_mm"])<1 and r["xy_mm"]<25
            assert np.linalg.norm(r["velocity"][:3])<.005 and np.linalg.norm(r["velocity"][3:])<.1
        mv,rel=item["events"]
        assert mv+1==rel
        a,b=[read(d/"decisions"/f"decision-{t:06}.json") for t in (mv,rel)]
        assert a["end_step"]==b["observation_step"] and all(row["returned_accepted"] and row["feedback"]["executed_steps"]>0 for row in (a,b))
        assert b["payload"]["requests"]==[dict(arm="arm_0",object="block_0",support="table",op="begin_release")]
        digest=hashlib.sha256()
        for t in range(mv-2,rel+1):
            frame=d/f"frame-{t}.npz"
            with np.load(frame) as f:
                for cam in ("head_camera","left_camera","right_camera","third_camera"):
                    for s in ("rgb","depth","valid","K","E"):
                        arr=f[cam+"_"+s]
                        digest.update(arr.tobytes())
                    assert f[cam+"_depth"].dtype==np.float32 and f[cam+"_valid"].dtype==bool
            for file in (frame,d/f"empty-{t}.npz"):
                hashes[str(file.relative_to(J))]=sha(file)
        duplicates.setdefault(digest.hexdigest(),[]).append(idx)
    folds=results["folds"]
    assert len(folds)==7
    for group,rows in results["per_pair"].items():
        assert Counter(r["idx"] for r in rows)==Counter(verdicts.keys())
        for r in rows:
            item=verdicts[r["idx"]]
            a,b=r["decisions"]
            assert [r["early"],r["move"],r["release"],r["pair"]]==[a[0]==6,a==[item["move_kind"],7],b==[6,1],a==[item["move_kind"],7] and b==[6,1]]
            assert r["near"]==(item["start"]["gap_mm"]<=1)
        for layout,fold in folds.items():
            sub=[r for r in rows if r["layout"]==layout]
            for metric in ("early","move","release","pair"):
                assert sum(r[metric] for r in sub)==fold["metrics"][group][metric]
                assert sum(r[metric] for r in rows)==results["totals"][group][metric]
                assert sum(r[metric] for r in rows if r["near"])==results["near"][group][metric]
            for source,target in fold["shuffle_map"] or []:
                assert source!=target and data[source//2]["layout"]==data[target//2]["layout"]!=layout
    if results["N"]:
        assert results["N"]==len(data)
    (J/"sensors.sha256").write_text("".join(f"{h}  {k}\n" for k,h in hashes.items()))
    print(json.dumps(dict(pairs=len(data),attempts=sum(map(len,ledger)),physical_streaks_checked=len(data),
                         sensor_files=len(hashes),duplicate_sensor_windows=[v for v in duplicates.values() if len(v)>1],
                         metrics_verified=True,holdout_ids=sorted(folds)),indent=2))

if __name__=="__main__":
    main()
