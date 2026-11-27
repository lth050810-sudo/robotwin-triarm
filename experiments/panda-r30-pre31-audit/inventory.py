"""Inventory fresh accepted episodes and older public action tails. Read precomputed XY only in the distribution audit."""
import json
from pathlib import Path
import numpy as np

J=Path(__file__).resolve().parent
B=J.parent
C=B/"panda-rgbd-R30BC"
cams=("head_camera","left_camera","right_camera","third_camera")
def read(p):
    return json.loads(p.read_text())

def decision(d,t):
    return read(d/"decisions"/f"decision-{t:06}.json")

def examine(d,t):
    stem=d/"decisions"/f"decision-{t:06}"
    r=decision(d,t)
    obs=read(stem.with_name(stem.name+"-request.json"))["observation"]
    f=r["feedback"]
    depth=[]
    public=[]
    for i in range(t-2,t+1):
        path=d/f"frame-{i}.npz"
        if path.exists():
            with np.load(path) as z:
                if all(cam+s in z for cam in cams for s in ("_depth","_valid","_K","_E","_rgb")):depth.append(i)
        dec=d/"decisions"/f"decision-{i:06}"
        with np.load(dec.with_suffix(".npz")) as z:
            if all(k in z for k in (*cams,"state","ee","control_target")) and dec.with_name(dec.name+"-request.json").exists():
                public.append(i)
    payload=r["payload"]
    return dict(event=t,requests=payload.get("requests",[]),kind=payload["kind"],
                ticks=payload.get("duration_steps"),before=obs["contact"]["pending"],after=f["policy_contact"]["pending"],
                public_time=obs["sim_time"],states=obs["contact"]["states"],accepted=f["accepted"],steps=f["executed_steps"],
                previous_result=bool(obs["previous_result"]),rgb_and_state_frames=public,rgbd_frames=depth)

def main():
    meta=read(C/"dataset.json")
    original=read(B/"panda-adjacent-R28/pairs.json")["admitted"]
    ledger=[]
    for p in meta:
        d=C/p["folder"];beg=p["events"][1]
        verdict=read(d/"verdict.json")
        assert verdict["passed"] and json.loads((d/"decisions/session.json").read_text())["layout"]["layout_id"]==p["layout"]
        events=[examine(d,t) for t in range(beg,verdict["last_event"]+1)]
        assert not (d/"decisions"/f"decision-{verdict['last_event']+1:06}.json").exists()
        old=B/original[p["idx"]]["folder"]
        assert original[p["idx"]]["name"]==p["source"]
        older=[]
        for t in range(beg+1,len(list((old/"decisions").glob("decision-*-request.json")))):
            z=examine(old,t)
            older.append(z)
            if z["accepted"] and z["after"] is None:
                break
        remaining=[examine(old,t) for t in range(older[-1]["event"]+1,len(list((old/"decisions").glob("decision-*-request.json"))))]
        ledger.append(dict(idx=p["idx"],layout=p["seed"],source=p["source"],events=events,
                           stable_end=verdict["stable_end"],old_tail=older,old_after_clear=remaining))
    # Scalar distribution is read from previously admitted audit labels, never exposed to the probe.
    gaps=np.array([p["arrival"]["xy_mm"] for p in meta])
    d_scores=read(B/"panda-rgbd-R30D"/"results.json")
    event=next(v for v in d_scores["2026112201"]["R30"]["decisions"] if v["event"]==40)
    actual=event["xy_mm"]
    stat=dict(n=len(gaps),quantiles_mm=dict(zip(["min","p25","median","p75","p90","p95","max"],np.percentile(gaps,[0,25,50,75,90,95,100]).tolist())),
              e40_mm=actual,greater_or_equal=int((gaps>=actual).sum()),above_max_by_mm=actual-float(gaps.max()),
              move_examples_at_or_above_e40=sum(p["start"]["xy_mm"]>=actual for p in meta),
              individual=[dict(idx=p["idx"],seed=p["seed"],xy_mm=float(v)) for p,v in zip(meta,gaps)])
    (J/"inventory.json").write_text(json.dumps(dict(xy=stat,episodes=ledger),indent=2)+"\n")

if __name__=="__main__":main()
