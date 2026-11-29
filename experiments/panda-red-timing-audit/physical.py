"""Post-hoc only. Search original teacher archives for observation-identical measured frames."""
from collections import Counter, defaultdict
import gzip

import numpy as np
from audit import ROOT, R, M, read, save, public


def equal_observation(a,b):
    with np.load(a) as x, np.load(b) as y:
        return set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x)


def main():
    rows=read(ROOT/"windows.json")
    cases={c["seed"]:c for c in read(M/"inventory.json") if c["name"].startswith("full-")}
    folders={read(p)["source"]:p.parent for p in R.glob("red-*/verdict.json") if read(p)["passed"]}
    families=defaultdict(Counter)
    results=[]
    for seed,case in cases.items():
        source=M.parent/case["folder"]
        old=defaultdict(list)
        for p in (source/"decisions").glob("decision-??????.json"):
            old[read(p)["observation_step"]].append(p)
        folders[case["name"]]=M/read(M/"cache"/(case["name"]+".json"))["folder"]
        physical=None
        for r in (r for r in rows if r["seed"]==seed and r["early"]):
            folder=folders[r["source"]]
            obs=folder/"decisions"/f"decision-{r['event']:06}.npz"
            step=r["step"]
            exact=next((p for p in old[step] if equal_observation(obs,p.with_suffix(".npz"))),None)
            truth=r["gt"]
            if exact:
                if physical is None:
                    with gzip.open(source/"physical_trace.json.gz","rt") as f:
                        import json
                        physical={d["step"]:d for d in json.load(f)}
                pose=np.array(physical[step]["poses"])
                radius=np.abs(pose[:,2,:3])@np.array([.025]*3)
                gap=float((pose[1,2,3]-radius[1]-pose[0,2,3]-radius[0])*1000)
                xy=float(np.linalg.norm(pose[1,:2,3]-pose[0,:2,3])*1000)
                if truth:
                    assert np.isclose(gap,truth["gap_mm"],atol=1e-6,rtol=0)
                truth=dict(source="aligned_teacher_trace",gap_mm=gap,xy_mm=xy)
            sensor_inside=-1<=r["estimated_gap"]<=.3 and r["estimated_xy"]<=41.60533906
            evidence="unknown"
            if truth:
                evidence="measured_outside" if (not -1<=truth["gap_mm"]<=.3 or
                     (truth["xy_mm"] is not None and truth["xy_mm"]>41.60533906)) else "measured_in_gap"
            families[r["family"]][evidence]+=1
            families[r["family"]]["sensor_in" if sensor_inside else "sensor_out"]+=1
            results.append(dict(source=r["source"],event=r["event"],step=step,teacher_archive_candidates=len(old[step]),
                                teacher_archive_equal=bool(exact),truth=truth,evidence=evidence,
                                sensor_gap_mm=r["estimated_gap"],sensor_xy_mm=r["estimated_xy"],sensor_inside=sensor_inside))
    assert len(results)==49
    save("physical.json",dict(families=families,windows=results))
    print(dict(families),sum(r["teacher_archive_equal"] for r in results))


if __name__=="__main__":
    main()
