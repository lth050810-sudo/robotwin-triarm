"""Post-fit error localisation, using camera measurements only after the OOF packets are locked."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"panda-red-R33B-survey"))
from geometry_audit import CAMS, cube_fit, visible_surfaces

def read(path):
    return json.loads(path.read_text())

def main():
    measured={}
    for case in read(ROOT/"panda-red-R33B-survey/sensor.json"):
        for event,phase in case["windows"]:
            row=case["frames"][str(event)]
            measured[(f"full-{case['seed']}",event)]=(row["gap_mm"],row["xy_mm"])
    for item in read(HERE/"collection-verification.json")["accepted"]:
        folder=HERE/item["run"]
        verdict=read(folder/"verdict.json")
        for a in verdict["events"]:
            if a["phase"] not in ("move","begin"):
                continue
            i=a["event"]
            ds=folder/"decisions"
            obs=read(ds/f"decision-{i:06}-request.json")["observation"]
            with np.load(ds/f"decision-{i:06}.npz") as rgb,np.load(folder/f"frame-{i}.npz") as depth:
                visible=visible_surfaces(rgb,depth,np.asarray(obs["goal_xy_m"]))
                red=cube_fit(visible["red"])
                blue=cube_fit(visible["blue"],on_table=True)
            measured[verdict["source"],i]=(red["low"][2]-blue["high"][2],
                    float(np.linalg.norm(np.array(red["center"][:2])-blue["center"][:2])))
    details=[]
    table={}
    for group in ("group1","group2"):
        path=HERE/f"{group}-oof.json"
        if not path.exists():
            continue
        data=read(path)
        def audit(subset):
            counts={}
            for r in subset:
                gap,xy=measured[(r["source"],r["event"])]
                band="near_aligned" if abs(gap)<=1 and xy<=10 else "elsewhere"
                c=counts.setdefault(band,{"move_n":0,"early":0,"start_n":0,"miss":0})
                if r["phase"]=="move":
                    c["move_n"]+=1
                    c["early"]+=int(r["pred"][0]==6)
                else:
                    c["start_n"]+=1
                    c["miss"]+=int(r["pred"][0]!=6)
                details.append(dict(group=group,source=r["source"],event=r["event"],phase=r["phase"],
                                    predicted=r["pred"],gap_mm=gap,xy_mm=xy,band=band))
            return counts
        red=[r for r in data if r["arm"]==1 and r["phase"] in ("move","begin")]
        table[group]={k:audit([r for r in red if (r["class"] or "original")==k])
                      for k in ("original","xy","high")}
    (HERE/"error-bands.json").write_text(json.dumps(dict(table=table,details=details),indent=2)+"\n")
    print(json.dumps(table))

if __name__=="__main__":
    main()
