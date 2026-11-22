"""Aggregate the offline comparison with one vote per collected teacher clip."""
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent
j=json.loads((root/"head-comparison.json").read_text())
summary={}
for name,which in (("original",0),("R10_corrections",1),("R13_takeovers",2),("all",None)):
    episodes=[e for e in j["teachers"] if which is None or e["group"]==which]
    results={}
    for key in ("first_attempt","first_accepted","preceding_move"):
        ts=[e["events"][key] for e in episodes]
        results[key]=dict(n=len(ts),release_predictions=sum(t["score"]["choice"]=="begin_release" for t in ts),
                          positive=sum(t["positive_label"] for t in ts),
                          median_gap_mm=statistics.median(t["geometry"]["gap_mm"] for t in ts),
                          median_margin=statistics.median(t["score"]["release_minus_move"] for t in ts))
    ts=[e["events"]["first_accepted"] for e in episodes]
    results["window_pattern_count"]=sum(
        [v["op"] for v in t["history"][-3:]]==["move_ee","move_qpos","move_qpos"] and
        [r["steps"] for r in t["history"][-2:]]==[50,50] for t in ts)
    results["swaps"]={}
    for direction in ("policy_to_teacher","teacher_to_policy"):
        results["swaps"][direction]={}
        for group in ts[0][direction]:
            values=[t[direction][group] for t in ts]
            results["swaps"][direction][group]=dict(release=sum(label=="begin_release" for _,label in values),
                median_margin=statistics.median(v for v,_ in values))
    summary[name]=results
(root/"head-summary.json").write_text(json.dumps(summary,indent=2))
