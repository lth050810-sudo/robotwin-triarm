"""Create a flat review table. Mismatched pre-action states cannot qualify as repeat pairs."""
import csv
import json
from pathlib import Path

J=Path(__file__).resolve().parent
m=json.loads((J/"metrics.json").read_text())
table=[]
for case in ("high-0","native-1"):
    for event in range(41,45):
        key=f"{case}-{event}"
        a,b=[m["runs"][f"{case}-{r}"] for r in ("a","b")]
        ra,rb=[run["audit"][event] for run in (a,b)]
        qualified=all(run["audit"][event]["pre_equal"] and not any(i<event for i in run["alignment_errors"])
                      for run in (a,b))
        for cam,repeat in m["depth_repeat"][key].items():
            table.append(dict(case=case,event=event,camera=cam,aligned_before_action=qualified,
                              original_step=ra["original_step"],step_a=ra["step"],step_b=rb["step"],
                              accepted_a=ra["accepted"],accepted_b=rb["accepted"],
                              executed_a=ra["executed_steps"],executed_b=rb["executed_steps"],
                              p95_depth_difference_mm=repeat["depth_abs_mm"]["p95"],
                              max_depth_difference_mm=repeat["depth_abs_mm"]["maximum"],
                              mask_mismatches=repeat["mask_mismatches"],same_k_e=repeat["calibration_equal"],
                              same_depth=repeat["depth_array_equal"],
                              roi_points_a=a["frames"][str(event)]["views"][cam]["roi_points"]))
assert sum(r["aligned_before_action"] for r in table)==28
assert all(r["same_depth"] and r["same_k_e"] and not r["mask_mismatches"] for r in table if r["aligned_before_action"])
assert all(m["runs"]["high-0-"+r]["alignment_errors"]==[] for r in "ab")
assert all(m["runs"]["native-1-"+r]["alignment_errors"]==[43,44] for r in "ab")
with (J/"frame-comparison.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=table[0])
    writer.writeheader()
    writer.writerows(table)
