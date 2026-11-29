"""Reconcile the survey against the frozen manifest, source counts and receipts."""
import hashlib
from pathlib import Path
import numpy as np
from geometry_audit import ROOT, HERE, R32, read

def main():
    frozen=ROOT/"panda-public-R33A-TF"
    for line in (frozen/"artifacts.sha256").read_text().splitlines():
        digest,path=line.split(maxsplit=1)
        assert hashlib.sha256((frozen/path.strip()).read_bytes()).hexdigest()==digest
    inputs=read(HERE/"member.json")
    assert all(inputs[str(i)]["features"]==inputs["52"]["features"] for i in (53,75,76))
    assert all(inputs[str(i)]["scores"]["winner"]==7 for i in (52,53,75,76))
    assert inputs["54"]["features"][8:]==inputs["52"]["features"][8:]
    assert inputs["54"]["scores"]["winner"]==inputs["52"]["only_change_to_move_qpos"]["winner"]==6
    summary=read(HERE/"summary.json")
    stats=summary["training"]
    assert [stats["move"]["n"],stats["begin"]["n"]]==[21,7]
    assert stats["all_complete_accepted_in_red_state"]==dict(blue_pool_move=28,full_move=28,red_begin=7)
    measured=[]
    for layout in read(HERE/"sensor.json"):
        folder=read(R32/"cache"/f"full-{layout['seed']}.json")["folder"]
        for i,phase in layout["windows"]:
            fit=layout["frames"][str(i)]
            assert all(fit["blocks"]["red"]["faces"]) and len(fit["blocks"]["red"]["occupied_cells"])>0
            assert all(fit["blocks"][k]["views"][cam][1]>=10 for k in ("red","blue") for cam in ("head_camera","right_camera"))
            before=read(R32/folder/"decisions"/f"decision-{i:06}-request.json")["observation"]["previous_result"]
            # Compare a pre-existing public scalar only after measurement. It never enters the estimator.
            reason=before.get("reason")
            if before["executed_steps"]==0 and isinstance(reason,dict) and "gap_m" in reason:
                measured.append(abs(1000*reason["gap_m"]-fit["gap_mm"]))
    assert len(measured)==6 and max(measured)<.022
    print("Teacher: 21 moves, 7 starts; six independent receipt checks, max difference %.4f mm"%max(measured))
    for event,check in summary["closed_loop_sensors"].items():
        print(event,check["match_rgb_state"],check["match_grid"],check["max_grid_delta"])
        assert check["match_rgb_state"] and check["max_grid_delta"]<2e-5
    assert set(summary["closed_loop_sensors"])=={"60","61"}
    for key,p in read(HERE/"native.json").items():
        if key.split("->")[1] in ("62","69"):
            assert abs(p["red_gap_mm"]-p["archive_gap"])<.1 and abs(p["red_xy_mm"]-p["archive_xy"])<.1
            assert p["conservative_xy_max"]<120 and p["conservative_z_max"]<180
            assert all(mask["largest_component"]>100 for cam in p["views"].values() for mask in cam.values())
    print("Frozen files verified; four extra-member cases reproduced.")

if __name__=="__main__":
    main()
