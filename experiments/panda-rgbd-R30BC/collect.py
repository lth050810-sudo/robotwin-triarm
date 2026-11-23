"""Replay one predeclared training pair from reset; store actual same-draw sensor windows."""
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

J = Path(__file__).resolve().parent
B = J.parent
sys.path.insert(0, str(B / "panda-depth-pilot-R30"))
import pilot

def geometry(frame, layout):
    p = np.asarray(frame["poses"][0])
    conf = layout["configuration"]
    return dict(gap_mm=float(1000*(p[2,3] - abs(p[2,:3]) @ conf["cube_half_size_m"] - conf["table_surface_z_m"])),
                xy_mm=float(1000*np.linalg.norm(p[:2,3]-layout["stack_xy"])), states=list(frame["states"]))

def ready(g):
    return g["xy_mm"] < 25 and -1 <= g["gap_mm"] <= .3

def acquire(task, out, pair, result):
    folder = B / pair["folder"]
    d = folder / "decisions"
    move, release = pair["events"]
    source = pilot.read(d/"session.json")
    config = pilot.read(folder/"binding.json")["configuration"]
    config["save_path"] = str(out/"unused")
    os.chdir(pilot.SRC)
    task.setup_demo(**config)
    layout = task.layout_metadata
    assert layout == source["layout"] and layout["layout_id"] == pair["layout"]
    session = pilot.DecisionSession(task,out/"decisions",instruction=source["instruction"],
                                    label_source="interface_probe",provenance={"source":pair["name"]})
    guard = pilot.RecordedPhysics(task)
    geom = {}
    streak = 0
    last = None
    evidence = []
    for i in range(len(list(d.glob("decision-*-request.json")))):
        result["last_event"] = i
        obs = session.observe()
        if move-2 <= i <= release:
            step = task._sim_step
            path = out/f"frame-{i}.npz"
            pilot.snapshot(task,obs,path)
            with np.load(path) as z:
                sensor = dict(z)
            sensor.update({cam+"_rgb":obs["images"][cam] for cam in pilot.CAMS})
            np.savez_compressed(path,**sensor)
            pilot.empty_table(task,out/f"empty-{i}.npz")
            assert task._sim_step == step == obs["sim_step"]
        row = pilot.read(d/f"decision-{i:06}.json")
        payload = row["payload"]
        if i in pair["events"]:
            f = task.factory_trace[-1]
            assert f["step"] == obs["sim_step"]
            geom[str(i)] = geometry(f,layout)
        n = len(task.factory_trace)
        guard.step(session,payload)
        new = session.rows[-1]
        fb = new["feedback"]
        if fb is None or fb.get("safety_abort"):
            result.update(reason="missing_feedback" if fb is None else "safety_abort", feedback=fb)
            break
        accepted = new["returned_accepted"]
        releases = [a for a in payload.get("requests",[]) if a["op"]=="begin_release" and a["arm"]=="arm_0"]
        if accepted and releases and i != release:
            result["reason"] = "earlier_accepted_release"
            break
        if i == move:
            assert payload["kind"] == "move" and set(a["arm"] for a in payload["holding"]) == {"arm_0","arm_1","arm_2"}
            if not accepted or fb["executed_steps"] <= 0:
                result.update(reason="descent_rejected", feedback=fb)
                break
        if i == release:
            assert len(releases)==len(payload["requests"])==1 and releases[0]["support"]=="table"
            a,b = [geom[str(t)] for t in pair["events"]]
            if not (accepted and fb["executed_steps"]>0 and a["states"]==b["states"]==["HELD"]*3 and not ready(a) and ready(b) and a["gap_mm"]>b["gap_mm"]):
                result.update(reason="release_or_geometry",feedback=fb)
                break
        if i >= release:
            for f in task.factory_trace[n:]:
                g = geometry(f,layout)
                v = np.asarray(f["velocities"][0])
                stable = g["states"]==["FREE","HELD","HELD"] and abs(g["gap_mm"])<1 and g["xy_mm"]<25 and np.linalg.norm(v[:3])<.005 and np.linalg.norm(v[3:])<.1
                streak = (streak+1 if last==f["step"]-1 else 1) if stable else 0
                last = f["step"]
                evidence.append(dict(step=last,**g,velocity=v.tolist(),stable=bool(stable)))
                if streak>=100:
                    result.update(passed=True,reason="stable_100",stable_end=last)
                    break
            if result["passed"]:
                break
    result["geometry"] = geom
    result["layout_seed"] = layout["layout_seed"]
    with gzip.open(out/"stable-evidence.json.gz","wt") as stream:
        json.dump(evidence,stream)

def main():
    idx,attempt = map(int,sys.argv[1:])
    pair = pilot.read(B/"panda-adjacent-R28/pairs.json")["admitted"][idx]
    out = J/f"pair-{idx:02}-a{attempt}"
    try:
        out.mkdir()
    except FileExistsError:
        # A staggered launcher can reach the same attempt as the GPU queue.
        # Only the owner of the newly created directory may start physics.
        for _ in range(240):
            if (out/"verdict.json").is_file():
                return
            time.sleep(15)
        raise TimeoutError(f"Existing attempt has no terminal verdict: {out}")
    result = dict(idx=idx,attempt=attempt,source=pair["name"],layout=pair["layout"],events=pair["events"],
                  move_kind=pair["move_kind"],passed=False,reason="insufficient_stability")
    task = pilot.stack_blocks_triarm()
    try:
        acquire(task,out,pair,result)
    except Exception as error:
        result.update(reason="exception",detail=repr(error),executor=getattr(task,"last_action_result",None))
        raise
    finally:
        pilot.save(out/"verdict.json",result)
        task.close_env(clear_cache=True)

if __name__=="__main__":
    main()
