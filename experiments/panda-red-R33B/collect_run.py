"""Replay an admitted public prefix, then collect one sensor-guided corrective demonstration."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

J = Path(__file__).resolve().parent
B = J.parent
R32 = B / "panda-members-R32"
sys.path.insert(0, str(R32))
spec = importlib.util.spec_from_file_location("r32_replay", R32/"collect.py")
r32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r32)
pilot = r32.pilot
read, save = pilot.read, pilot.save


def stamp_sensor(task, obs, out, i):
    path = out/f"frame-{i}.npz"
    pilot.snapshot(task, obs, path)
    # Calibration / blank scene is a render at identical poses with no physics.
    pilot.empty_table(task, out/f"empty-{i}.npz")
    assert obs["sim_step"] == task._sim_step
    save(out/f"sensor-{i}.json", dict(event=i, sim_step=obs["sim_step"],
         sim_time=obs["sim_time"], rgb=f"decisions/decision-{i:06}.npz",
         depth=path.name, empty=f"empty-{i}.npz"))


def run(task, seed, category, attempt, verdict, out):
    case, = [c for c in read(R32/"inventory.json") if c["name"] == f"full-{seed}"]
    meta = read(R32/"cache"/(case["name"]+".json"))
    source = R32/meta["folder"]/"decisions"
    b = next(r["event"] for r in meta["records"] if r["arm"] == 1 and r["phase"]=="begin")
    def row(i):
        return read(source/f"decision-{i:06}.json")
    def pub(i):
        return read(source/f"decision-{i:06}-request.json")["observation"]
    end = b
    while end and (row(end-1)["payload"].get("action_type") != "qpos" or
                   pub(end-1)["contact"]["release_adjustment"] or not row(end-1)["returned_accepted"]):
        end -= 1
    branch = end-3
    cfg = read(B/case["folder"]/"binding.json")["configuration"]
    cfg["save_path"] = str(out/"unused")
    task.setup_demo(**cfg)
    src_session = read(source/"session.json")
    assert task.layout_metadata == src_session["layout"]
    session = pilot.DecisionSession(task, out/"decisions", instruction=src_session["instruction"],
        label_source="scripted_teacher", provenance={"admitted_prefix":meta["folder"], "branch":branch})
    guard = pilot.RecordedPhysics(task)
    verdict.update(layout=case["layout"], prefix=meta["folder"], branch=branch)
    i=0
    while i<branch:
        obs = session.observe()
        if i >= branch-3:
            stamp_sensor(task,obs,out,session.index)
        recorded = row(i)
        p, _ = r32.bind_measured_targets(recorded["payload"],source,i,obs)
        guard.step(session,p)
        new = session.rows[-1]
        fb = new["feedback"]
        if not fb or fb["safety_abort"]:
            raise ValueError(f"Prefix stopped at {i}: {(fb or {}).get('reason')}")
        if new["returned_accepted"] != recorded["returned_accepted"]:
            blue_begin=p.get("requests")==[dict(arm="arm_0",object="block_0",op="begin_release",support="table")]
            if not blue_begin:
                raise ValueError(f"Prefix changed at {i}: {fb.get('reason')}")
            admitted_begin=next(r["event"] for r in meta["records"] if r["arm"]==0 and r["phase"]=="begin")
            if new["returned_accepted"] and i<admitted_begin:
                # The native sensor-consistent release was ready one attempt earlier.
                verdict.setdefault("prefix_adaptations",[]).append([i,session.index,"blue_ready_early"])
                i=admitted_begin
            else:
                if not recorded["returned_accepted"]:
                    raise ValueError("Unexpected blue release transition")
                from collect_teacher import repair_blue
                repair_blue(session,guard,p,row(admitted_begin-1)["payload"])
                verdict.setdefault("prefix_adaptations",[]).append([i,session.index,"blue_adjusted"])
        i+=1
    verdict["branch"]=session.index
    print("prefix complete", seed, category, branch, flush=True)
    from collect_teacher import correct, verify
    correct(session, guard, task, out, verdict, row, branch, end, b, stamp_sensor)
    verify(task, session, verdict, out)
    verdict["passed"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("category",choices=["xy","height"])
    parser.add_argument("attempt",type=int)
    args = parser.parse_args()
    source = f"red-{args.seed}-{args.category}"
    out = J/f"{source}-a{args.attempt}"
    try:
        out.mkdir()
    except FileExistsError:
        print("Existing attempt is already owned", out, flush=True)
        sys.exit(0)
    verdict = dict(source=source,seed=args.seed,category=args.category,attempt=args.attempt,
        passed=False,events=[],goals={},**{"class":"xy" if args.category=="xy" else "high"})
    task = pilot.stack_blocks_triarm()
    try:
        run(task,args.seed,args.category,args.attempt,verdict,out)
    except BaseException:
        verdict["error"] = traceback.format_exc()
        print(verdict["error"],flush=True)
    finally:
        save(out/"verdict.json",verdict)
        task.close_env(clear_cache=True)


