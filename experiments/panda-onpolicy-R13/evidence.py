"""Shared blue-block metrics for admission and paired rollout scoring."""
import sys
import numpy as np
from protocol import B,read
sys.path.insert(0,str(B/"dp20-red-6iUIzN"))
from audit import stream

def rows(folder):
    return [read(p) for p in sorted((folder/"decisions").glob("decision-*.json"))
            if not p.name.endswith("-request.json")]

def blue(folder, start, end, teacher=False, decision_steps=()):
    scene=read(folder/"decisions/session.json")["layout"]
    half=scene["configuration"]["cube_half_size_m"]
    table=scene["configuration"]["table_surface_z_m"]
    count=best=0
    first=last=None
    start_frame=None
    closest=None
    boundaries={}
    first_ready=None
    for frame in stream(folder,start,end):
        m=np.asarray(frame["poses"][0]); v=np.asarray(frame["velocities"][0])
        xy=float(np.linalg.norm(m[:2,3]-scene["stack_xy"])*1000)
        gap=float((m[2,3]-abs(m[2,:3])@half-table)*1000)
        if start_frame is None:
            assert frame["step"]==start
            start_frame=dict(step=start,states=frame["states"],xy_mm=xy,gap_mm=gap)
        if frame["states"][0]=="HELD" and xy<=25:
            closest=gap if closest is None else min(closest,gap)
            if first_ready is None and -1<=gap<=.3:first_ready=frame["step"]
        if frame["step"] in decision_steps:
            boundaries[frame["step"]]=dict(gap_mm=gap,xy_mm=xy,state=frame["states"][0])
        free=frame["states"][0]=="FREE" and (not teacher or frame["states"][1:]==["HELD","HELD"])
        if free and xy<25 and abs(gap)<1 and np.linalg.norm(v[:3])<.005 and np.linalg.norm(v[3:])<.1:
            count=count+1 if last==frame["step"]-1 else 1
            best=max(best,count)
            if count==100 and first is None:first=frame["step"]
        else:count=0
        last=frame["step"]
    assert last==end
    return dict(start=start_frame,minimum_held_gap_in_zone_mm=closest,first_geometry_ready_step=first_ready,
                stable_steps=best,first_100_step=first,boundaries=boundaries)

def releases(records):
    return [r["index"] for r in records if r["returned_accepted"] and
            any(x.get("arm")=="arm_0" and x["op"]=="begin_release" for x in r["payload"].get("requests",[]))]
