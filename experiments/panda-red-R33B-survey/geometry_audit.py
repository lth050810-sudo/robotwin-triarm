"""Measure rendered cube surfaces from public RGB-D. Colour is used for the audit only."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R32 = ROOT / "panda-members-R32"
sys.path.insert(0, str(ROOT / "panda-depth-pilot-R30"))
from measure import CAMS, world

def read(path):
    return json.loads(path.read_text())

SIGNS = np.array(list(itertools.product((-1,1),repeat=3)))
LIMIT_LOW = np.array([-120,-120,-20])
LIMIT_HIGH = np.array([120,120,180])
Z0 = read(ROOT/"panda-depth-pilot-R30/metrics.json")["z_reference_world_mm"]


def visible_surfaces(rgb, depth, goal):
    points = {"red":[], "blue":[]}
    for cam in CAMS:
        im = rgb[cam].astype(float)
        cloud = world(depth,cam) - np.r_[goal*1000,Z0]
        ty, tx = np.gradient(cloud,axis=(0,1))
        normal = np.cross(tx,ty)
        normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-12)
        E = depth[cam+"_E"]
        camera = -1000*np.linalg.solve(E[:,:3],E[:,3]) - np.r_[goal*1000,Z0]
        away = np.sum((camera-cloud)*normal,axis=-1)<0
        normal[away] *= -1
        for name, channel in [("red",0),("blue",2)]:
            mask = (im[:,:,channel]-np.delete(im,channel,axis=2).max(2)>75) & depth[cam+"_valid"]
            # Only interior pixels with local planar neighbours contribute to the cube fit.
            interior = binary_erosion(mask,iterations=1)
            interior &= np.maximum(np.linalg.norm(tx,axis=2),np.linalg.norm(ty,axis=2))<8
            points[name].append((cam,cloud[interior],normal[interior]))
    return points


def cube_fit(views, on_table=False):
    p = np.concatenate([v[1] for v in views])
    n = np.concatenate([v[2] for v in views])
    # The stacks are near-upright and axis-aligned in these teacher windows.
    # Estimate each face direction from interior depth normals; report missing faces.
    axes = []
    present = []
    for i in range(3):
        valid = np.abs(n[:,i])>.92
        present.append(int(valid.sum()))
        if valid.sum()<4:
            axes.append(np.eye(3)[i])
        else:
            v = np.median(n[valid]*np.sign(n[valid,i,None]),axis=0)
            axes.append(v/np.linalg.norm(v))
    u,_,vt=np.linalg.svd(np.stack(axes))
    rot=u@vt
    if on_table:
        # The released blue cube rests on the calibrated plane. Its upper
        # face is frequently occluded by red and has no reliable depth normal.
        yaw=np.arctan2(rot[0,1],rot[0,0])
        rot=np.array([[np.cos(yaw),np.sin(yaw),0],[-np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    local=p@rot.T
    normals=n@rot.T
    center=[]
    face_counts=[]
    for i in range(3):
        valid=np.abs(normals[:,i])>.97
        # Each oriented cube face is 25 mm from its centre.
        estimates=local[valid,i]-25*np.sign(normals[valid,i])
        if len(estimates)>=4:
            c=float(np.median(estimates))
            agreement=np.abs(estimates-c)<1
            if agreement.sum()>=4:
                c=float(np.median(estimates[agreement]))
            face_counts.append(int(agreement.sum()))
        else:
            lo,hi=np.percentile(local[:,i],[.5,99.5])
            c=float((lo+hi)/2)
            face_counts.append(0)
        center.append(c)
    if on_table:
        center[2]=25.
    c=np.array(center)@rot
    corners=c+25*SIGNS@rot
    by_cam={}
    cells=set()
    for cam,pv,_ in views:
        distance=np.abs((pv-c)@rot.T).max(1)-25
        fitted=np.abs(distance)<1
        in_roi=((pv>=LIMIT_LOW)&(pv<=LIMIT_HIGH)).all(1)
        by_cam[cam]=[int(fitted.sum()),int((fitted&in_roi).sum())]
        ij=np.clip(np.floor((pv[fitted&in_roi,:2]+120)/15).astype(int),0,15)
        cells.update((ij[:,0]*16+ij[:,1]).tolist())
    return dict(center=c.tolist(), low=corners.min(0).tolist(), high=corners.max(0).tolist(),
                full_fit_inside=bool(((corners>=LIMIT_LOW)&(corners<=LIMIT_HIGH)).all()),
                faces=face_counts, views=by_cam, occupied_cells=sorted(cells),axes=rot.tolist())


def main():
    reports=[]
    for meta_file in sorted((R32/"cache").glob("full-*.json")):
        meta=read(meta_file)
        folder=R32/meta["folder"]
        d=folder/"decisions"
        focus=[r for r in meta["records"] if r["arm"]==1 and r["phase"] in ("move","begin")]
        indexed={r["event"]:r for r in focus}
        saved={int(p.stem.split("-")[1]) for p in folder.glob("frame-*.npz")}
        states={}
        for i in sorted(saved):
            obs=read(d/f"decision-{i:06}-request.json")["observation"]
            states[i]=list(obs["contact"]["states"].values())
        sequences=[]
        for i in sorted(saved):
            receipt=read(d/f"decision-{i:06}.json")
            if all(j in saved for j in (i-2,i-1)) and states[i]==["FREE","HELD","HELD"] and receipt["payload"]["kind"]=="move" and receipt["returned_accepted"]:
                sequences.append(i)
        plan=sorted({t for i in indexed for t in (i-2,i-1,i)} | set(sequences))
        frame={}
        for i in plan:
            obs=read(d/f"decision-{i:06}-request.json")["observation"]
            with np.load(d/f"decision-{i:06}.npz") as rgb,np.load(folder/f"frame-{i}.npz") as depth:
                views=visible_surfaces(rgb,depth,np.array(obs["goal_xy_m"]))
                fit={name:cube_fit(v,on_table=name=="blue") for name,v in views.items()}
            red,blue=fit["red"],fit["blue"]
            g=red["low"][2]-blue["high"][2]
            xy=np.linalg.norm(np.array(red["center"][:2])-blue["center"][:2])
            frame[i]=dict(gap_mm=g,xy_mm=xy,blocks=fit)
        reports.append(dict(seed=focus[0]["seed"],windows=[(r["event"],r["phase"]) for r in focus],additional_eligible=sequences,frames=frame))
    (HERE/"sensor.json").write_text(json.dumps(reports,indent=2))


if __name__=="__main__":
    main()
