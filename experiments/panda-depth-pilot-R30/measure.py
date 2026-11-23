"""Reconstruct metric XYZ using optical-axis depth, pixel centers and CV extrinsics."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

J=Path(__file__).resolve().parent
CAMS=("head_camera","left_camera","right_camera","third_camera")
CASES=("high-0","native-1")
EVENTS=range(41,45)


def read(p):
    return json.loads(p.read_text())


def metric(x):
    x=np.asarray(x)
    if x.size==0:
        return None
    return dict(n=int(x.size),median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(x.max()))


def world(a,cam):
    z=a[cam+"_depth"].astype(float)
    v,u=np.indices(z.shape)
    pixels=np.stack((u+.5,v+.5,np.ones_like(v)),axis=-1)
    camera=(pixels @ np.linalg.inv(a[cam+"_K"].astype(float)).T)*z[...,None]
    E=a[cam+"_E"].astype(float)
    return (camera-1000*E[:,3]) @ np.linalg.inv(E[:,:3]).T


def table_cells(points):
    indices=np.floor((points[:,:2]+120)/5).astype(int)
    buckets={}
    for k,h in zip(indices,points[:,2]):
        buckets.setdefault(tuple(k),[]).append(h)
    return {k:np.median(v) for k,v in buckets.items() if len(v)>=2}


def measure():
    start=J/"high-0-a"
    g=np.array(read(start/"alignment.json")[41]["goal"])*1000
    with np.load(start/"empty-41.npz") as e:
        xyz=world(e,CAMS[0])
        mask=e["head_camera_valid"] & (np.abs(xyz[:,:,:2]-g).max(axis=2)<120)
        assert mask.sum()>100
        z0=float(np.median(xyz[:,:,2][mask]))
    result=dict(z_reference_world_mm=z0,calibration_pixels=int(mask.sum()),runs={},depth_repeat={})
    for case in CASES:
        for rep in ("a","b"):
            folder=J/f"{case}-{rep}"
            source=J.parent/"panda-takeover-R26"/case/"retest/decisions"
            old_id=read(source/"session.json")["episode_generation"]
            new_id=read(folder/"decisions/session.json")["episode_generation"]
            assert old_id!=new_id
            errors=[]
            audit=[]
            for i in range(45):
                file=f"decision-{i:06}.json"
                new=read(folder/"decisions"/file)
                original=read(source/file)
                assert new["request"]["episode_generation"]==new_id
                canonical=json.loads(json.dumps(new).replace(new_id,old_id))
                request=canonical["request"]==original["request"] and canonical["payload"]==original["payload"]
                fields=("accepted","executed_steps","reason","detail","policy_contact","safety_abort","sim_step","sim_time")
                feedback=canonical["feedback"] or {}
                receipt=bool(feedback) and all(feedback.get(k)==original["feedback"].get(k) for k in fields)
                tag=f"decision-{i:06}-request.json"
                obs=read(folder/"decisions"/tag)["observation"]
                orig=read(source/tag)["observation"]
                npz=f"decision-{i:06}.npz"
                with np.load(folder/"decisions"/npz) as newarr,np.load(source/npz) as oldarr:
                    diffs={k:float(np.max(np.abs(newarr[k].astype(float)-oldarr[k]))) for k in oldarr.files}
                pre=not any(diffs.values()) and obs==orig
                end=(new["end_step"],new["end_time"])==(original["end_step"],original["end_time"])
                audit.append(dict(event=i,step=obs["sim_step"],original_step=orig["sim_step"],pre_equal=pre,
                                  max_diff=diffs,public_equal=obs==orig,goal=obs["goal_xy_m"],request_equal=request,
                                  receipt_equal=receipt,end_equal=end,executed_steps=feedback.get("executed_steps"),
                                  accepted=feedback.get("accepted"),reason=feedback.get("reason"),detail=feedback.get("detail")))
                if not (pre and request and receipt and end):errors.append(i)
            frames={}
            for i in EVENTS:
                goal=np.array(audit[i]["goal"])*1000
                center=np.r_[goal,z0]
                with np.load(folder/f"frame-{i}.npz") as a,np.load(folder/f"empty-{i}.npz") as e:
                    views={}; cells={}; full_cells={}; cloud={}
                    for cam in CAMS:
                        d=world(a,cam)-center
                        empty=world(e,cam)-center
                        valid=a[cam+"_valid"]
                        roi=(np.abs(d[:,:,:2]).max(2)<=120)&(d[:,:,2]>=-20)&(d[:,:,2]<=180)&valid
                        cloud[cam]=d[roi].astype(np.float32)
                        in_cal=e[cam+"_valid"] & (np.abs(empty[:,:,:2]).max(2)<=120)
                        # Identify an unobstructed patch with an empty-table witness. Never used as a model feature.
                        ring=np.abs(d[:,:,:2]).max(2)>=80
                        witnessed=roi & in_cal & (np.abs(a[cam+"_depth"]-e[cam+"_depth"])<=.05)
                        full_cells[cam]=table_cells(d[witnessed])
                        visible=witnessed & ring
                        pts=d[visible]; cells[cam]=table_cells(pts)
                        views[cam]=dict(roi_points=int(roi.sum()),visible_table_z_error=metric(np.abs(pts[:,2])),
                                        empty_table_z_error=metric(np.abs(empty[:,:,2][in_cal])))
                    np.savez_compressed(folder/f"xyz-{i}.npz",**cloud)
                    overlaps={}; full_overlaps={}
                    for c1,c2 in itertools.combinations(CAMS,2):
                        c=cells[c1];s=cells[c2]
                        overlaps[c1+"+"+c2]=metric([abs(c[k]-s[k]) for k in c.keys()&s.keys()])
                        a1,a2=full_cells[c1],full_cells[c2]
                        full_overlaps[c1+"+"+c2]=metric([abs(a1[k]-a2[k]) for k in a1.keys()&a2.keys()])
                    frames[i]=dict(views=views,overlaps=overlaps,full_roi_overlaps=full_overlaps)
            result["runs"][folder.name]=dict(alignment_errors=errors,frames=frames,audit=audit)
        for i in EVENTS:
            with np.load(J/(case+"-a")/f"frame-{i}.npz") as a,np.load(J/(case+"-b")/f"frame-{i}.npz") as b:
                rates={}
                for cam in CAMS:
                    v=a[cam+"_valid"];w=b[cam+"_valid"]
                    delta=np.abs(a[cam+"_depth"]-b[cam+"_depth"])
                    rates[cam]=dict(mask_mismatches=int((v!=w).sum()),depth_abs_mm=metric(delta[v&w]),
                                    depth_array_equal=np.array_equal(a[cam+"_depth"],b[cam+"_depth"]),
                                    calibration_equal=all(np.array_equal(a[cam+s],b[cam+s]) for s in ("_E","_K")))
                result["depth_repeat"][case+f"-{i}"]=rates
    (J/"metrics.json").write_text(json.dumps(result,indent=2,default=lambda x:x.item())+"\n")
    names=["metrics.json","clean-baseline.json"]
    for c in CASES:
        for rep in ("a","b"):
            folder=J/(c+"-"+rep)
            names.extend([str(p.relative_to(J)) for p in [folder/"alignment.json",*sorted(folder.glob("*.npz"))]])
    (J/"sensor.sha256").write_text("".join(hashlib.sha256((J/p).read_bytes()).hexdigest()+"  "+p+"\n" for p in names))


if __name__=="__main__":
    measure()
