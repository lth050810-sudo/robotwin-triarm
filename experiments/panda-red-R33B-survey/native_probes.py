"""Non-training, archive-only colour sightlines and conservative metric crop checks."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import label
from geometry_audit import HERE,ROOT,CAMS,Z0,SIGNS,read

def wrist(ee):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_quat(ee[[4,5,6,3]]).as_matrix()
    t[:3,3]=ee[:3]
    return t

def extrinsic(depth,cam):
    t=np.eye(4)
    t[:3]=depth[cam+"_E"]
    return t

def colour_hits(image,channel,intr,E,center,axes):
    # Ray versus the inferred 50 mm oriented box. Counts native RGB pixels;
    # raw depth values of these specific pixels are not recoverable from the grid.
    y,x=np.indices(image.shape[:2])
    dirs=(np.stack([x+.5,y+.5,np.ones_like(x)],axis=-1)@np.linalg.inv(intr).T)@E[:3,:3]
    origin=-E[:3,:3].T@E[:3,3]*1000
    origin=(origin-center)@axes.T
    dirs=dirs@axes.T
    with np.errstate(divide="ignore",invalid="ignore"):
        a=(-25-origin)/dirs
        b=(25-origin)/dirs
    intersects=np.maximum(0,np.minimum(a,b).max(2))<=np.maximum(a,b).min(2)
    rgb=image.astype(float)
    mask=intersects & (rgb[:,:,channel]-np.delete(rgb,channel,axis=2).max(2)>75)
    cc,n=label(mask)
    return dict(pixels=int(mask.sum()),largest_component=int(np.bincount(cc.ravel())[1:].max()) if n else 0)

def main():
    run=ROOT/"panda-public-R33A-TF/combined-2026112202"
    d=run/"retest/decisions"
    summary=read(HERE/"summary.json")["closed_loop_sensors"]
    archived=read(ROOT/"panda-public-R33A-TF/closed-loop.json")["2026112202"]["summary"]["decisions"]
    old={r["event"]:r for r in archived}
    origin=np.r_[np.array(read(d/"decision-000061-request.json")["observation"]["goal_xy_m"])*1000,Z0]
    output={}
    for anchor in (60,61):
        s=summary[str(anchor)]
        assert s["match_rgb_state"] and s["max_grid_delta"]<2e-5
        with np.load(HERE/"sensor-replay"/f"frame-{anchor}.npz") as depth,np.load(d/f"decision-{anchor:06}.npz") as rgb:
            calib={cam:(depth[cam+"_K"],extrinsic(depth,cam)) for cam in (CAMS[0],CAMS[2])}
            hand=wrist(rgb["ee"][1])
        red=s["blocks"]["red"]
        blue=s["blocks"]["blue"]
        C=np.eye(4); C[:3,:3]=np.array(red["axes"]).T; C[:3,3]=(origin+red["center"])/1000
        hand_to_cube=np.linalg.solve(hand,C)
        wrist_to_camera=calib[CAMS[2]][1]@hand
        for i in (60,61,62,69):
            with np.load(d/f"decision-{i:06}.npz") as rgb:
                current=wrist(rgb["ee"][1])
                r=current@hand_to_cube
                center=r[:3,3]*1000
                verts=center-origin+25*SIGNS@r[:3,:3].T
                b=np.array(blue["center"])+origin
                cams={}
                for cam,(K,E) in calib.items():
                    if cam==CAMS[2]:
                        E=wrist_to_camera@np.linalg.inv(current)
                    cams[cam]={"red":colour_hits(rgb[cam],0,K,E,center,r[:3,:3].T),
                               "blue":colour_hits(rgb[cam],2,K,E,b,np.array(blue["axes"]))}
                geo=old[i]
                entry=dict(red_low=verts.min(0).tolist(),red_high=verts.max(0).tolist(),
                           red_xy_mm=float(np.linalg.norm((center-b)[:2])),red_gap_mm=float(verts[:,2].min()-50),
                           archive_gap=geo["gaps_mm"][1],archive_xy=geo["errors_xy_mm"][1],
                           views=cams,conservative_xy_max=geo["errors_xy_mm"][0]+geo["errors_xy_mm"][1]+25*np.sqrt(3),
                           conservative_z_max=50.1+geo["gaps_mm"][1]+50*np.sqrt(3))
                output[f"{anchor}->{i}"]=entry
    (HERE/"native.json").write_text(json.dumps(output,indent=2))

if __name__=="__main__":
    main()
