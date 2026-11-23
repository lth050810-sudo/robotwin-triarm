"""Camera-only metric inputs at the current public decision; no new render or physics step."""
import sys
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/"panda-rgbd-R30BC"))
from geometry import CAMS,grid,world

TABLE_Z_MM=739.9494857431204

def clean(obs):
    fb=obs.get("previous_result")
    if not fb or fb.get("reason") is None:
        return obs
    reason=fb["reason"]
    return dict(obs,previous_result=dict(fb,reason={"code":reason.get("code") if isinstance(reason,dict) else "request_rejected"}))

def project(arr,goal):
    center=np.r_[np.asarray(goal)*1000,TABLE_Z_MM]
    clouds=[]
    for cam in CAMS:
        xyz=world(arr,cam)-center
        valid=arr[cam+"_valid"] & (np.abs(xyz[:,:,:2]).max(2)<=120) & (xyz[:,:,2]>=-20) & (xyz[:,:,2]<=180)
        clouds.append(xyz[valid].astype(np.float32))
    return grid(np.concatenate(clouds))

def capture(cams,obs,path):
    devices=[cams.static_camera_list[cams.head_camera_id],cams.left_camera,cams.right_camera,cams.third_camera]
    arr={}
    for name,c in zip(CAMS,devices):
        pos=c.get_picture("Position")
        z=(-1000*pos[:,:,2]).astype("float32")
        arr[name+"_depth"]=z
        arr[name+"_valid"]=(pos[:,:,3]<1)&np.isfinite(z)&(z>0)
        arr[name+"_K"]=c.get_intrinsic_matrix()
        arr[name+"_E"]=c.get_extrinsic_matrix()
        rgb=(c.get_picture("Color")*255).clip(0,255).astype(np.uint8)[:,:,:3]
        assert np.array_equal(rgb,obs["images"][name])
    np.save(path,project(arr,obs["goal_xy_m"]),allow_pickle=False)
