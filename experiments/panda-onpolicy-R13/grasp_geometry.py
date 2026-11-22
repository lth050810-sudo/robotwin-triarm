"""Reconstruct jaw asymmetry at the issued R8 close request from saved physics."""
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from protocol import A,B,J,read
from evidence import rows,stream
sys.path.insert(0,str(B/"panda-penetration-R12"))
from geometry import hand_fk


def opening_pair(config,pads,half,side,arm,frame):
    embodiment=config[f"{side}_embodiment_config"]
    root=Path(config[f"{side}_robot_file"])
    fk=hand_fk(dict(config,left_robot_file=str(root),left_embodiment_config=embodiment))
    q=np.array(frame["arm_feedback"][arm]["qpos"])
    wrist=fk(q[:7])
    cube=np.asarray(frame["poses"][arm])
    robot=ET.parse(root/embodiment["urdf_path"])
    contacts=[]
    for j,pad in enumerate(pads):
        joint=robot.find(f"joint[@name='panda_finger_joint{j+1}']")
        assert joint.find("parent").get("link")=="panda_hand"
        origin=joint.find("origin")
        axes=Rotation.from_euler("xyz",np.fromstring(origin.get("rpy"),sep=" ")).as_matrix()
        axis=np.fromstring(joint.find("axis").get("xyz"),sep=" ")
        triangles=np.asarray(pad["triangles"])
        weights=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
        local=np.average(triangles.mean(1),axis=0,weights=weights)
        r=wrist[:3,:3]@axes
        point=wrist[:3,3]+wrist[:3,:3]@np.fromstring(origin.get("xyz"),sep=" ")+r@(q[7+j]*axis+local)
        normal=r@pad["reaction"];normal/=np.linalg.norm(normal)
        towards=cube[:3,3]-point
        if normal@towards<0:normal=-normal
        coefficient=-normal@(r@axis)
        assert coefficient>=.95
        gap=normal@towards-np.abs(normal@cube[:3,:3])@half
        assert gap>0
        contacts.append(float(q[7+j]-gap/coefficient))
    return dict(contact_openings_mm=(np.array(contacts)*1000).tolist(),
                difference_mm=float(np.ptp(contacts)*1000))


if __name__=="__main__":
    profile=read(A/"src/env_cfg/stack_blocks_triarm_contact.json")
    result={}
    for case in read(J/"layouts.json")["cases"]:
        seed=case["episode_seed"]
        variants=[]
        for variant in ("R10","R13"):
            folder=J/f"{variant}-{seed}/retest"
            row=rows(folder)[15]
            assert [x["op"] for x in row["payload"]["requests"]]==["begin_close"]*3
            step=row["observation_step"];frame=next(stream(folder,step,step))
            cfg=read(folder/"binding.json")["configuration"]
            half=case["layout"]["configuration"]["cube_half_size_m"]
            arms=[opening_pair(cfg,profile["pads"][i],half,side,i,frame)
                  for i,side in enumerate(("left","right","third"))]
            within=all(arm["difference_mm"]<=1 for arm in arms)
            assert within==row["returned_accepted"],(seed,arms)
            variants.append(dict(event=15,step=step,accepted=row["returned_accepted"],arms=arms))
        assert variants[0]==variants[1]
        result[seed]=variants[0]
    (J/"grasp-geometry.json").write_text(json.dumps(result,indent=2))
