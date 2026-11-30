"""Offline corner-motion/drive decomposition; outputs never enter a controller."""
import argparse, gzip, itertools, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def main():
    p=argparse.ArgumentParser();p.add_argument('attempt',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    x=json.load(gzip.open(a.attempt/'physical_trace.json.gz','rt'))
    rows=[r for r in x if 4858<=r['step']<=4869]
    corners=np.array(list(itertools.product([-.025,.025],repeat=3)))
    old,new=rows[-2:];ta=np.array(old['poses'][0]);tb=np.array(new['poses'][0])
    za=(corners@ta[:3,:3].T+ta[:3,3])[:,2];zb=(corners@tb[:3,:3].T+tb[:3,3])[:,2];idx=int(zb.argmin())
    result=dict(previous_step=old['step'],failure_step=new['step'],lowest_corner_index=idx,previous_lowest_corner_index=int(za.argmin()),
        center_translation_um=((tb[:3,3]-ta[:3,3])*1e6).tolist(),
        rotation_contribution_z_um=float((corners[idx]@(tb[:3,:3]-ta[:3,:3]).T)[2]*1e6),
        minimum_rotation_envelope_delta_um=float(((corners@tb[:3,:3].T)[:,2].min()-(corners@ta[:3,:3].T)[:,2].min())*1e6),
        lowest_corner_delta_z_um=float((zb.min()-za.min())*1e6),
        rotation_increment_rad=Rotation.from_matrix(tb[:3,:3]@ta[:3,:3].T).as_rotvec().tolist(),
        previous_gap_um=float((za.min()-.74)*1e6),current_gap_um=float((zb.min()-.74)*1e6),
        final_velocity_m_s=new['velocities'][0][:3],trace=[])
    # Lowest-corner identity changes: comparing a single corner's rotation is
    # insufficient to explain the change of the minimum over all eight corners.
    assert abs(result['center_translation_um'][2]+result['minimum_rotation_envelope_delta_um']-result['lowest_corner_delta_z_um'])<1e-7
    for r in rows:
        t=np.array(r['poses'][0]);s=r['samples'][0];tr=r['arm_feedback'][0]['tracking'];anchor=np.array(s['anchor_matrix'])
        result['trace'].append(dict(step=r['step'],center_m=t[:3,3].tolist(),anchor_m=anchor[:3,3].tolist(),
            bottom_gap_um=float(((corners@t[:3,:3].T+t[:3,3])[:,2].min()-.74)*1e6),
            qpos=tr['measured'],drive=tr['target'],target_error_rad=tr['target_minus_measured'],support=s['support_sample']))
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='trace'},indent=2))

if __name__=='__main__':main()
