"""Read-only closing geometry reconstruction from recorded measured state.

No physics steps, model calls, online rules, or source changes.
"""
import json,sys,xml.etree.ElementTree as ET,importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from audit_results import E,RUNS,read,rows,stream

def matrix(xyz,quat=None,rpy=None):
    m=np.eye(4);m[:3,3]=xyz
    if quat is not None:m[:3,:3]=Rotation.from_quat(np.asarray(quat)[[1,2,3,0]]).as_matrix()
    if rpy is not None:m[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix()
    return m

def fk(q,base,urdf):
    links={'panda_link0':base};axes={}
    names=[f'panda_joint{i}' for i in range(1,8)]+['panda_finger_joint1','panda_finger_joint2']
    values=dict(zip(names,q))
    for j in urdf.findall('joint'):
        origin=j.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
        anchor=links[j.find('parent').get('link')]@matrix(xyz,rpy=rpy);motion=np.eye(4)
        if j.get('type')!='fixed':
            axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');value=values[j.get('name')]
            axes[j.get('name')]=anchor[:3,:3]@axis
            if j.get('type')=='prismatic':motion[:3,3]=axis*value
            else:motion[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix()
        links[j.find('child').get('link')]=anchor@motion
    return links,axes

def diagnose(name):
    run=RUNS/name;rs=rows(run/'retest');index=next(d['index'] for d in rs if d['payload'].get('requests',[{}])[0].get('op')=='begin_close')
    step=rs[index]['observation_step']
    for frame in stream(run/'retest/physical_trace.json.gz'):
        if frame['step']==step:break
    assert frame['step']==step
    src=E/'runtime-src';asset=src/'assets/embodiments/franka-panda'
    urdf=ET.parse(asset/'panda.urdf').getroot();config=yaml.safe_load((src/'env_cfg/task_config/stack_blocks_triarm_teacher.yml').read_text())
    robot=yaml.safe_load((asset/'config.yml').read_text());profile=read(src/'env_cfg/stack_blocks_triarm_contact.json')
    spec=importlib.util.spec_from_file_location('frozen_closing_curve',src/'envs/task_support/stack_blocks_triarm/closing_curve.py')
    curve=importlib.util.module_from_spec(spec);spec.loader.exec_module(curve)
    with np.load(run/'retest/decisions'/f'decision-{index:06}.npz') as data:ees=data['ee']
    half=np.asarray(read(run/'retest/decisions/session.json')['layout']['configuration']['cube_half_size_m'])
    findings=[]
    for arm in range(3):
        q=frame['arm_feedback'][arm]['qpos'];base=config['robots'][arm]['base_pose']
        links,axes=fk(q,matrix(base[:3],quat=base[3:]),urdf);hand=links['panda_hand']
        # FK yields the hand LINK frame. Robot._trans_endpose starts at the
        # SAPIEN fixed-JOINT frame and applies global_trans_matrix to correct it.
        # Do not apply that joint-to-link correction a second time here.
        transform=np.asarray(robot['delta_matrix'])
        predicted_rotation=hand[:3,:3]@transform
        predicted_position=hand[:3,3]+predicted_rotation@np.array([robot['gripper_bias']-.12,0,0])
        measured=matrix(ees[arm][:3],quat=ees[arm][3:]);position_error=np.linalg.norm(predicted_position-measured[:3,3]);rotation_error=np.linalg.norm(predicted_rotation-measured[:3,:3])
        assert position_error<2e-6 and rotation_error<2e-5,('FK validation',arm,position_error,rotation_error)
        cube=np.asarray(frame['poses'][arm]);contacts=[];evidence=[]
        for jaw,linkname in enumerate(['panda_leftfinger','panda_rightfinger']):
            pad=profile['pads'][arm][jaw];triangles=np.asarray(pad['triangles'])
            weights=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
            local=np.average(triangles.mean(1),axis=0,weights=weights);finger=links[linkname]
            point=finger[:3,:3]@local+finger[:3,3];normal=finger[:3,:3]@np.asarray(pad['reaction']);normal/=np.linalg.norm(normal)
            toward=cube[:3,3]-point
            if normal@toward<0:normal=-normal
            coefficient=-float(normal@axes[f'panda_finger_joint{jaw+1}'])
            gap=float(normal@toward-np.sum(np.abs(normal@cube[:3,:3])*half))
            value=q[7+jaw]-gap/coefficient;contacts.append(value)
            evidence.append(dict(gap_m=gap,coefficient=coefficient,contact_q=value))
        start=frame['jaws'][arm]['targets'][0]
        try:curve.three_stage_targets(start,contacts,[0.,.04]);accepted=True;error=None
        except ValueError as exc:accepted=False;error=str(exc)
        findings.append(dict(arm=f'arm_{arm}',fk_position_error_m=float(position_error),fk_rotation_matrix_error=float(rotation_error),
                             contact_q=contacts,contact_spread_m=float(np.ptp(contacts)),spread_limit_m=.001,
                             recorded_start=start,mathematical_schedule_accepted=accepted,error=error,evidence=evidence))
    result=dict(run=name,event=index,step=step,recorded_reason=rs[index]['feedback']['reason'],
                method='Measured recorded qpos plus URDF FK; FK checked against recorded public EE pose. Frozen pure closing-curve function called offline.',arms=findings)
    dest=E/'prefix-diagnostics';dest.mkdir(exist_ok=True);(dest/(name+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    for name in sys.argv[1:]:diagnose(name)
