"""Characterize interleaved fresh PhysX scenes; never uses unpack or task GT inputs."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import sapien
from sapien.physx import PhysxCpuSystem

def build(offset):
    system=PhysxCpuSystem();scene=sapien.Scene([system]);scene.set_timestep(.004)
    b=scene.create_actor_builder();b.add_box_collision(half_size=[1,1,.05]);b.initial_pose=sapien.Pose([0,0,-.05]);b.build_static('floor')
    for i,z in enumerate((.030,.085)):
        b=scene.create_actor_builder();b.add_box_collision(half_size=[.025]*3,density=400)
        b.initial_pose=sapien.Pose([offset+.001*i,0,z]);b.build('cube'+str(i))
    assert len(scene.get_contacts())==0
    return scene,system

def contacts(scene):
    return sorted([(tuple(b.entity.name for b in c.bodies),tuple((tuple(map(float,p.position)),tuple(map(float,p.impulse)),float(p.separation)) for p in c.points)) for c in scene.get_contacts()],key=repr)

def trajectory(scene,system,n=100):
    states=[];rows=[]
    for _ in range(n):
        scene.step();states.append(bytes(system.pack()));rows.append(contacts(scene))
    return states,rows

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
    # Retain prior worlds and their populated contact data; a new world's solver
    # must remain independent even before Python destroys the previous one.
    old=[];runs=[];reference=None
    for index,offset in enumerate((0.,.2,0.,-.2,0.)):
        scene,system=build(offset);states,rows=trajectory(scene,system)
        current={'index':index,'offset':offset,'new_physics_system':all(system is not x[1] for x in old),
            'initial_contacts':0,'end_contacts':len(rows[-1]),'trajectory_sha256':hashlib.sha256(b''.join(states)).hexdigest()}
        if offset==0:
            if reference is None:reference=(states,rows)
            current.update(state_bitwise_equal=states==reference[0],contact_bitwise_equal=rows==reference[1])
        old.append((scene,system));runs.append(current)
    result={'runs':runs,'passed':all(r['new_physics_system'] and r.get('state_bitwise_equal',True) and r.get('contact_bitwise_equal',True) for r in runs),
        'scope':'five isolated CPU scenes, 100 steps each; fresh systems, not serialization or universal hidden-state proof'}
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
