"""Disposable full expert probe with read-only timing and native FK evidence."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import transforms3d as t3d

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True);parser.add_argument('--out',required=True)
args=parser.parse_args();out=Path(args.out)
assert not out.exists()
timing=out.with_name(out.name+'-timing.json')
plans=out.with_name(out.name+'-planner.jsonl')
assert not timing.exists() and not plans.exists()
import envs.robot.triarm_execution as execution
from envs.stack_blocks_triarm import stack_blocks_triarm
from envs.utils import ArmTag
from scripts.test_task import main

original_query=execution.check_current
statistics=dict(calls=0,max_wall_s=0.,max_thread_s=0.,slow=[])
def measured(task):
    wall=time.monotonic();cpu=time.thread_time();answer=original_query(task)
    row=dict(step=task._sim_step,wall_s=time.monotonic()-wall,thread_s=time.thread_time()-cpu,
             accepted=answer['accepted'],detail=answer.get('detail'))
    statistics['calls']+=1
    statistics['max_wall_s']=max(statistics['max_wall_s'],row['wall_s'])
    statistics['max_thread_s']=max(statistics['max_thread_s'],row['thread_s'])
    if row['wall_s']>.06 or not row['accepted']:statistics['slow'].append(row)
    if statistics['calls']%500==0 or not row['accepted']:timing.write_text(json.dumps(statistics,indent=2))
    return answer
# The default argument was bound when ExecutionGuard was defined; replacing
# only the module name does not instrument its per-step callbacks.
execution.check_current=measured
execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=measured

original_setup=stack_blocks_triarm.setup_demo
def instrument_setup(task,**kwargs):
    original_setup(task,**kwargs)
    for i,side in enumerate(('left','right','third')):
        original=getattr(task,side+'_move_to_pose')
        def plan(target,*a,_original=original,_side=side,_i=i,**kw):
            result=_original(target,*a,**kw)
            if result is None or result.get('status')!='Success':return result
            entry=next(e for e in task._triarm_contact.entries.values() if e['index']==_i)
            art=entry['art'];before=np.asarray(art.get_qpos()).copy();q=before.copy()
            names=[j.get_name() for j in art.get_active_joints()]
            indices=[names.index(j.get_name()) for j in getattr(task.robot,_side+'_arm_joints')]
            q[indices]=result['position'][-1]
            current=np.asarray(task.get_arm_pose(ArmTag('arm_'+str(_i))))
            def matrix(p):
                m=np.eye(4);m[:3,:3]=t3d.quaternions.quat2mat(p[3:]);m[:3,3]=p[:3];return m
            anchor=entry['anchor'].entity.get_pose().to_transformation_matrix()
            expected=matrix(np.asarray(target))@np.linalg.inv(matrix(current))@anchor
            links=art.get_links();index=next(j for j,l in enumerate(links) if l.name==entry['anchor'].entity.name)
            model=art.create_pinocchio_model();model.compute_forward_kinematics(q)
            actual=links[0].pose.to_transformation_matrix()@model.get_link_pose(index).to_transformation_matrix()
            from envs.robot.triarm_contact_motion import _rotation_error
            row=dict(step=task._sim_step,phase=task.factory_phase,arm=_i,frames=len(result['position']),
                     position_error_m=float(np.linalg.norm(actual[:3,3]-expected[:3,3])),
                     rotation_error_rad=float(_rotation_error(actual[:3,:3],expected[:3,:3])))
            assert np.array_equal(before,art.get_qpos())
            with plans.open('a') as f:f.write(json.dumps(row)+'\n')
            return result
        setattr(task,side+'_move_to_pose',plan)
stack_blocks_triarm.setup_demo=instrument_setup

try:
    code=main(['--task','stack_blocks_triarm','--task-config','stack_blocks_triarm_test',
               '--worker-seed',str(args.seed),'--worker-output',str(out),'--stop-after','full'])
finally:timing.write_text(json.dumps(statistics,indent=2))
raise SystemExit(code)
