"""Actual guarded initialization/actions; injected collisions must stop/reject."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from scripts.robot_config import load_task_config
from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
from run_triarm_cross_arm_collision import fingerprint
from envs.robot.triarm_execution import JointLayout, check_current, engineering
import sapien.core as sapien


def legacy_call(task,left,right):
    saved=(task.need_plan,task.left_joint_path,task.right_joint_path,task.left_cnt,task.right_cnt)
    task.need_plan=False;task.left_joint_path=[left];task.right_joint_path=[right];task.left_cnt=task.right_cnt=0
    try:return task.together_move_to_pose([0]*7,[0]*7,save_freq=None)
    finally:
        task.need_plan,task.left_joint_path,task.right_joint_path,task.left_cnt,task.right_cnt=saved


def legacy_plans(task,goal=None):
    plans=[]
    for side,n in (('left',2),('right',3)):
        q=np.array(getattr(task.robot,'get_'+side+'_arm_real_jointState')()[:-1])
        end=q.copy()
        if goal is not None and side=='left':end=goal
        elif goal is None:end[-1]+=.002
        plans.append(dict(status='Success',position=np.linspace(q,end,n),velocity=np.zeros((n,len(q)))))
    return plans


def future_obstacle(task):
    """Put a test box in a future wrist pose, while current scene stays clear."""
    from mplib.sapien_utils import SapienPlanningWorld
    from mplib.sapien_utils.conversion import convert_object_name
    world=SapienPlanningWorld(task.scene,[task.robot.left_entity])
    art=task.robot.left_entity;model=world.get_articulation(convert_object_name(art))
    names=model.get_user_joint_names();full=model.get_qpos().copy()
    group=task.robot.left_arm_joints;indices=[names.index(j.name) for j in group]
    linkname=group[-1].child_link.name
    limits=np.asarray(group[0].get_limits())[0]
    for delta in (.2,-.2,.4,-.4):
        q=full.copy();q[indices[0]]+=delta
        if not limits[0]<=q[indices[0]]<=limits[1]:continue
        model.set_qpos(q,full=True)
        obj=next(o for o in model.get_fcl_model().get_collision_objects() if o.name==linkname)
        vertices,transform,_=engineering._db._fcl_shape_snapshot(obj.shapes[0])
        center=transform[:3,:3]@np.mean(vertices,axis=0)+transform[:3,3]
        builder=task.scene.create_actor_builder();builder.add_box_collision(half_size=[.003]*3)
        actor=builder.build_static(name='legacy_future_obstacle');actor.set_pose(sapien.Pose(center))
        current=check_current(task)
        if current['accepted']:return actor,q[indices],current
        task.scene.remove_entity(actor)
    raise AssertionError('Could not construct a current-clear future collision fixture')


def run(seed,output):
    report=dict(task='sort_woodenblocks_triarm',requested_seed=seed,setup_seed=seed,passed=False,phase='setup')
    started=time.monotonic();task=None
    class Task(sort_woodenblocks_triarm):
        def _step_scene(self):
            super()._step_scene()
            if self._sim_step%250==0: print('GUARDED_STEP',self._sim_step,flush=True)
    def save():
        (output/'result.json').write_text(json.dumps(report,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()))
    try:
        args,_=load_task_config('sort_woodenblocks_triarm','triarm_clean')
        args.update(seed=seed,now_ep_num=0,save_data=False,collect_data=False,save_path=str(output/'unused'),
                    render_freq=0,eval_video_log=False,eval_mode=False,need_plan=True)
        task=Task();task.setup_demo(**args)
        report['setup_steps']=task._sim_step;report['setup_check']=task.last_collision_check
        assert not task.safety_abort and task.last_collision_check['accepted'];save()
        report['phase']='expert_first_batch'
        expert=Path('/root/robotwin-triarm/woodenblock-task-fix-20261026-XLkXT6/gpt_sort_woodenblocks_triarm.py')
        spec=importlib.util.spec_from_file_location('executor_test_expert',expert)
        generated=importlib.util.module_from_spec(spec);spec.loader.exec_module(generated)
        captured={}
        class Captured(Exception):pass
        original=task.take_dense_action
        def capture(control_seq,save_freq=-1):captured.update(control_seq);raise Captured()
        task.take_dense_action=capture
        try:generated.gpt_sort_woodenblocks_triarm.play_once(task)
        except Captured:pass
        finally:task.take_dense_action=original
        assert captured
        before=task._sim_step; accepted=task.take_dense_action(captured,save_freq=None)
        report['expert']=dict(accepted=accepted,steps=task._sim_step-before,feedback=task.last_action_result)
        assert accepted and not task.safety_abort,report['expert'];save()
        report['phase']='policy_hold_and_grippers';task.step_lim=50;task.eval_success=False
        action=[]
        for side in ('left','right','third'):
            state=getattr(task.robot,'get_'+side+'_arm_real_jointState')()[:-1]
            action.extend(state);action.append(.9)
        before=task._sim_step;accepted=task.take_action(np.array(action),'qpos')
        report['policy']=dict(accepted=accepted,steps=task._sim_step-before,feedback=task.last_action_result)
        assert accepted and not task.safety_abort,report['policy']
        assert report['policy']['steps']==int(np.ceil(.2/task.scene.get_timestep()));save()
        report['phase']='legacy_public_entry_safe'
        plans=legacy_plans(task);before_steps=task._sim_step
        original_setter=task.robot.set_arm_joints;writes=[]
        def record_setter(p,v,tag):
            writes.append(dict(step=task._sim_step-before_steps,tag=tag,velocity=np.asarray(v).tolist()))
            original_setter(p,v,tag)
        task.robot.set_arm_joints=record_setter
        try:accepted=legacy_call(task,*plans)
        finally:task.robot.set_arm_joints=original_setter
        report['legacy_safe']=dict(accepted=accepted,steps=task._sim_step-before_steps,writes=writes,feedback=task.last_action_result)
        assert accepted and report['legacy_safe']['steps']==3,report['legacy_safe']
        assert [(w['step'],w['tag']) for w in writes]==[(0,'left'),(0,'right'),(1,'right'),(2,'left'),(2,'right')]
        assert all(j.get_drive_velocity_target()[0]==0 for side in ('left','right','third') for j in getattr(task.robot,side+'_arm_joints'));save()
        report['phase']='legacy_public_entry_collision_rejection'
        obstacle,goal,current=future_obstacle(task)
        try:
            plans=legacy_plans(task,goal);before=fingerprint(task);before_steps=task._sim_step
            writes=[];task.robot.set_arm_joints=record_setter
            try:accepted=legacy_call(task,*plans)
            finally:task.robot.set_arm_joints=original_setter
            report['legacy_rejection']=dict(accepted=accepted,current_check=current,feedback=task.last_action_result,
                unchanged=fingerprint(task)==before,writes=len(writes),steps=task._sim_step-before_steps)
            assert accepted is False and not task.safety_abort and not task.plan_success,report['legacy_rejection']
            assert report['legacy_rejection']['unchanged'] and not writes and task._sim_step==before_steps
            assert task.last_action_result['reason']=='COLLISION',report['legacy_rejection'];save()
        finally:task.scene.remove_entity(obstacle)
        task.plan_success=True  # Test explicitly starts a separate controlled attempt.
        report['phase']='candidate_collision_rejection'
        before=fingerprint(task)
        rejected=task.take_dense_action({'third_gripper':dict(result=[0.],num_step=1,per_step=0.)},save_freq=None)
        report['rejection']=dict(accepted=rejected,feedback=task.last_action_result,unchanged=fingerprint(task)==before)
        assert rejected is False and not task.safety_abort and report['rejection']['unchanged']
        assert task.last_action_result['reason']=='COLLISION',report['rejection'];save()
        report['phase']='runtime_collision_stop'
        before_steps=task._sim_step;layout=JointLayout(task.robot);before_targets=layout.targets()
        original_step=task._step_scene;injected=[]
        def inject_after_first_step():
            original_step()
            if not injected:
                link=task.robot.third_entity.find_link_by_name('link5')
                shape=link.collision_shapes[0]
                transform=(link.entity.pose*shape.local_pose).to_transformation_matrix()
                center=transform[:3,:3]@np.mean(shape.vertices,axis=0)+transform[:3,3]
                builder=task.scene.create_actor_builder();builder.add_box_collision(half_size=[.02,.02,.02])
                actor=builder.build_static(name='executor_test_obstacle');actor.set_pose(sapien.Pose(center))
                injected.append(actor)
        task._step_scene=inject_after_first_step
        p=np.array(task.robot.get_third_arm_real_jointState()[:-1])
        stopped=task.take_dense_action({'third_arm':dict(position=np.tile(p,(3,1)),velocity=np.zeros((3,len(p))))},save_freq=None)
        task._step_scene=original_step
        report['runtime_stop']=dict(accepted=stopped,steps=task._sim_step-before_steps,feedback=task.last_action_result)
        assert stopped is False and task.safety_abort and not task.eval_success
        assert report['runtime_stop']['steps']==1 and task.last_action_result['reason']=='COLLISION',report['runtime_stop']
        q=layout.measured();targets=layout.targets()
        for side in ('left','right','third'):
            art=getattr(task.robot,side+'_entity')
            for joint in getattr(task.robot,side+'_arm_joints'):
                index=layout.index(art,joint);assert abs(targets[index]-q[index])<1e-7
                assert joint.get_drive_velocity_target()[0]==0
            for joint,_,_ in getattr(task.robot,side+'_gripper'):
                index=layout.index(art,joint);assert targets[index]==before_targets[index]
                assert joint.get_drive_velocity_target()[0]==0
        before=fingerprint(task)
        assert task.take_dense_action({},save_freq=None) is False
        assert fingerprint(task)==before
        report['latched_abort_unchanged']=True
        report['passed']=True
    except Exception:
        report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if task is not None:
            report['last_action_result']=getattr(task,'last_action_result',None)
            report['last_collision_check']=getattr(task,'last_collision_check',None)
            report['final_sim_step']=getattr(task,'_sim_step',None)
            if hasattr(task,'scene'):task.close_env(clear_cache=True)
        report['elapsed_s']=time.monotonic()-started;save()
        print('RESULT',json.dumps({k:report.get(k) for k in ('requested_seed','passed','phase','final_sim_step','elapsed_s','error')}),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False);os.chdir(ROOT)
    raise SystemExit(run(args.seed,args.output_dir))
