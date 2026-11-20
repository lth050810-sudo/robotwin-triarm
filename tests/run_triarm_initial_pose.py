"""Validate configured episode initialization, not an expert task rollout."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]

def run(seed,output):
    import numpy as np
    from mplib.sapien_utils import SapienPlanningWorld
    from mplib.sapien_utils.conversion import convert_object_name
    from scripts.robot_config import load_task_config
    from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
    from run_triarm_cross_arm_collision import fingerprint
    spec=importlib.util.spec_from_file_location('distance_bounds',ROOT/'envs/robot/triarm_distance.py')
    db=importlib.util.module_from_spec(spec);spec.loader.exec_module(db)
    class ObservedTask(sort_woodenblocks_triarm):
        def _step_scene(self):
            if not hasattr(self,'initialization_trace'):
                self.initialization_trace=[self.robot.third_entity.get_qpos().tolist()]
                self.first_step_arm_targets=[float(j.get_drive_target()[0]) for j in self.robot.third_arm_joints]
            super()._step_scene()
            self.initialization_trace.append(self.robot.third_entity.get_qpos().tolist())
    report=dict(passed=False,task='sort_woodenblocks_triarm',requested_seed=seed,
        setup_seed=seed,episode_index=0,clearance_m=.005,phase='setup',
        full_world_certified=False,continuous_trajectory_verified=False,full_task_executed=False)
    task=None;started=time.monotonic()
    def save():(output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    try:
        args,_=load_task_config('sort_woodenblocks_triarm','triarm_clean')
        args.update(seed=seed,now_ep_num=0,save_data=False,collect_data=False,save_path=str(output/'unused'),
            render_freq=0,eval_video_log=False,eval_mode=False,need_plan=True)
        configured=np.array(args['third_embodiment_config']['initial_arm_qpos'])
        task=ObservedTask();task.setup_demo(**args)
        setup_steps=task._sim_step
        for _ in range(int(np.ceil(.5/task.scene.get_timestep()))):task._step_scene()
        before=fingerprint(task)
        entity=task.robot.third_entity;active=[j.name for j in entity.active_joints]
        indices=[active.index(j.name) for j in task.robot.third_arm_joints]
        trace=np.array(task.initialization_trace)
        np.testing.assert_allclose(trace[0,indices],configured,atol=1e-7,rtol=0)
        np.testing.assert_allclose(task.first_step_arm_targets,configured,atol=1e-7,rtol=0)
        np.testing.assert_allclose(task.robot.third_homestate,configured,atol=0,rtol=0)
        np.testing.assert_allclose([float(j.get_drive_target()[0]) for j in task.robot.third_arm_joints],configured,atol=1e-7,rtol=0)
        deviation=float(np.max(np.abs(trace[:,indices]-configured)))
        assert deviation<.001,('Unexpected initialization drift',deviation)
        report.update(configured_initial=configured.tolist(),first_physics_qpos=trace[0].tolist(),
            first_physics_targets=task.first_step_arm_targets,settled_qpos=entity.get_qpos().tolist(),
            max_arm_deviation_rad=deviation,setup_steps=setup_steps,recorded_states=len(trace),
            additional_hold_seconds=.5)
        (output/'initialization-trace.json').write_text(json.dumps(dict(seed=seed,qpos=trace.tolist(),dt=task.scene.get_timestep())),encoding='utf-8')
        world=SapienPlanningWorld(task.scene,[entity]);model=world.get_articulation(convert_object_name(entity))
        settled=model.get_qpos().copy();report['phase']='all_recorded_initialization_states'
        pairs=[('base_link','link2'),('link2','link4')]
        minimum={a+'_'+b:dict(lower_bound_m=float('inf')) for a,b in pairs}
        try:
            for step,q in enumerate(trace):
                model.set_qpos(q,full=True);objects={o.name:o for o in model.get_fcl_model().get_collision_objects()}
                for a,b in pairs:
                    result=db.fcl_object_lower_bound(objects[a],objects[b],timeout_s=2.)
                    assert result['clearance_certified'],(step,a,b,result)
                    key=a+'_'+b
                    if result['lower_bound_m']<minimum[key]['lower_bound_m']:
                        minimum[key]=dict(step=step,lower_bound_m=result['lower_bound_m'],certificate=result)
                if step%250==0:print('CHECKED_STATE',step,'OF',len(trace),flush=True)
        finally:model.set_qpos(settled,full=True)
        report['target_pairs']=minimum;save()
        report['phase']='settled_cross_arm_and_self'
        models={};objects={};groups={}
        for side in ('left','right','third'):
            art=getattr(task.robot,side+'_entity');m=world.get_articulation(convert_object_name(art));models[side]=m
            objects[side]={o.name:o for o in m.get_fcl_model().get_collision_objects()}
            names={getattr(task.robot,side+'_arm_joints')[0].child_link.name}
            while True:
                expanded=names|{j.child_link.name for j in art.joints if j.parent_link is not None and j.parent_link.name in names}
                if expanded==names:break
                names=expanded
            groups[side]=sorted(names&objects[side].keys())
        report['cross_arm']={}
        for a,b in itertools.combinations(('left','right','third'),2):
            lower=float('inf');count=0
            for la,lb in itertools.product(groups[a],groups[b]):
                result=db.fcl_object_lower_bound(objects[a][la],objects[b][lb],timeout_s=2.)
                assert result['clearance_certified'],(a,la,b,lb,result)
                lower=min(lower,result['lower_bound_m']);count+=1
            report['cross_arm'][a+'_'+b]=dict(checked_link_pairs=count,min_certified_lower_m=lower)
        adjacent={frozenset((j.parent_link.name,j.child_link.name)) for j in entity.joints if j.parent_link is not None}
        self_count=0;self_lower=float('inf')
        for a,b in itertools.combinations(sorted(objects['third']),2):
            if frozenset((a,b)) in adjacent:continue
            result=db.fcl_object_lower_bound(objects['third'][a],objects['third'][b],timeout_s=2.)
            assert result['clearance_certified'],('nonadjacent third self',a,b,result)
            self_lower=min(self_lower,result['lower_bound_m']);self_count+=1
        report['third_nonadjacent_self']=dict(checked_link_pairs=self_count,min_certified_lower_m=self_lower)
        report['query_live_state_unchanged']=fingerprint(task)==before
        assert report['query_live_state_unchanged']
        report['passed']=True
    except Exception:report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if task is not None and hasattr(task,'scene'):task.close_env(clear_cache=True)
        report['elapsed_s']=time.monotonic()-started;save()
        print('RESULT '+json.dumps({k:report.get(k) for k in ('passed','phase','requested_seed','recorded_states','elapsed_s','error')}),flush=True)
    return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(ROOT),str(ROOT/'tests')];sys.dont_write_bytecode=True
    import os
    os.chdir(ROOT);raise SystemExit(run(args.seed,output))
