"""Stage 1: real initialization, hold and independent motion; no task or grasp rollout."""
import argparse, json, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
os.chdir(ROOT)

def run(seed, output):
    import numpy as np
    from scripts.robot_config import load_task_config
    from envs._base_task import Base_Task
    class InitializationScene(Base_Task):
        def load_actors(self): pass
        def check_success(self): return False
        def check_stable(self):
            # This fixture has no movable task actors. Exercise 500 guarded
            # native physics steps, instead of the task-object settling loop.
            for _ in range(500): self._step_scene()
            return True, []
        def _step_scene(self):
            if not hasattr(self,'trace'): self.trace=[];self.initial_targets={}
            state={s:getattr(self.robot,s+'_entity').get_qpos().tolist() for s in ('left','right','third')}
            self.trace.append(state)
            if len(self.trace)==1:
                for s in state:
                    self.initial_targets[s]=[float(j.get_drive_target()[0]) for j in getattr(self.robot,s+'_entity').get_active_joints()]
            super()._step_scene()
    task=InitializationScene();start=time.monotonic()
    report=dict(passed=False,seed=seed,scope='native initialization, 500 guarded hold steps and independent joint motion; no full task',phase='configuration')
    try:
        args,_=load_task_config('panda_initialization','triarm_clean')
        args.update(seed=seed,now_ep_num=0,save_data=False,collect_data=False,render_freq=0,
                    eval_mode=False,eval_video_log=False,save_path=str(output/'unused'))
        report['phase']='native_setup'
        task._init_task_env_(**args)
        report['phase']='assertions'
        entities=[getattr(task.robot,s+'_entity') for s in ('left','right','third')]
        assert len({id(x) for x in entities})==3
        report['arms']={}
        for side,art in zip(('left','right','third'),entities):
            names=[j.get_name() for j in art.get_active_joints()]
            arm_names=getattr(task.robot,side+'_arm_joints_name')
            indices=[names.index(n) for n in arm_names]
            fingers=[names.index('panda_finger_joint1'),names.index('panda_finger_joint2')]
            expected=np.array(args[side+'_embodiment_config']['initial_arm_qpos'])
            trace=np.array([f[side] for f in task.trace])
            np.testing.assert_allclose(trace[0,indices],expected,atol=1e-7,rtol=0)
            np.testing.assert_allclose(np.array(task.initial_targets[side])[indices],expected,atol=1e-7,rtol=0)
            np.testing.assert_allclose(trace[0,fingers],[.04,.04],atol=1e-8,rtol=0)
            np.testing.assert_allclose(np.array(task.initial_targets[side])[fingers],[.04,.04],atol=1e-8,rtol=0)
            drift=float(np.max(np.abs(trace[:,indices]-expected)))
            assert drift<.001, (side,'hold drift',drift)
            assert np.max(np.abs(trace[:,fingers]-.04))<.001
            planner=getattr(task.robot,side+'_planner')
            report['arms'][side]=dict(joints=names,first_qpos=trace[0].tolist(),first_targets=task.initial_targets[side],
                final_qpos=art.get_qpos().tolist(),max_hold_error_rad=drift,planner_type=type(planner).__name__,
                base_pose_p=art.get_root_pose().p.tolist())
        assert len({id(getattr(task.robot,s+'_planner')) for s in ('left','right','third')})==3
        assert not task.safety_abort
        assert task._sim_step>=500
        report['phase']='independent_motion'
        report['motions']=[]
        for side in ('left','right','third'):
            before={s:np.array([float(j.get_drive_target()[0]) for j in getattr(task.robot,s+'_entity').get_active_joints()])
                    for s in ('left','right','third')}
            joints=getattr(task.robot,side+'_arm_joints')
            start_q=np.array([float(j.get_drive_target()[0]) for j in joints]);target=start_q.copy();target[0]+=.02
            path=np.linspace(start_q,target,61)
            velocity=np.gradient(path,float(task.scene.get_timestep()),axis=0)
            assert task.take_dense_action({side+'_arm':dict(position=path,velocity=velocity)},save_freq=None)
            for _ in range(60):task._step_scene()
            art=getattr(task.robot,side+'_entity');names=[j.get_name() for j in art.get_active_joints()]
            actual=np.asarray(art.get_qpos())[[names.index(j.get_name()) for j in joints]]
            error=float(np.max(np.abs(actual-target)))
            assert error<.002,(side,'motion tracking',error)
            assert abs(actual[0]-start_q[0])>.015,(side,'no measured motion')
            for other in ('left','right','third'):
                if other!=side:
                    after=[float(j.get_drive_target()[0]) for j in getattr(task.robot,other+'_entity').get_active_joints()]
                    np.testing.assert_array_equal(after,before[other])
            report['motions'].append(dict(side=side,delta_rad=.02,max_error_rad=error,other_targets_unchanged=True))
        report.update(passed=True,physics_steps=task._sim_step,phase='complete')
    except Exception:
        report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        report.update(last_action_result=getattr(task,'last_action_result',None),last_collision_check=getattr(task,'last_collision_check',None),
                      physics_steps=getattr(task,'_sim_step',0),elapsed_s=time.monotonic()-start)
        if hasattr(task,'trace'):(output/'trace.json').write_text(json.dumps(task.trace),encoding='utf-8')
        (output/'result.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
        print(json.dumps(report,default=str),flush=True)
        if hasattr(task,'scene'):task.close_env(clear_cache=True)
    return 0 if report['passed'] else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sys.exit(run(a.seed,a.output))
