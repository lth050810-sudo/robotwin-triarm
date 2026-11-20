"""One disposable native test episode and its complete diagnostic artifacts."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import numpy as np
from .cube_scene import safe
from .recording import finish_resources

ROOT=Path(__file__).resolve().parents[3]


def run_episode(task_name, task_config, seed, out, stop_after):
    from PIL import Image
    from sapien.physx import PhysxRigidDynamicComponent
    from scripts.robot_config import load_task_config
    from scripts.task_entry import get_task_class
    from envs.robot.triarm_execution import check_current
    started=time.monotonic();task=None
    report=dict(seed=seed,task=task_name,task_config=task_config,passed=False,physical_passed=False,
        full_task_passed=False,finalized=False,stop_after=stop_after,stages=[],
        scope='formal fixed-layout expert test; no collection or policy evaluation',source_sha256={},
        runtime={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','CUDA_VISIBLE_DEVICES','VK_ICD_FILENAMES')})

    def save():
        temp=out/'result.pending'
        temp.write_text(json.dumps(safe(report),indent=2,allow_nan=False),encoding='utf-8')
        os.replace(temp,out/'result.json')

    def stage(row):
        report['stages']=task.task_stages
        report['attempting']=task.factory_phase
        save()
        rgb=np.asarray(task.get_obs()['observation']['head_camera']['rgb'],dtype=np.uint8)
        Image.fromarray(rgb).save(out/(row['label']+'.png'))
        print('STAGE',row['label'],row['step'],row['states'],flush=True)

    def snapshot_sources():
        paths=[ROOT/'envs/stack_blocks_triarm.py',ROOT/'scripts/test_task.py',
               ROOT/'env_cfg/stack_blocks_triarm_contact.json',ROOT/'env_cfg/task_config'/ (task_config+'.yml')]
        paths+=list(Path(__file__).parent.glob('*.py'))
        for source in paths:
            relative=source.relative_to(ROOT)
            dest=out/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,dest)
            report['source_sha256'][relative.as_posix()]=hashlib.sha256(source.read_bytes()).hexdigest()

    try:
        snapshot_sources();save()
        args,_=load_task_config(task_name,task_config)
        if args.get('collect_data') or args.get('save_data'):
            raise ValueError('Test configuration must disable collection and data saving')
        args.update(seed=seed,now_ep_num=seed,save_data=False,collect_data=False,save_path=str(out/'unused'),
                    render_freq=0,eval_video_log=False,eval_mode=False,need_plan=True,parallel_sort=False,
                    expert_stop_after=stop_after)
        report['resolved_config']=args
        task=get_task_class(task_name)()
        task.setup_demo(**args)
        task.probe_output=out;task.stage_observer=stage
        report['parameters']=task.factory_spec.parameters();report['contact_profile']=task._contact_profile
        config=task.scene.physx_system.get_config()
        report['physical_parameters']=dict(dt=float(task.scene.get_timestep()),table_z=.740+task.table_z_bias,
            goal_xy=list(task.STACK_XY),scene={k:bool(getattr(config,k)) for k in ('enable_pcm','enable_tgs')},cubes=[],fingers=[])
        for i in range(3):
            body=getattr(task,'block_'+str(i)).actor.find_component_by_type(PhysxRigidDynamicComponent)
            report['physical_parameters']['cubes'].append(dict(mass=body.mass,inertia=body.inertia.tolist(),
                half_size=np.asarray(body.collision_shapes[0].half_size).tolist()))
            e=next(e for e in task._triarm_contact.entries.values() if e['index']==i)
            report['physical_parameters']['fingers'].append([dict(mass=f.mass,shapes=[dict(
                static_friction=s.physical_material.static_friction,dynamic_friction=s.physical_material.dynamic_friction,
                restitution=s.physical_material.restitution,contact_offset=s.contact_offset,rest_offset=s.rest_offset)
                for s in f.collision_shapes]) for f in e['fingers']])
        report['initial_check']=check_current(task)
        if not report['initial_check']['accepted']:raise ValueError('Initial collision check rejected')
        task.video_path=out/'factory_stack.mp4';task.capture_video_frame()
        task.play_once()
        if not task.plan_success or task.safety_abort:raise ValueError('Expert failed or safety stop latched')
        report['actual_lifts_m']=getattr(task,'actual_lifts_m',[])
        if stop_after=='full':
            if not task.check_success():raise ValueError('Current task success rejected')
            report.update(full_task_passed=True,task_success_predicate=True,actual_stack_levels=3)
        report.update(passed=True,physical_passed=True)
    except BaseException as error:
        report.update(error=str(error),traceback=traceback.format_exc())
        print(report['traceback'],flush=True)
    finally:
        if task is not None:
            try:
                c=getattr(task,'_triarm_contact',None)
                report.update(contact_events=getattr(c,'events',[]),stages=getattr(task,'task_stages',[]),
                    last_action_result=getattr(task,'last_action_result',None),last_collision_check=getattr(task,'last_collision_check',None),
                    candidate_evidence=getattr(task,'candidate_evidence',[]),native_plan_evidence=getattr(task,'native_plan_evidence',[]),
                    closing_trace=getattr(task,'closing_trace',[]),contact_maxima=getattr(task,'contact_maxima',{}))
                report['module_provenance']={}
                for name,module in list(sys.modules.items()):
                    filename=getattr(module,'__file__',None)
                    if filename:
                        source=Path(filename).resolve()
                        if source.is_relative_to(ROOT) and source.suffix=='.py' and source.is_file():
                            report['module_provenance'][name]=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
                        elif '/robotwin-triarm/' in str(source) and source.suffix=='.py':
                            raise RuntimeError('Runtime imported external project source: '+str(source))
                with gzip.open(out/'physical_trace.json.gz','xt',encoding='utf-8') as f:
                    json.dump(safe(getattr(task,'factory_trace',[])),f,allow_nan=False)
                # The lifecycle observes throughout the episode. This artifact
                # selects the exact 125 post-withdrawal frames for independent replay.
                report['released_observation']=[r for r in getattr(task,'factory_observation',[])
                    if r['step'] in {v['step'] for v in getattr(task,'factory_trace',[])[-125:]}]
                if hasattr(task,'video_metadata'):
                    with (out/'factory_stack.camera.json').open('x',encoding='utf-8') as f:json.dump(task.video_metadata,f,indent=2)
            except Exception as error:
                report.setdefault('finalization_errors',[]).append(dict(stage='evidence',error=str(error)))
                report['passed']=False
            finally:finish_resources(task,report)
        report['elapsed_s']=time.monotonic()-started;report['finalized']=True;save()
    return 0 if report['passed'] else 1
