"""Native sensor-only preparation harness; audit data never enters the controller."""
from pathlib import Path
import argparse, gzip, hashlib, json, os, pickle, random, sys, time, traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]


def save(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))


def capture_frames(cameras,obs):
    import numpy as np
    from scripts.rgbd_prefix import Frame,sensor_pixel_offset
    devices=[cameras.static_camera_list[cameras.head_camera_id],cameras.left_camera,cameras.right_camera,cameras.third_camera]
    names=('head_camera','left_camera','right_camera','third_camera')
    frames=[]
    for name,camera in zip(names,devices):
        p=camera.get_picture('Position')
        depth=-p[:,:,2].copy()
        depth[(p[:,:,3]>=1)|~np.isfinite(depth)|(depth<=0)]=0
        rgb=(camera.get_picture('Color')*255).clip(0,255).astype(np.uint8)[:,:,:3]
        if not np.array_equal(rgb,obs['images'][name]):raise ValueError('RGB/depth exposures differ')
        intrinsic=camera.get_intrinsic_matrix()
        frames.append(Frame(rgb,depth,intrinsic,camera.get_extrinsic_matrix(),sensor_pixel_offset(p,intrinsic),camera.get_model_matrix()))
    return frames


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--layout',type=Path,required=True);p.add_argument('--layout-sha',required=True)
    p.add_argument('--socket');p.add_argument('--sensor-tools',type=Path,required=True)
    p.add_argument('--development',action='store_true');p.add_argument('--vision-only',action='store_true')
    args=p.parse_args()
    if not args.development and (not args.socket or args.vision_only):raise ValueError('Qualification requires complete warmup')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);os.chdir(ROOT)
    (out/'bridge').mkdir();(out/'sensors').mkdir();(out/'grids').mkdir()
    import numpy as np
    import torch
    from scripts.robot_config import load_task_config
    from scripts.panda_learning import DecisionSession,validate_decisions
    from scripts.rgbd_prefix import Prefix,locate_blocks,pad_offset,handoff_ready,viewing_payload,camera_centered_payload,validate_refinement
    from scripts.rgbd_prefix_kinematics import PandaKinematics
    from scripts.experiment_acceptance import assess_timing
    from panda_teacher_evidence import RecordedPhysics,source_identity
    from run_tri_panda_timing import install_instrumentation
    from envs.stack_blocks_triarm import stack_blocks_triarm
    import envs.robot.triarm_execution as execution
    from policy.robofactory_dp_panda.transport import PolicyClient
    from policy.robofactory_dp_panda.codec import encode_payload,decode_payload
    sys.path.insert(0,str(args.sensor_tools))
    from sensor import clean,capture as capture_grid
    config,_=load_task_config('stack_blocks_triarm','stack_blocks_triarm_teacher')
    import yaml
    if len(config['robots'])!=3 or any(r['embodiment']!='franka-panda' for r in config['robots']):raise ValueError('Preparation requires registered three-Panda embodiment')
    robot_dir=Path(config['left_robot_file'])
    calibration=yaml.safe_load((robot_dir/'config.yml').read_text())
    if calibration['gripper_bias']!=.08 or calibration['delta_matrix']!=[[0,0,1],[0,-1,0],[1,0,0]]:raise ValueError('Robot EE calibration differs from registered prefix')
    kinematics=PandaKinematics((robot_dir/'panda.urdf').read_text(),[r['base_pose'] for r in config['robots']])
    config['stack_layout_v1']=dict(mode='development_manifest',max_offset_m=.01,
                                  manifest=str(args.layout),manifest_sha256=args.layout_sha)
    config.update(seed=args.seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,
                  need_plan=True,save_data=False,collect_data=False,save_path=str(out/'unused'),render_freq=0,eval_video_log=False)
    frozen=source_identity(ROOT)
    save(out/'binding.json',dict(arguments=vars(args),sources=frozen,configuration=config,
         scope='common RGB-D preparation qualification; no autonomous model actions'))
    client=PolicyClient(args.socket,include_time=True,rotation_representation='matrix6d',copy_lag_feedback=True,opening_targets=True) if args.socket else None
    stats={};slow=[];restore=install_instrumentation(stats,slow)
    original=execution.ExecutionGuard.__init__.__kwdefaults__['current_query']
    returns=dict(calls=0,rejected=0,max_inner_elapsed_s=0.,max_outer_elapsed_s=0.,outliers=[])
    def query(task):
        start=time.monotonic();result=None
        try:result=original(task);return result
        finally:
            wall=time.monotonic()-start;accepted=isinstance(result,dict) and result.get('accepted') is True
            returns['calls']+=1;returns['rejected']+=not accepted
            returns['max_outer_elapsed_s']=max(wall,returns['max_outer_elapsed_s'])
            inner=0 if result is None else result.get('elapsed_s',0)
            returns['max_inner_elapsed_s']=max(inner,returns['max_inner_elapsed_s'])
            if wall>=.1 or not accepted:returns['outliers'].append(dict(step=task._sim_step,wall_s=wall,inner_elapsed_s=inner,accepted=accepted))
    execution.check_current=query;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=query
    task=stack_blocks_triarm();session=None;guard=None;error=None;gate=None;validation={};trace_start=0;manifest={};terminal={}
    try:
        task.setup_demo(**config)
        session=DecisionSession(task,out/'decisions',instruction='Stack blue, then red, then green at the specified world XY; return all arms home.',
             label_source='interface_probe',provenance=dict(preparation='RGB-D sensor-only',development=args.development))
        guard=RecordedPhysics(task);trace_start=len(task.factory_trace)
        for method in ('play_once','approach_all','close_all','sync_lift','park_waiting_green','prepare_top_transport','stage_top_for_placement','grasp_actor','place_actor','hold_grasp_positions','prepare_grippers'):
            def forbidden(*a,_method=method,**kw):raise ValueError('Forbidden expert operation: '+_method)
            setattr(task,method,forbidden)
        obs=session.observe()
        frames=capture_frames(task.cameras,obs)
        for i,frame in enumerate(frames):
            np.savez_compressed(out/'sensors'/f'initial-{i}.npz',rgb=frame.rgb,depth=frame.depth,intrinsic=frame.intrinsic,extrinsic=frame.extrinsic,pixel_offset=frame.pixel_offset,camera_to_world=frame.camera_to_world)
        # Robot-only visibility motion. No visual position estimate or layout value
        # is available here. These are recorded prefix requests and warmup inputs.
        for index in range(3):
            if index:obs=session.observe()
            payload=viewing_payload({k:obs[k] for k in ('ee','contact')},index)
            save(out/'bridge'/f'{index}.json',dict(payload=payload,phase='clear_view'))
            capture_grid(task.cameras,obs,out/'grids'/f'{index}.npy')
            if client:
                if decode_payload(client.predict(clean(obs)),obs)!=payload:raise ValueError('Viewing history mismatch')
            before=task._sim_step;accepted=guard.step(session,payload)
            row=dict(index=index,phase='clear_view',accepted=accepted,steps=task._sim_step-before,sim_step=task._sim_step,feedback=task.last_action_result)
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
            print(json.dumps(dict(index=index,phase='clear_view',accepted=accepted,step=task._sim_step)),flush=True)
            if not accepted:raise ValueError('Viewing request refused: '+str(task.last_action_result))
        obs=session.observe();frames=capture_frames(task.cameras,obs)
        for i,frame in enumerate(frames):
            np.savez_compressed(out/'sensors'/f'visible-{i}.npz',rgb=frame.rgb,depth=frame.depth,intrinsic=frame.intrinsic,extrinsic=frame.extrinsic,pixel_offset=frame.pixel_offset,camera_to_world=frame.camera_to_world)
        centers,visual=locate_blocks(frames)
        offset=pad_offset(json.loads((ROOT/'env_cfg/stack_blocks_triarm_contact.json').read_text()))
        save(out/'vision.json',dict(measurements=visual,pad_offset_m=offset))
        for index in range(3,6):
            if index>3:obs=session.observe()
            fresh=capture_frames(task.cameras,obs)
            payload=camera_centered_payload({k:obs[k] for k in ('ee','contact')},fresh[index-2].extrinsic,centers[index-3],index-3)
            save(out/'bridge'/f'{index}.json',dict(payload=payload,phase='camera_center'))
            capture_grid(task.cameras,obs,out/'grids'/f'{index}.npy')
            if client:
                if decode_payload(client.predict(clean(obs)),obs)!=payload:raise ValueError('Camera motion history mismatch')
            before=task._sim_step;accepted=guard.step(session,payload)
            row=dict(index=index,phase='camera_center',accepted=accepted,steps=task._sim_step-before,sim_step=task._sim_step,feedback=task.last_action_result)
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
            print(json.dumps(dict(index=index,phase='camera_center',accepted=accepted,step=task._sim_step)),flush=True)
            if not accepted:raise ValueError('Camera centering request refused: '+str(task.last_action_result))
        obs=session.observe();frames=capture_frames(task.cameras,obs)
        for i,frame in enumerate(frames):
            np.savez_compressed(out/'sensors'/f'fine-{i}.npz',rgb=frame.rgb,depth=frame.depth,intrinsic=frame.intrinsic,extrinsic=frame.extrinsic,pixel_offset=frame.pixel_offset,camera_to_world=frame.camera_to_world)
        fine,fine_audit=locate_blocks(frames,max_uncertainty_m=.0004,fuse_views=True)
        save(out/'vision-refined.json',dict(measurements=fine_audit))
        centers=validate_refinement(centers,fine)
        controller=Prefix(centers,offset,kinematics=kinematics)
        if args.vision_only:
            gate=dict(vision_only=True,not_qualified=True)
        else:
            for index in range(6,71):
                if index>6:obs=session.observe()
                if task.safety_abort:raise ValueError('Safety stop')
                # Controller receives a narrow copied allowlist, never task or metadata.
                public={k:obs[k] for k in ('ee','state','control_target','contact','previous_result')}
                payload=controller.next(public)
                capture_grid(task.cameras,obs,out/'grids'/f'{index}.npy')
                if payload is None:
                    if not controller.done or not handoff_ready(obs):raise ValueError('Invalid handoff gate')
                    save(out/'bridge'/f'{index}.json',dict(gate=True,autonomous_budget=223))
                    if client:
                        client.predict(clean(obs))  # Snapshot before sampling, no autonomous action.
                        with (out/'client-state.pkl').open('xb') as f:
                            pickle.dump(dict(history=client.history,feedback_history=client.feedback_history,
                                             first_view=client.first_view,before_contact=client.before_contact),f)
                    with (out/'environment-rng.pkl').open('xb') as f:
                        pickle.dump(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                                         cuda=torch.cuda.get_rng_state_all()),f)
                    np.savez_compressed(out/'gate-observation.npz',**obs['images'],ee=obs['ee'],state=obs['state'],control_target=obs['control_target'])
                    save(out/'gate-public.json',{k:v for k,v in obs.items() if k not in ('images','ee','state','control_target')})
                    gate=dict(prefix_requests=index,autonomous_index=0,remaining_requests=223,
                              sim_step=obs['sim_step'],contact=obs['contact'],robot_ee=obs['ee'],
                              target=controller.target,all_held=True,no_release=True,full_task_success=False)
                    save(out/'gate.json',gate)
                    break
                save(out/'bridge'/f'{index}.json',dict(payload=payload,phase=controller.phase))
                if client:
                    prediction=client.predict(clean(obs))
                    decoded=decode_payload(prediction,obs)
                    if decoded!=payload:raise ValueError('Warmup history command differs from actual command')
                before=task._sim_step;accepted=guard.step(session,payload)
                row=dict(index=index,phase=controller.phase,accepted=accepted,steps=task._sim_step-before,
                         sim_step=task._sim_step,feedback=task.last_action_result)
                with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
                print(json.dumps(dict(index=index,phase=controller.phase,accepted=accepted,step=task._sim_step)),flush=True)
                if not accepted:raise ValueError('Preparation request refused: '+str(task.last_action_result))
            else:raise ValueError('Prefix budget exhausted')
    except Exception:error=traceback.format_exc();print(error,flush=True)
    finally:
        timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,statistics=stats,slow=slow)
        save(out/'timing.json',timing)
        if session is not None:
            try:
                terminal=task.policy_completion_feedback();terminal['contact']=task.get_policy_contact_info();terminal['safety_abort']=task.safety_abort
                manifest=session.finish()
                validation=validate_decisions(session.root) if manifest['decisions'] else dict(passed=False,reason='No requests issued')
                with gzip.open(out/'physical_trace.json.gz','wt') as f:json.dump(task.factory_trace[trace_start:],f,default=str)
                save(out/'contact-events.json',task._triarm_contact.events)
            except Exception:error=(error or '')+'\n'+traceback.format_exc()
        restore();execution.check_current=original;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=original
        task.close_env(clear_cache=True)
    timing_result=assess_timing(timing,require_preflight=not args.vision_only)
    unchanged=source_identity(ROOT)==frozen
    qualified=bool(not args.development and error is None and gate and validation.get('passed')
                   and timing_result['passed'] and unchanged and not terminal.get('safety_abort')
                   and (out/'warmup-gate.pt').exists())
    result=dict(qualified=qualified,development=args.development,error=error,gate=gate,
                decisions=manifest,validation=validation,timing=timing_result,source_unchanged=unchanged,
                terminal=terminal,recorded_physics_calls=None if guard is None else guard.calls,
                learned_success=False,full_task_success=False)
    save(out/'result.json',result);print(json.dumps(result,default=str),flush=True)
    return 0 if (qualified or (args.development and error is None)) else 1


if __name__=='__main__':raise SystemExit(main())
