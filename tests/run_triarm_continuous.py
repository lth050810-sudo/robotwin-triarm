"""Explicit woodenblock-scene geometric candidate probe, never an execution gate.

Default engineering mode checks all waypoints and bounded interpolation samples,
including raw/model bridges and environment pairs. --mode strict selects the
original 5 mm continuous proof. Neither mode authorizes execution; attachments,
environment motion, full robot structure and controller tracking are unverified.
"""
import argparse
from fractions import Fraction
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET
ROOT=Path(os.environ.get('ROBOTWIN_TEST_SOURCE_ROOT',Path(__file__).resolve().parents[1]))
SIDES=('left','right','third')

def run(seed,output,expert_file=None,saved_path=None,include_environment=False,initial_only=False,mode='engineering'):
    import numpy as np
    from mplib.sapien_utils import SapienPlanningWorld,SapienPlanner
    from mplib.sapien_utils.conversion import convert_object_name
    from mplib.sapien_utils.urdf_exporter import export_kinematic_chain_urdf
    from sapien.physx import PhysxRigidBaseComponent
    from scripts.robot_config import load_task_config
    from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
    from run_triarm_cross_arm_collision import fingerprint
    from triarm_backend_adapter import prepare_start,plan_joint_candidate,plan_pose_candidate
    def module(name):
        spec=importlib.util.spec_from_file_location(name,ROOT/'envs/robot'/(name+'.py'))
        value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
    db=module('triarm_distance');cc=module('triarm_continuous')
    if mode not in ('engineering','strict'):raise ValueError('Unknown collision mode')
    eng=module('triarm_engineering') if mode=='engineering' else None
    include_environment=include_environment or mode=='engineering'
    report=dict(passed=False,requested_seed=seed,setup_seed=seed,episode_index=0,
        task='sort_woodenblocks_triarm',mode=mode,results=[],phase='setup',
        full_world_certified=False,full_task_executed=False,execution_authorized=False,
        scope='225 cross-arm pairs and 28 third-arm nonadjacent self pairs; geometric polylines only')
    report['warning_m' if mode=='engineering' else 'clearance_m']=.005
    task=before=None;started=time.monotonic()
    def save():
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False,
            default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()),encoding='utf-8')
    try:
        args,_=load_task_config('sort_woodenblocks_triarm','triarm_clean')
        args.update(seed=seed,now_ep_num=0,save_data=False,collect_data=False,save_path=str(output/'unused'),
            render_freq=0,eval_video_log=False,eval_mode=False,need_plan=True)
        task=sort_woodenblocks_triarm();task.setup_demo(**args);before=fingerprint(task)
        world=SapienPlanningWorld(task.scene,[task.robot.left_entity])
        arts={convert_object_name(getattr(task.robot,s+'_entity')):getattr(task.robot,s+'_entity') for s in SIDES}
        models={k:world.get_articulation(k) for k in arts}
        initial={k:m.get_qpos().copy() for k,m in models.items()}
        slots={};dimension=0
        for k,q in initial.items():slots[k]=slice(dimension,dimension+len(q));dimension+=len(q)
        raw_global=np.concatenate(list(initial.values()))
        objects={};groups={};link_by_key={};art_key={}
        for k,m in models.items():
            for obj in m.get_fcl_model().get_collision_objects():
                key=k+'/'+obj.name;objects[key]=obj;art_key[key]=k
            for link in arts[k].links:link_by_key[k+'/'+link.name]=link
        for side in SIDES:
            art=getattr(task.robot,side+'_entity');k=convert_object_name(art)
            names={getattr(task.robot,side+'_arm_joints')[0].child_link.name}
            while True:
                expanded=names|{j.child_link.name for j in art.joints if j.parent_link is not None and j.parent_link.name in names}
                if expanded==names:break
                names=expanded
            groups[side]=sorted(k+'/'+name for name in names if k+'/'+name in objects)
        pairs=[]
        for a,b in itertools.combinations(SIDES,2):pairs.extend(itertools.product(groups[a],groups[b]))
        report['cross_arm_pair_count']=len(pairs)
        third=task.robot.third_entity;tk=convert_object_name(third)
        adjacent={frozenset((tk+'/'+j.parent_link.name,tk+'/'+j.child_link.name)) for j in third.joints if j.parent_link is not None}
        thirdpairs=[p for p in itertools.combinations(sorted(k for k in objects if art_key[k]==tk),2) if frozenset(p) not in adjacent]
        pairs.extend(thirdpairs);report['third_self_pair_count']=len(thirdpairs)
        assert report['cross_arm_pair_count']==225 and len(thirdpairs)==28
        if include_environment:
            environmental={}
            for actor in task.scene.get_all_actors():
                component=actor.find_component_by_type(PhysxRigidBaseComponent)
                if component is None or not component.collision_shapes:continue
                key=convert_object_name(actor)
                if key in objects:raise ValueError('Duplicate environmental entity key')
                environmental[key]=SapienPlanningWorld.convert_physx_component(component)
            if not environmental:raise ValueError('Missing scene environment')
            moving=sorted(set(sum(groups.values(),[])))
            environment_pairs=list(itertools.product(moving,sorted(environmental)))
            objects.update(environmental);pairs.extend(environment_pairs)
            report.update(environment_pair_count=len(environment_pairs),
                environment_objects=sorted(environmental),moving_robot_links=moving,
                scope='253 original robot pairs plus every moving arm link versus every non-articulated scene collision actor; fixed environmental snapshot',
                environment_motion_verified=False)
        # Native exporter is also used by SapienPlanningWorld. Include its dummy
        # fixed links; do not estimate radii from end-effector displacement.
        urdfs={k:export_kinematic_chain_urdf(a) for k,a in arts.items()}
        for k,u in urdfs.items():(output/('shadow'+k+'.urdf')).write_text(u)
        joints=None
        def radius(obj):
            radii=[]
            assert len(obj.shapes)==len(obj.shape_poses)
            for shape,pose in zip(obj.shapes,obj.shape_poses):
                vertices,_,_=db._fcl_shape_snapshot(shape)
                matrix=pose.to_transformation_matrix()
                # L1 >= Euclidean; exact binary arithmetic avoids rounding down.
                vals=[]
                for v in vertices:
                    vals.append(sum(abs(sum(Fraction(float(matrix[i,j]))*Fraction(float(v[j])) for j in range(3))+Fraction(float(matrix[i,3]))) for i in range(3)))
                radii.append(max(vals))
            return cc._up(max(radii))
        radii=None
        def coefficients(path):
            by_link={}
            for key,obj in objects.items():
                if key not in art_key:
                    by_link[key]=np.zeros(dimension);continue
                k=art_key[key];names=models[k].get_user_joint_names();chain=[];link=obj.name;visited=set()
                while link in joints[k]:
                    if link in visited:raise ValueError('Cyclic exported chain')
                    visited.add(link);j=joints[k][link];kind=j.get('type')
                    if kind=='continuous':kind='revolute'
                    origin=j.find('origin');xyz=[0.,0.,0.] if origin is None else list(map(float,origin.get('xyz','0 0 0').split()))
                    row=dict(kind=kind,parent=xyz,child=[0.,0.,0.])
                    if kind!='fixed':
                        axis=j.find('axis')
                        if axis is None or axis.get('xyz')!='1 0 0':raise ValueError('Unknown exported joint axis')
                        row['index']=slots[k].start+names.index(j.get('name'))
                        if kind=='prismatic':row['extent']=float(np.max(np.abs(path[:,row['index']])))
                    chain.append(row);link=j.find('parent').get('link')
                by_link[key]=cc.chain_motion_coefficients(chain,radii[key],dimension)
            return {p:np.array([cc._up(Fraction(float(a))+Fraction(float(b))) for a,b in zip(by_link[p[0]],by_link[p[1]])]) for p in pairs}
        def restore():
            for k,m in models.items():m.set_qpos(initial[k],full=True)
        def check_path(path):
            probes=[]
            def prepare(remaining):
                nonlocal radii,joints
                remaining()
                joints={k:{j.find('child').get('link'):j for j in ET.fromstring(u).findall('joint')} for k,u in urdfs.items()}
                radii={}
                for k,o in objects.items():
                    if k in art_key:remaining();radii[k]=radius(o)
                remaining();coeff=coefficients(path);remaining()
                if mode=='engineering':
                    probe=eng.FclSampleWorld(objects,pairs,remaining);probes.append(probe)
                    def collision_query(q,remaining):
                        for k,m in models.items():m.set_qpos(q[slots[k]],full=True)
                        for k,m in models.items():
                            for obj in m.get_fcl_model().get_collision_objects():objects[k+'/'+obj.name]=obj
                        return probe.check(objects,remaining)
                    return dict(path=path,pairs=pairs,collision_query=collision_query,motion_coefficients=coeff,
                        snapshot_version=(seed,task._sim_step),expected_version=(seed,task._sim_step))
                cache=db.ExactGeometryCache();last=[None]
                def query(pair,q,seconds_left):
                    if last[0] is None or not np.array_equal(last[0],q):
                        for k,m in models.items():m.set_qpos(q[slots[k]],full=True)
                        for k,m in models.items():
                            for obj in m.get_fcl_model().get_collision_objects():objects[k+'/'+obj.name]=obj
                        last[0]=q.copy()
                    result=db.fcl_object_lower_bound(objects[pair[0]],objects[pair[1]],
                        timeout_s=min(seconds_left,remaining()),cache=cache)
                    if result['reason']=='BUDGET_EXHAUSTED':raise TimeoutError(result['detail'])
                    if result['reason']=='WORLD_UNVERIFIED':raise ValueError(result['detail'])
                    return result['lower_bound_m']
                return dict(path=path,pairs=pairs,distance_query=query,motion_coefficients=coeff,
                    snapshot_version=(seed,task._sim_step),expected_version=(seed,task._sim_step))
            try:
                if mode=='strict':
                    answer=cc.certify_prepared_polyline(prepare,timeout_s=15.)
                    answer.update(mode='strict',accepted=answer['certified']);return answer
                answer=eng.check_prepared_samples(prepare,timeout_s=15.)
                if probes:
                    answer.update(native_collision_queries=probes[0].native_queries,
                                  broadphase_separated_pairs=probes[0].broadphase_pairs)
                return answer
            finally:restore()
        if include_environment:
            report['phase']='initial_environment_clearance'
            answer=check_path(np.tile(raw_global,(2,1)))
            report['initial_check']=answer;save()
            print('INITIAL_ENVIRONMENT',mode,answer['reason'],answer['elapsed_s'],flush=True)
            assert answer['accepted'],('initial environment',answer['reason'],answer.get('collision',answer.get('pair')),answer.get('detail'))
            assert fingerprint(task)==before
        if saved_path:
            previous=json.loads(saved_path.read_text(encoding='utf-8'))
            assert previous['requested_seed']==seed
            path=np.asarray(previous['results'][0]['path'],dtype=float)
            np.testing.assert_array_equal(path[0],raw_global)
            for k,u in urdfs.items():assert (saved_path.parent/('shadow'+k+'.urdf')).read_text()==u
            old_before=json.loads((saved_path.parent/'live-before.json').read_text())
            assert before==old_before,'Saved failure scene changed'
            report['phase']='saved_expert_path'
            answer=check_path(path)
            report['results'].append(dict(kind='saved_expert_first_batch',waypoints=len(path),path=path,check=answer))
            save();print('SAVED_PATH',mode,answer['reason'],answer['elapsed_s'],flush=True)
            if mode=='strict' and not include_environment:assert answer['input_sha256']==previous['results'][0]['check']['input_sha256']
            assert answer['accepted'] and answer['elapsed_s']<15.,answer['reason']
            if mode=='strict':
                for pair in pairs:
                    rows=sorted((r['interval'] for r in answer['certified_intervals'] if r['pair']==list(pair)))
                    cursor=0.
                    for start,end in rows:assert start==cursor;cursor=end
                    assert cursor==len(path)-1,('Incomplete pair coverage',pair)
                assert min(r['clearance_lower_m'] for r in answer['certified_intervals'])>=.005
                report['fully_covered_pairs']=len(pairs)
            else:
                assert answer['samples_checked']==answer['samples_required']
                assert answer['pair_checks']==answer['samples_checked']*len(pairs)
                report['sampled_pairs']=len(pairs)
        for side in (() if expert_file or saved_path or initial_only else SIDES):
            report['phase']=side+'_native_candidates';save()
            art=getattr(task.robot,side+'_entity');k=convert_object_name(art)
            pworld=SapienPlanningWorld(task.scene,[art]);planner=SapienPlanner(pworld,getattr(task.robot,side+'_move_group'))
            raw=art.get_qpos().copy();names=[j.name for j in art.active_joints]
            group=[names.index(j.name) for j in getattr(task.robot,side+'_arm_joints')]
            rev=[i for i,j in enumerate(art.active_joints) if j.type.startswith('revolute')]
            prepared=prepare_start(raw,planner.joint_limits,group,rev);goal=prepared['model_start'].copy();goal[group[-1]]+=.03
            joint=plan_joint_candidate(planner,raw,goal,planner.joint_limits,group,rev)
            planner.pinocchio_model.compute_forward_kinematics(goal)
            pose=planner.pinocchio_model.get_link_pose(planner.move_group_link_id)
            ik=plan_pose_candidate(planner,raw,pose,planner.joint_limits,group,rev)
            for kind,candidate in (('joint',joint),('ik',ik)):
                # raw -> normalized model -> first backend point -> ALL points.
                local=np.concatenate([candidate['start_segment'],candidate['position_full']])
                path=np.tile(raw_global,(len(local),1));path[:,slots[k]]=local
                np.testing.assert_array_equal(path[0],raw_global)
                answer=check_path(path)
                row=dict(side=side,kind=kind,waypoints=len(path),backend_time=candidate['time'],
                    raw_to_model=candidate['start_segment'],path=path,check=answer)
                report['results'].append(row);save()
                print('CANDIDATE',side,kind,mode,answer['reason'],answer['elapsed_s'],flush=True)
                assert answer['accepted'],(side,kind,answer['reason'],answer.get('collision',answer.get('pair')),answer.get('detail'))
                assert fingerprint(task)==before
        if expert_file:
            report['phase']='expert_first_control_batch'
            spec=importlib.util.spec_from_file_location('woodenblock_expert_probe',expert_file)
            generated=importlib.util.module_from_spec(spec);spec.loader.exec_module(generated)
            captured={}
            class CapturedBeforeExecution(Exception):pass
            original=task.take_dense_action
            def capture(control_seq,save_freq=-1):
                captured.update(control_seq);raise CapturedBeforeExecution()
            task.take_dense_action=capture
            try:
                generated.gpt_sort_woodenblocks_triarm.play_once(task)
            except CapturedBeforeExecution:pass
            finally:task.take_dense_action=original
            assert captured,'Expert did not produce its first control batch'
            assert not any(captured.get(s+'_gripper') is not None for s in SIDES),'First-batch probe requires arm-only approach; gripper control is not silently dropped'
            active=[s for s in SIDES if captured.get(s+'_arm') is not None]
            assert active,'No active arm in captured batch'
            count=max(len(captured[s+'_arm']['position']) for s in active)
            path=np.tile(raw_global,(count+1,1))
            requested=set()
            for s in active:
                art=getattr(task.robot,s+'_entity');k=convert_object_name(art);names=models[k].get_user_joint_names()
                indices=[slots[k].start+names.index(j.name) for j in getattr(task.robot,s+'_arm_joints')]
                requested.update(indices);p=np.asarray(captured[s+'_arm']['position'])
                assert p.ndim==2 and p.shape[1]==len(indices) and np.isfinite(p).all()
                for i in range(count):path[i+1,indices]=p[min(i,len(p)-1)]
            velocities=np.concatenate([arts[k].get_qvel() for k in models])
            drives=np.concatenate([[float(j.get_drive_target()[0]) for j in arts[k].active_joints] for k in models])
            unrequested=[i for i in range(dimension) if i not in requested]
            report['residual_motion']=dict(unrequested_coordinate_count=len(unrequested),
                max_abs_qvel=float(np.max(np.abs(velocities[unrequested]))),
                max_abs_drive_error=float(np.max(np.abs(drives[unrequested]-raw_global[unrequested]))),
                envelope_verified=False)
            report['control_sequence']=captured
            report['expert_first_batch_active']=active
            report['results'].append(dict(kind='expert_first_batch',waypoints=len(path),path=path,check=check_path(path)))
            answer=report['results'][-1]['check'];save()
            print('EXPERT_FIRST_BATCH',mode,answer['reason'],answer['elapsed_s'],flush=True)
            assert answer['accepted'],('expert first batch',answer['reason'],answer.get('collision',answer.get('pair')),answer.get('detail'))
            assert fingerprint(task)==before
        report['phase']='complete_geometric_candidate_probe';report['passed']=True
    except Exception:report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if before is not None:
            report['live_state_unchanged']=fingerprint(task)==before
            report['passed']=report['passed'] and report['live_state_unchanged']
            (output/'live-before.json').write_text(json.dumps(before))
            (output/'live-after.json').write_text(json.dumps(fingerprint(task)))
        if task is not None and hasattr(task,'scene'):task.close_env(clear_cache=True)
        report['elapsed_s']=time.monotonic()-started;save()
        print('RESULT',json.dumps({k:report.get(k) for k in ('passed','requested_seed','phase','elapsed_s','error')}),flush=True)
    return 0 if report['passed'] else 1

def parse_cli(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--expert-file',type=Path);mode.add_argument('--saved-path',type=Path)
    mode.add_argument('--initial-only',action='store_true')
    p.add_argument('--include-environment',action='store_true')
    p.add_argument('--mode',choices=('engineering','strict'),default='engineering');args=p.parse_args(argv)
    args.include_environment=args.include_environment or args.mode=='engineering'
    if args.initial_only and not args.include_environment:p.error('--initial-only requires --include-environment')
    return args

if __name__=='__main__':
    args=parse_cli()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(ROOT),str(ROOT/'tests')];sys.dont_write_bytecode=True;os.chdir(ROOT)
    raise SystemExit(run(args.seed,output,args.expert_file,args.saved_path,args.include_environment,args.initial_only,args.mode))
