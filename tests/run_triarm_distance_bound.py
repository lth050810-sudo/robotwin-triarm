"""Explicit real-backend regression; shadow poses only, never execute candidates."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]


def run(output):
    import numpy as np
    from mplib.sapien_utils import SapienPlanningWorld
    from mplib.sapien_utils.conversion import convert_object_name
    from mplib.collision_detection.fcl import distance,collide
    from scripts.robot_config import load_task_config
    from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
    from run_triarm_cross_arm_collision import fingerprint,convex_overlap_margin
    spec=importlib.util.spec_from_file_location('distance_bounds',ROOT/'envs/robot/triarm_distance.py')
    db=importlib.util.module_from_spec(spec);spec.loader.exec_module(db)
    report=dict(passed=False,task='sort_woodenblocks_triarm',seed=0,phase='setup',checks=[],
        execution_authorized=False,continuous_trajectory_verified=False)
    task=before=None;started=time.monotonic()
    def save():(output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    try:
        args,_=load_task_config('sort_woodenblocks_triarm','triarm_clean')
        args.update(seed=0,now_ep_num=0,save_data=False,collect_data=False,save_path=str(output/'unused'),
            render_freq=0,eval_video_log=False,eval_mode=False,need_plan=True)
        task=sort_woodenblocks_triarm();task.setup_demo(**args);before=fingerprint(task)
        world=SapienPlanningWorld(task.scene,[task.robot.third_entity])
        model=world.get_articulation(convert_object_name(task.robot.third_entity))
        raw=model.get_qpos().copy();zero=raw.copy();zero[:6]=0.
        # These fixed witnesses reproduce the previous diagnostic without random search.
        base_bad=zero.copy();base_bad[:2]=[-.26180000305175755,.3140000104904175]
        elbow_bad=zero.copy();elbow_bad[2:4]=[-1.9201924918731352,.7346819010498371]
        rotated=elbow_bad.copy();rotated[[0,1,4,5]]=[-1.6068913360995312,2.4521443076940974,.5538916861292356,-2.521086286400525]
        safe=zero.copy();safe[1:3]=[.1,-.1]
        legacy=zero.copy();legacy[1]=-1.2465818377549454e-9
        intersection=zero.copy();intersection[3]=-1.8320000171661377
        cases=[
            ('current_raw_base',raw,'base_link','link2',.005,True),
            ('current_raw_elbow',raw,'link2','link4',.005,True),
            ('legacy_raw_base_shadow',legacy,'base_link','link2',.005,False),
            ('legacy_raw_elbow_shadow',legacy,'link2','link4',.005,False),
            ('base_overestimate',base_bad,'base_link','link2',.006,False),
            ('elbow_overestimate',elbow_bad,'link2','link4',.18405,False),
            ('same_relative_pose',rotated,'link2','link4',.18405,False),
            ('safe_base_shadow',safe,'base_link','link2',.005,True),
            ('safe_elbow_shadow',safe,'link2','link4',.005,True),
            ('intersecting_shadow',intersection,'link2','link4',.005,False)]
        try:
            for name,q,a,b,margin,want in cases:
                report['phase']=name;model.set_qpos(q,full=True)
                objects={o.name:o for o in model.get_fcl_model().get_collision_objects()}
                old=0. if collide(objects[a],objects[b]).is_collision() else float(distance(objects[a],objects[b]).min_distance)
                result=db.fcl_object_lower_bound(objects[a],objects[b],clearance_m=margin,timeout_s=2.)
                assert result['reason'] in ('CLEARANCE_CERTIFIED','DISTANCE_UNVERIFIED'),result
                assert result['clearance_certified']==want,(name,result)
                assert not result['execution_authorized']
                for row in result['shape_pairs']:
                    i,j=row['indices'];va,ta,_=db._fcl_shape_snapshot(objects[a].shapes[i]);vb,tb,_=db._fcl_shape_snapshot(objects[b].shapes[j])
                    assert db.verify_vertices_certificate(va,ta,vb,tb,row),(name,'certificate replay')
                if name in ('base_overestimate','elbow_overestimate'):
                    assert old>margin and result['lower_bound_m']<margin,(name,old,result)
                if name=='intersecting_shadow':
                    overlap=convex_overlap_margin(objects[a],objects[b]);assert overlap>1e-5
                    result['independent_overlap_ball_radius_m']=overlap
                report['checks'].append(dict(name=name,joints=q.tolist(),pair=[a,b],
                    legacy_fcl_distance_m=old,**result));save()
                print('PASS '+name+' '+json.dumps(dict(old=old,lower=result['lower_bound_m'],reason=result['reason'])),flush=True)
                assert fingerprint(task)==before
        finally:model.set_qpos(raw,full=True)
        np.testing.assert_array_equal(model.get_qpos(),raw)
        report['passed']=True
    except Exception:report['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if before is not None:
            report['live_state_unchanged']=fingerprint(task)==before
            report['passed']=report['passed'] and report['live_state_unchanged']
        if task is not None:task.close_env(clear_cache=True)
        report['elapsed_s']=time.monotonic()-started;save()
        print('RESULT '+json.dumps({k:report.get(k) for k in ('passed','phase','live_state_unchanged','error','elapsed_s')}),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(ROOT),str(ROOT/'tests')];sys.dont_write_bytecode=True
    import os
    os.chdir(ROOT)
    raise SystemExit(run(out))
