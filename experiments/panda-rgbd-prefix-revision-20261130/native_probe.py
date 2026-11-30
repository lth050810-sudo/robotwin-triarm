"""Read-only native sensor/reset probe; no controller or production edits."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

def resets_pass(rows):
    return bool(rows and len({r.get('generation') for r in rows})==len(rows)
        and all(r.get('generation') and r['initial_contacts']==0 and r['scene_new_identity']
            and r['physics_new_identity'] and r['controller_new_identity'] and r['all_contact_bodies_current']
            and r['states']==dict(arm_0='FREE',arm_1='FREE',arm_2='FREE') and r['pending'] is None for r in rows))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('/root/robotwin-triarm/RoboTwin-src'))
    p.add_argument('--cases',default='2026112202,2026112204,2026112202')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    os.chdir(args.root);sys.path[:0]=[str(args.root),str(args.root/'tests')]
    from scripts.robot_config import load_task_config
    from scripts.panda_learning import DecisionSession
    from envs.stack_blocks_triarm import stack_blocks_triarm
    base=Path('/mnt/yy2607004_hs/robotwin-triarm')
    protocol=json.loads((base/'panda-onpolicy-R13/protocol.json').read_text())
    config,_=load_task_config('stack_blocks_triarm','stack_blocks_triarm_teacher')
    config['stack_layout_v1']=dict(mode='development_manifest',max_offset_m=.01,
        manifest=str(base/'panda-onpolicy-R13/layouts.json'),manifest_sha256=protocol['layout_sha256'])
    config.update(now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
        save_data=False,collect_data=False,save_path=str(args.output/'unused'),render_freq=0,eval_video_log=False)
    task=stack_blocks_triarm();previous=[];rows=[]
    original=task.setup_scene
    def setup_scene(**kw):
        original(**kw)
        row={'scene_new_identity':all(task.scene is not x[0] for x in previous),
             'physics_new_identity':all(task.scene.physx_system is not x[1] for x in previous),
             'initial_contacts':len(task.scene.get_contacts())}
        rows.append(row);print('SCENE_CREATED',json.dumps(row),flush=True)
    task.setup_scene=setup_scene
    try:
        for i,seed in enumerate(map(int,args.cases.split(','))):
            print('RESET_START',i,seed,flush=True);config['seed']=seed
            task.setup_demo(**config)
            session=DecisionSession(task,args.output/f'decisions-{i}',instruction='probe',label_source='interface_probe',provenance={'read_only_probe':True})
            obs=session.observe();cams=task.cameras
            devices=[cams.static_camera_list[cams.head_camera_id],cams.left_camera,cams.right_camera,cams.third_camera]
            projection=[]
            for j,camera in enumerate(devices):
                pos=camera.get_picture('Position');k=camera.get_intrinsic_matrix()
                v,u=np.indices(pos.shape[:2]);cv=pos[:,:,:3]*[1,-1,-1]
                valid=(pos[:,:,3]<1)&np.isfinite(cv).all(axis=-1)&(cv[:,:,2]>.05)
                uv=cv@k.T;uv=uv[:,:,:2]/uv[:,:,2,None]
                error=uv-np.stack([u,v],axis=-1)
                projection.append({'camera':j,'pixels':int(valid.sum()),'uv_minus_index_median':np.median(error[valid],axis=0).tolist(),
                    'median_residual_max_px':float(np.abs(error[valid]-np.median(error[valid],axis=0)).max()),
                    'integer_error_max_px':float(np.abs(error[valid]).max()),'half_pixel_error_max_px':float(np.abs(error[valid]-.5).max())})
                if i==0:np.savez_compressed(args.output/f'camera-{j}.npz',position=pos,rgb=(camera.get_picture('Color')*255).clip(0,255).astype(np.uint8)[:,:,:3],intrinsic=k,extrinsic=camera.get_extrinsic_matrix())
            cap=task.get_policy_contact_info()
            entities=set(task.scene.entities);contacts=task.scene.get_contacts()
            # Keep old scenes alive to make Python/native address reuse impossible.
            rows[-1].update(seed=seed,projection=projection,contact_count=len(contacts),
                all_contact_bodies_current=all(c.bodies[0].entity in entities and c.bodies[1].entity in entities for c in contacts),
                generation=cap['episode_generation'],states=cap['states'],pending=cap['pending'],
                controller_new_identity=all(task._triarm_contact is not x[2] for x in previous))
            previous.append((task.scene,task.scene.physx_system,task._triarm_contact))
            (args.output/'progress.json').write_text(json.dumps(rows,indent=2));print('RESET_DONE',i,json.dumps(rows[-1]),flush=True)
            session.finish();task.close_env(clear_cache=True)
        (args.output/'result.json').write_text(json.dumps({'rows':rows,'all_pass':resets_pass(rows)},indent=2))
    finally:task.close_env(clear_cache=True)

if __name__=='__main__':main()
