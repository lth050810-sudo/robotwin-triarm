"""Export only independently validated, complete public teacher sessions."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from .codec import encode_payload

CAMERAS=('head_camera','left_camera','right_camera','third_camera')
META=('instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result')

def _plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)

def export_sessions(session_dirs,output_dir,validator_python='/root/robotwin-runtime-20261024/venv/bin/python'):
    roots=[Path(p).resolve() for p in session_dirs]
    for root in roots:
        result=json.loads((root.parent/'result.json').read_text())
        if result.get('passed') is not True:raise ValueError('Teacher comprehensive acceptance did not pass')
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=False)
    episodes=[];source_root=Path(__file__).resolve().parents[2]
    for root in roots:
        check=subprocess.run([validator_python,'-B','-m','scripts.panda_learning',str(root),'--require-full'],cwd=source_root,capture_output=True,text=True)
        (output/(root.parent.name+'-validation.txt')).write_text(check.stdout+'\n'+check.stderr)
        if check.returncode:raise ValueError('Full source validation failed: '+str(root))
        validated=json.loads(check.stdout)
        if validated.get('passed') is not True:raise ValueError('Missing positive validation result')
        source_manifest=json.loads((root/'manifest.json').read_text())
        episode=dict(id=root.parent.name,split='train',source_manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),validation=validated,records=[])
        destination=output/root.parent.name;destination.mkdir()
        for i in range(source_manifest['decisions']):
            stem=f'decision-{i:06d}'
            row=json.loads((root/(stem+'.json')).read_text());issued=json.loads((root/(stem+'-request.json')).read_text())
            metadata={key:issued['observation'][key] for key in META}
            # Nested public feedback was sanitized by DecisionSession; never use row.feedback.
            with np.load(root/(stem+'.npz'),allow_pickle=False) as f:
                arrays={key:f[key].copy() for key in (*CAMERAS,'state','control_target','ee')}
            for camera in CAMERAS:
                if arrays[camera].dtype!=np.uint8 or arrays[camera].shape!=(240,320,3):raise ValueError('Unexpected camera data')
            target=destination/(stem+'.npz')
            with target.open('xb') as f:np.savez_compressed(f,**arrays)
            public_obs=dict(metadata,control_target=arrays['control_target'],ee=arrays['ee'])
            label=encode_payload(row['payload'],public_obs)
            if not row['positive_label']:
                # Refusals are context events, never action targets or diffusion conditions.
                label=dict(kind=0,continuous=np.zeros(48),continuous_valid=np.zeros(48,dtype=bool),members=np.zeros(3,dtype=bool),support=np.zeros(3,dtype=bool),copy_pose=np.zeros(3,dtype=bool),copy_grip=np.zeros(3,dtype=bool),duration=0)
            episode['records'].append(dict(observation_file=str(target),observation_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),observation=metadata,positive_label=row['positive_label'],label=label,source_decision=i))
        episodes.append(episode)
    manifest=output/'manifest.json'
    with manifest.open('x') as f:json.dump(dict(schema='panda_dp_events_v1',scope='development_overfit_not_generalization',episodes=episodes),f,default=_plain,allow_nan=False)
    return manifest

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('sessions',nargs='+');args=p.parse_args()
    print(export_sessions(args.sessions,args.output))
