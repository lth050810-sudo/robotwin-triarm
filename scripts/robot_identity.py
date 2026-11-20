"""Model identity for new Panda records; absence never relabels historical data."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

PANDA='franka_panda_triarm'
MESH_FILES={f'franka_description/meshes/{folder}/{name}.{suffix}'
            for folder,suffix in (('collision','stl'),('visual','glb'))
            for name in [*(f'link{i}' for i in range(8)),'hand','finger']}
MESH_FILES.update({'franka_description/meshes/visual/camera_base.glb',
                   'franka_description/meshes/visual/d435.dae'})


def panda_metadata(args, profile):
    files={}
    directory=Path(args['left_robot_file']).resolve()
    dependencies={'panda.urdf','panda.srdf','collision_franka.yml','curobo_tmp.yml','config.yml'}
    for mesh in ET.parse(directory/'panda.urdf').getroot().iter('mesh'):
        path=(directory/mesh.attrib['filename']).resolve()
        if not path.is_relative_to(directory):raise ValueError('Panda mesh outside bound asset directory')
        dependencies.add(path.relative_to(directory).as_posix())
    for name in sorted(dependencies):
        files[name]=hashlib.sha256((directory/name).read_bytes()).hexdigest()
    def canonical(value):
        if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
        if isinstance(value,list):return [canonical(v) for v in value]
        if isinstance(value,str) and Path(value).is_absolute():
            path=Path(value).resolve()
            if path.is_relative_to(directory):return '${PANDA_ASSET}/'+path.relative_to(directory).as_posix()
        return value
    # Snapshot the resolved inputs before TriArmRobot creates temporary planner
    # files. Joint gains, transforms and frame offsets affect execution too.
    configs=[canonical(args[s+'_embodiment_config']) for s in ('left','right','third')]
    configuration=json.dumps(dict(robots=args['robots'],profile=profile,execution_configs=configs),sort_keys=True,separators=(',',':'),allow_nan=False)
    return dict(version=2,embodiment=PANDA,arm_ids=['arm_0','arm_1','arm_2'],arm_joint_dims=[7,7,7],
                joint_names=[list(args[s+'_embodiment_config']['arm_joints_name'][0]) for s in ('left','right','third')],
                joint_action_dim=24,joint_action_type='qpos',ee_state_semantics='measured_pose_not_command',
                config_sha256=hashlib.sha256(configuration.encode()).hexdigest(),asset_sha256=files)


def validate_metadata(meta):
    if (type(meta) is not dict or type(meta.get('version')) is not int or meta['version'] not in (1,2) or meta.get('embodiment')!=PANDA
            or meta.get('arm_ids')!=['arm_0','arm_1','arm_2'] or meta.get('arm_joint_dims')!=[7,7,7]
            or meta.get('joint_action_dim')!=24 or meta.get('joint_action_type')!='qpos'
            or meta.get('ee_state_semantics')!='measured_pose_not_command'
            or meta.get('joint_names')!=[[f'panda_joint{i}' for i in range(1,8)]]*3):
        raise ValueError('Unsupported Panda recording identity or layout')
    assets=meta.get('asset_sha256')
    required={'panda.urdf','panda.srdf','collision_franka.yml','curobo_tmp.yml'}
    if type(assets) is not dict:
        raise ValueError('Missing Panda asset identity')
    if meta['version']==1:
        if set(assets)!=required:raise ValueError('Missing Panda asset identity')
    elif (not (required|{'config.yml'}|MESH_FILES)<=set(assets)
            or any(not isinstance(n,str) or Path(n).is_absolute() or '..' in Path(n).parts for n in assets)):
        raise ValueError('Incomplete Panda execution asset identity')
    for value in [meta.get('config_sha256'),*assets.values()]:
        if type(value) is not str or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid Panda identity fingerprint')
    return meta
