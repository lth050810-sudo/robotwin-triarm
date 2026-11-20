"""Offline fixed-client commands from validated Panda expert drive targets.
No task object or expert call is used during policy execution.
"""
from itertools import groupby
import math

def validate_reference_identity(reference_result,runtime_metadata):
    from scripts.robot_identity import validate_metadata
    expected=validate_metadata(runtime_metadata)
    actual=reference_result.get('resolved_config',{}).get('robot_metadata')
    if validate_metadata(actual)!=expected:
        raise ValueError('Fixed-client reference robot/config/assets differ from runtime')


def build_script(rows,reference_result,*,stride=100,stage='full'):
    if type(stride) is not int or stride<=0 or stage not in ('grasp','full'):
        raise ValueError('Invalid fixed script selection')
    if not reference_result.get('finalized') or not reference_result.get('full_task_passed'):raise ValueError('Reference must be a completed Panda expert task')
    if reference_result['resolved_config']['robot_metadata']['embodiment']!='franka_panda_triarm':raise ValueError('Reference model is not Panda')
    grasped_step=next(row['step'] for row in reference_result['stages'] if row['label']=='all_grasped')
    release_start={int(e['arm'][-1]):e['step'] for e in reversed(reference_result['contact_events']) if e['event']=='factory_release_approach'}
    phases=['preopening','approach_0','approach_1','approach_2','open_centering']
    scales=[[0.,.04]]*3
    script=[]
    for phase in phases:
        group=[r for r in rows if r['phase']==phase]
        selected=group[stride-1::stride]
        if not selected or selected[-1] is not group[-1]:selected.append(group[-1])
        for r in selected:
            action=[]
            for i in range(3):
                target=r['arm_feedback'][i]['tracking']['target']
                if len(target)!=7:raise ValueError('Reference is not seven-joint Panda data')
                action.extend(target)
                action.append(min(1.,max(0.,(r['jaws'][i]['targets'][0]-scales[i][0])/(scales[i][1]-scales[i][0]))))
            script.append(dict(kind='move',action_type='qpos',action=action,holding=[],label=f"{phase}:{r['step']}"))
    for j in range(3):
        script.append(dict(kind='contact',duration_steps=100,
            requests=[dict(arm=f'arm_{i}',object=f'block_{i}',op='begin_close' if j==0 else 'continue_close') for i in range(3)],label=f'close_chunk_{j}'))
    
    if stage=='full':
        supports=set()
        for (phase,keys),group in groupby([r for r in rows if r['step']>grasped_step],key=lambda r:(r['phase'],tuple(r['control_keys']))):
            group=list(group)
            if phase=='sync_secure':
                script.append(dict(kind='contact',duration_steps=200,requests=[dict(arm=f'arm_{i}',object=f'block_{i}',op='hold') for i in range(3)],label='secure_hold'))
                continue
            if phase.startswith('place_'):
                index=int(phase[-1]);supports.add(index)
                if keys==(('left','right','third')[index]+'_gripper',):
                    for chunk in range(3):
                        script.append(dict(kind='contact',duration_steps=100,requests=[dict(arm=f'arm_{index}',object=f'block_{index}',op='begin_release' if chunk==0 else 'continue_release',support='table' if index==0 else f'block_{index-1}')],label=f'release_{index}_{chunk}'))
                    continue
            if phase=='top_transfer':supports.add(2)
            if phase.startswith('place_'):
                group=[r for r in group if r['step']<=release_start[int(phase[-1])]]
                if not group:continue
            selected=group[stride-1::stride]
            if not selected or selected[-1] is not group[-1]:selected.append(group[-1])
            for r in selected:
                action=[]
                for i in range(3):
                    target=r['arm_feedback'][i]['tracking']['target']
                    if len(target)!=7:raise ValueError('Reference is not seven-joint Panda data')
                    action.extend(target)
                    action.append(min(1.,max(0.,(r['jaws'][i]['targets'][0]-scales[i][0])/(scales[i][1]-scales[i][0]))))
                script.append(dict(kind='move',action_type='qpos',action=action,holding=[],support_arms=sorted(supports),label=f"{phase}:{r['step']}"))
    if stage=='full':
        releases=[p['requests'][0]['arm'] for p in script if p['kind']=='contact' and p['requests'][0]['op']=='begin_release']
        if releases!=['arm_0','arm_1','arm_2'] or not any(p['label'].startswith('withdraw_2:') for p in script):
            raise ValueError('Incomplete reference release/withdrawal commands')
    for packet in script:
        if packet['kind']=='move' and (len(packet['action'])!=24 or not all(math.isfinite(v) for v in packet['action'])):
            raise ValueError('Invalid reference command values')
    return script,scales
