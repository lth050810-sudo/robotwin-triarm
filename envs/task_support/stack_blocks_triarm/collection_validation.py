"""Read-only command/feedback alignment checks, additional to schema-2 QC."""
import math
from .collection_contract import _require,_vector


def _state(snapshot):
    _require(isinstance(snapshot,dict),'Missing physical state snapshot')
    measured=_vector(snapshot.get('measured',{}).get('vector'),24,'Invalid measured24D state')
    _vector(snapshot.get('targets',{}).get('vector'),24,'Invalid sampled24D target')
    return measured


def validate_dense(value):
    _require(value.get('completed') is True,'Incomplete command recording')
    initial=value['initial'];previous=_state(initial)
    step=initial['step'];time=initial['time']
    _require(type(step) is int and step>=0 and type(time) in (int,float) and math.isfinite(time),'Invalid initial time')
    states={step:(time,previous)}
    controls=value['controls'];frames=value['frames'];samples=value['samples']
    _require(isinstance(controls,list) and bool(controls) and isinstance(frames,list) and bool(frames),'Missing physical control evidence')
    coverage=[0]*len(controls)
    for index,c in enumerate(controls):
        _require(type(c['sequence']) is int and c['sequence']==index and type(c['start_step']) is int
                 and type(c['end_step']) is int and c['end_step']>c['start_step'],'Invalid control interval')
    for row in frames:
        _require(type(row['start_step']) is int and type(row['end_step']) is int
                 and row['start_step']==step and row['end_step']==step+1,'Missing/duplicate physical step')
        start,end=row['start_time'],row['end_time']
        _require(type(start) in (int,float) and type(end) in (int,float) and math.isfinite(start) and math.isfinite(end)
                 and abs(start-time)<1e-9 and abs(end-start-.004)<1e-9,'Physics time mismatch')
        _require(_state(row['before'])==previous,'Before-state differs from previous measured feedback')
        previous=_state(row['after'])
        _require(row.get('rejected') is False,'Rejected physics frame cannot be accepted')
        sequence=row.get('control_sequence')
        if sequence is not None:
            _require(type(sequence) is int and 0<=sequence<len(controls),'Orphan applied command')
            c=controls[sequence]
            _require(c['start_step']<=step<c['end_step'],'Applied command outside its recorded interval')
            coverage[sequence]+=1
        step=row['end_step'];time=end;states[step]=(time,previous)
    _require(all(n==c['end_step']-c['start_step'] for n,c in zip(coverage,controls)),'Command physical interval not fully recorded')
    previous_sample=-1
    for index,sample in enumerate(samples):
        _require(type(sample['frame_index']) is int and sample['frame_index']==index,'Missing sample index')
        sample_step=sample['step'];_require(type(sample_step) is int and sample_step in states and sample_step>previous_sample,'Image sample has no matching physical state')
        expected_time,expected=states[sample_step]
        _require(math.isfinite(sample['time']) and abs(sample['time']-expected_time)<1e-9,'Image time mismatch')
        _require(_state(sample)==expected,'Image measured state mismatch')
        previous_sample=sample_step
    return dict(physical_frames=len(frames),image_samples=len(samples),controls=len(controls),
                start_step=initial['step'],end_step=step,command_type='qpos',joint_action_dim=24)


def validate_physical_binding(value,trace):
    """Match the independent task trace to post-step joint feedback/targets."""
    rows=[r for r in trace if r['step']>value['initial']['step']]
    _require(len(rows)==len(value['frames']),'Physical/command trace length mismatch')
    for frame,row in zip(value['frames'],rows):
        _require(row['step']==frame['end_step'],'Physical/command trace step mismatch')
        _require(len(row['arm_feedback'])==3,'Incomplete three-arm physical feedback')
        for i,arm in enumerate(row['arm_feedback']):
            tracking=arm['tracking']
            for physical,key in (('measured','measured'),('target','targets')):
                _require(tracking[physical]==frame['after'][key]['vector'][8*i:8*i+7],
                         'Physical/command joint '+physical+' mismatch')
    return dict(matched_physical_frames=len(rows))


def validate_raw_samples(cache_dir,value,metadata):
    import json,pickle
    from pathlib import Path
    import numpy as np
    from scripts.robot_identity import validate_metadata
    samples=value['samples'];files=sorted(Path(cache_dir).glob('*.pkl'),key=lambda p:int(p.stem))
    _require(len(files)==len(samples) and len(samples)>=2,'Raw image samples missing')
    for index,(path,sample) in enumerate(zip(files,samples)):
        _require(path.stem==str(index),'Raw frame index mismatch')
        with path.open('rb') as f:frame=pickle.load(f)
        timing=frame['recording']
        _require(timing['schema_version']==2 and timing['sim_step']==sample['step']
                 and timing['sim_time']==sample['time'],'Raw frame time mismatch')
        _require(validate_metadata(json.loads(timing['robot_metadata_json']))==metadata,'Raw robot identity mismatch')
        for raw,key in (('joint_state','measured'),('control_target','targets')):
            actual=np.asarray(frame[raw]['vector'],dtype=float)
            _require(actual.shape==(24,) and np.array_equal(actual,np.asarray(sample[key]['vector'],dtype=float)),'Raw snapshot differs from dense command/feedback evidence')
    return dict(raw_frames=len(files),dense_sample_pairing=True)


def _validate_panda_hdf(path,metadata,samples):
    import json,h5py,numpy as np
    from scripts.robot_identity import validate_metadata
    with h5py.File(path,'r') as f:
        _require(validate_metadata(json.loads(f.attrs['robot_metadata']))==metadata,'HDF5 robot identity mismatch')
        _require(f.attrs.get('recording_schema_version')==2,'Wrong dataset schema')
        _require(f['state'].attrs.get('semantics')=='measured','State is not measured feedback')
        _require(f['action'].attrs.get('joint_semantics')=='next_sampled_drive_target'
                 and bool(f['action'].attrs.get('not_full_control_sequence')),'Ambiguous sampled-action semantics')
        _require(len(f['timing/dt'])==len(samples)-1,'Dataset/sample count mismatch')
        for name,rows in (('state',samples[:-1]),('action',samples[1:])):
            _require(np.array_equal(f['timing/'+name+'_sim_step'][:],[r['step'] for r in rows])
                     and np.array_equal(f['timing/'+name+'_time'][:],[r['time'] for r in rows]),'Dataset/dense time mismatch')
        return dict(transitions=len(samples)-1,joint_action_dim=24,joint_action_type='qpos',
                    state='measured',sampled_action='next_sampled_drive_target',ee_pose='measured_feedback_not_command')


def _validate_panda_language(work,args,path):
    import json,h5py
    from pathlib import Path
    work=Path(work);index=args['now_ep_num'];count=args['language_num']
    _require(type(count) is int and count>0,'Invalid instruction count')
    scene=json.loads((work/'scene_info.json').read_text())['episode_'+str(index)]['info']
    _require(scene=={'{A}':'blue cube','{B}':'red cube','{C}':'green cube'},'Unexpected fixed-task language identities')
    template=json.loads((Path(__file__).resolve().parents[3]/'description/task_instruction/stack_blocks_triarm.json').read_text())
    instructions=json.loads((work/'instruction'/('episode_'+str(index).zfill(7)+'.json')).read_text())
    values={k.strip('{}'):v for k,v in scene.items()}
    for split in ('seen','unseen'):
        allowed={text.format(**values) for text in template[split]};rows=instructions.get(split)
        _require(isinstance(rows,list) and len(rows)==count and all(isinstance(text,str) and text in allowed for text in rows),
                 'Task instruction does not match scene/template')
    with h5py.File(path,'r') as f:
        _require(json.loads(f['instructions'][()])==instructions['seen'],'HDF5 language mismatch')
    return dict(seen=len(instructions['seen']),unseen=len(instructions['unseen']),scene_template_hdf5_matched=True)


def validate_panda_episode(work,args,path,cache_dir):
    """Bind already QC-checked HDF5 to both independently verified physical phases."""
    import gzip,json,pickle
    from pathlib import Path
    from scripts.robot_identity import validate_metadata
    from .collection_artifacts import exclusive_json,file_manifest,verify_files
    work=Path(work);metadata=validate_metadata(args['robot_metadata'])
    cache=work/'_traj_data'/('episode'+str(args['now_ep_num'])+'.pkl')
    with cache.open('rb') as f:contract=pickle.load(f)['panda_stack_v1']
    contract_hash=contract['sha256'];phases={};names=[cache.relative_to(work).as_posix(),Path(path).relative_to(work).as_posix()]
    replay=None
    expected_layout=args.get('layout_metadata')
    if expected_layout is not None:
        from scripts.panda_layout import validate_layout
        validate_layout(expected_layout)
        _require(json.loads((work/'layout.json').read_text())==expected_layout,'Episode layout identity mismatch')
        import h5py
        with h5py.File(path,'r') as f:
            _require(json.loads(f.attrs.get('layout_metadata','null'))==expected_layout,'HDF layout identity mismatch')
            actual_layout=json.loads(f.attrs.get('layout_actual','null'))
        _require(isinstance(actual_layout,dict),'Missing native layout coordinates')
        for raw_file in Path(cache_dir).glob('*.pkl'):
            with raw_file.open('rb') as stream:raw=pickle.load(stream)
            _require(json.loads(raw['recording']['layout_metadata_json'])==expected_layout
                and json.loads(raw['recording']['layout_actual_json'])==actual_layout,'Raw layout mismatch')
        names.append('layout.json')
    for phase in ('planning','replay'):
        directory=work/'panda-evidence'/phase;manifest_path=directory/'phase-manifest.json'
        manifest=json.loads(manifest_path.read_text())
        _require(manifest.get('completed') is True and manifest.get('phase')==phase
                 and manifest.get('post_expert_steps')==250,'Incomplete physical phase')
        verify_files(directory,manifest['artifacts'])
        _require('commands.json.gz' in manifest['artifacts'],'Unbound command recording')
        with gzip.open(directory/'commands.json.gz','rt',encoding='utf-8') as f:value=json.load(f)
        _require(value.get('phase')==phase and validate_metadata(value['robot_metadata'])==metadata,'Command phase/identity mismatch')
        expected=contract_hash if phase=='replay' else None
        _require(value.get('source_contract_sha256')==expected
                 and manifest.get('source_contract_sha256')==expected,'Replay command lineage mismatch')
        if expected_layout is not None:
            _require(value.get('layout')==expected_layout and value.get('actual_layout')==actual_layout,'Command layout mismatch')
            physical=json.loads((directory/'result.json').read_text())
            _require(physical.get('layout')==expected_layout and physical.get('actual_layout')==actual_layout,'Physical layout mismatch')
        phases[phase]=validate_dense(value)
        names.extend((directory/n).relative_to(work).as_posix() for n in ('phase-manifest.json','commands.json.gz'))
        if phase=='replay':replay=value
    raw=validate_raw_samples(cache_dir,replay,metadata)
    hdf=_validate_panda_hdf(path,metadata,replay['samples'])
    language=_validate_panda_language(work,args,path)
    names.extend(['scene_info.json','instruction/episode_'+str(args['now_ep_num']).zfill(7)+'.json'])
    names.extend(p.relative_to(work).as_posix() for p in Path(cache_dir).glob('*.pkl'))
    result=dict(passed=True,format='panda_collection_dataset_v1',robot_metadata=metadata,
                contract_sha256=contract_hash,phases=phases,raw=raw,hdf5=hdf,language=language,artifacts=file_manifest(work,names))
    exclusive_json(work/'panda-data-manifest.json',result)
    return {k:v for k,v in result.items() if k!='artifacts'}
