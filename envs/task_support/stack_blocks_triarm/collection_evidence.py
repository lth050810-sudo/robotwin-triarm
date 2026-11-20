"""Independent full-expert proof and exclusive collection phase bundles."""
from copy import deepcopy
from pathlib import Path
import hashlib
from .collection_contract import plain
from .collection_artifacts import exclusive_json,exclusive_gzip_json,file_manifest,verify_files
from .collection_validation import validate_dense,validate_physical_binding

ROOT=Path(__file__).resolve().parents[3]


def make_physical_report(task):
    from sapien.physx import PhysxRigidDynamicComponent
    j=task._collection_journal;c=task._triarm_contact;config=task.scene.physx_system.get_config()
    physics=dict(dt=float(task.scene.get_timestep()),table_z=.740+task.table_z_bias,
                 goal_xy=list(task.STACK_XY),scene={k:bool(getattr(config,k)) for k in ('enable_pcm','enable_tgs')},cubes=[],fingers=[])
    for i in range(3):
        body=getattr(task,'block_'+str(i)).actor.find_component_by_type(PhysxRigidDynamicComponent)
        physics['cubes'].append(dict(mass=body.mass,inertia=body.inertia.tolist(),half_size=body.collision_shapes[0].half_size.tolist()))
        e=next(e for e in c.entries.values() if e['index']==i)
        physics['fingers'].append([dict(mass=f.mass,shapes=[dict(
            static_friction=s.physical_material.static_friction,dynamic_friction=s.physical_material.dynamic_friction,
            restitution=s.physical_material.restitution,contact_offset=s.contact_offset,rest_offset=s.rest_offset)
            for s in f.collision_shapes]) for f in e['fingers']])
    passed=bool(task.expert_completed and task.plan_success and not task.safety_abort and task.check_success())
    steps={r['step'] for r in task.factory_trace[-125:]}
    return plain(dict(seed=j.args['seed'],task='stack_blocks_triarm',stop_after='full',passed=passed,
        physical_passed=passed,full_task_passed=passed,finalized=True,task_success_predicate=passed,actual_stack_levels=3,
        scope='Full expert segment of formal collection; whole phase also requires the subsequent250steps and data checks',
        parameters=task.factory_spec.parameters(),contact_profile=deepcopy(task._contact_profile),physical_parameters=physics,
        actual_lifts_m=deepcopy(task.actual_lifts_m),stages=deepcopy(task.task_stages),contact_events=deepcopy(c.events),
        released_observation=deepcopy([r for r in task.factory_observation if r['step'] in steps]),
        source_sha256=deepcopy(j.runtime),
        **({} if getattr(task,'layout_metadata',None) is None else
           dict(layout=deepcopy(task.layout_metadata),actual_layout=deepcopy(task.layout_actual)))))


def validate_physics(report,trace):
    from .verification import verify_evidence
    return verify_evidence(report,trace)


def write_physical_bundle(task,report,trace):
    directory=task._collection_directory
    for name,expected in report['source_sha256'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid source identity path')
        data=(ROOT/relative).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Source changed during collection expert')
        destination=directory/'source'/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as f:f.write(data)
    exclusive_gzip_json(directory/'physical_trace.json.gz',trace)
    exclusive_json(directory/'result.json',report)
    exclusive_json(directory/'factory_stack.camera.json',task.video_metadata)
    from .verification import verify_directory
    proof=verify_directory(directory)
    # The parent episode is atomically renamed out of pending after data QC.
    # Keep the saved bundle self-contained under that publication rename.
    proof=dict(proof,path='.',path_scope='relative_to_phase_bundle')
    exclusive_json(directory/'independent-physical.json',proof)
    return proof


def finish_expert_segment(task):
    j=task._collection_journal;j.assert_finished()
    report=make_physical_report(task);trace=task.factory_trace[:]
    validate_physics(report,trace)
    task.finish_video();task.video_path=None
    report['video_frames']=task.video_frames
    proof=write_physical_bundle(task,report,trace)
    j.physical_proof=proof;j.expert_end_step=task._sim_step;j.expert_trace_length=len(trace);j.completed=True


def command_recording(task,completed):
    j=task._collection_journal
    return dict(format='panda_applied_commands_v1',completed=bool(completed),
        phase='planning' if task.need_plan else 'replay',robot_metadata=deepcopy(task.robot_metadata),
        semantics=dict(before='applied_drive_targets_immediately_before_physics',after='measured_feedback_and_current_targets_after_guard',
                       sampled_action='next_sampled_drive_target_not_a_continuous_control_stream',ee_pose='measured_feedback_not_command'),
        source_contract_sha256=j.source_contract_sha256,initial=j.steps.initial,frames=j.steps.frames,samples=j.steps.samples,
        controls=j.controls,planned_calls=j.planned_calls,adaptive_calls=j.adaptive_calls,lineage=j.lineage,
        failures=j.failures,pending_pre_physics=j.steps.pending,
        **({} if getattr(task,'layout_metadata',None) is None else
           dict(layout=deepcopy(task.layout_metadata),actual_layout=deepcopy(task.layout_actual))))


def finalize_phase(task):
    j=task._collection_journal;j.assert_finished()
    if not j.completed or j.physical_proof is None:raise ValueError('Missing independent full-expert proof')
    if task._sim_step-j.expert_end_step!=250:raise ValueError('Require the original250post-expert physical steps')
    if not task.check_success() or task.safety_abort:raise ValueError('Post-expert task state failed')
    recording=command_recording(task,True);validation=validate_dense(recording)
    binding=validate_physical_binding(recording,task.factory_trace)
    directory=task._collection_directory
    exclusive_gzip_json(directory/'commands.json.gz',recording)
    exclusive_gzip_json(directory/'post-expert-physical-trace.json.gz',task.factory_trace[j.expert_trace_length:])
    names=[p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()]
    manifest=file_manifest(directory,names);verify_files(directory,manifest)
    result=dict(completed=True,phase=recording['phase'],source_contract_sha256=j.source_contract_sha256,
                dense_validation=validation,physical_binding=binding,physical_proof=j.physical_proof,post_expert_steps=250,artifacts=manifest)
    exclusive_json(directory/'phase-manifest.json',result)
    j.phase_finalized=True
    return result


def save_failure(task,error):
    j=getattr(task,'_collection_journal',None)
    if j is None:return None
    directory=task._collection_directory
    payload=command_recording(task,False);payload['error']=str(error)
    exclusive_gzip_json(directory/'failed-commands.json.gz',payload)
    exclusive_gzip_json(directory/'failed-physical-trace.json.gz',getattr(task,'factory_trace',[]))
    return dict(completed=False,directory=str(directory),error=str(error))
