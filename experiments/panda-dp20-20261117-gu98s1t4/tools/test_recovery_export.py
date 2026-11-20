import json
import hashlib
import numpy as np
import pytest
from export_recovery_sessions import export_recovery, recovery_record, verify_model_request, verify_teacher_requests


def test_same_recovery_cannot_be_counted_twice(tmp_path):
    run=tmp_path/'same';run.mkdir();(run/'result.json').write_text(json.dumps(dict(passed=False)))
    with pytest.raises(ValueError,match='Duplicate'):
        export_recovery(tmp_path/'base.json',[run,run],tmp_path/'out',tmp_path)
    assert not (tmp_path/'out').exists()


def model_prefix_fixture(tmp_path):
    target=[.2,.2,.2,.2,.2,.2,.2,1.]*3
    prediction=dict(kind=0,continuous=target+[0.]*24,members=[False]*3,support=[False]*3,copy_pose=[False]*3,copy_grip=[True]*3,duration=100)
    path=tmp_path/'prediction-000000.json';path.write_text(json.dumps(dict(prediction=prediction,observation_step=50)))
    row=dict(index=0,payload=dict(kind='move',action_type='qpos',action=target,holding=[]))
    issued=dict(observation=dict(sim_step=50,contact=dict(gripper_targets={f'arm_{i}':1. for i in range(3)})))
    arrays=dict(control_target=np.zeros(24),ee=np.zeros((3,7)))
    return path,row,issued,arrays,dict(prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_model_prediction_binds_actual_executed_payload(tmp_path):
    path,row,issued,arrays,entry=model_prefix_fixture(tmp_path)
    verify_model_request(tmp_path,row,issued,entry,arrays)


@pytest.mark.parametrize('bad',[None,'held_at_takeover','wrong_payload','wrong_label'])
def test_teacher_origin_is_recomputed_from_bound_public_observation(tmp_path,bad):
    from test_recovery_teacher import reference_candidates,public_failure
    (tmp_path/'decisions').mkdir()
    np.savez(tmp_path/'decisions/decision-000001.npz',control_target=np.zeros(24),ee=np.zeros((3,7)))
    script=reference_candidates();obs=public_failure()
    payload=dict(kind='move',action_type='qpos',action=[.2]*24,holding=[])
    rows=[{},dict(observation_file='decision-000001.npz',payload=payload)]
    ledger=[{},dict(teacher_label='approach_2:3')]
    handoff=dict(model_index=0,reference_start=2,reference_label='approach_2:3')
    if bad=='held_at_takeover':obs['contact']['states']['arm_0']='HELD'
    if bad=='wrong_payload':payload['action'][0]=.7
    if bad=='wrong_label':ledger[1]['teacher_label']='forged_phase'
    args=(tmp_path,script,handoff,rows,[{},dict(observation=obs)],ledger)
    if bad is None:verify_teacher_requests(*args)
    else:
        with pytest.raises(ValueError):verify_teacher_requests(*args)


@pytest.mark.parametrize('bad',['missing','hash','clock','payload'])
def test_unbound_model_prefix_prediction_is_not_exportable(tmp_path,bad):
    path,row,issued,arrays,entry=model_prefix_fixture(tmp_path)
    if bad=='missing':path.unlink()
    if bad=='hash':entry['prediction_sha256']='0'*64
    if bad=='clock':
        data=json.loads(path.read_text());data['observation_step']=49;path.write_text(json.dumps(data))
        entry['prediction_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    if bad=='payload':row['payload']['action'][0]=.3
    with pytest.raises(ValueError):verify_model_request(tmp_path,row,issued,entry,arrays)


def test_failed_recovery_never_creates_training_output(tmp_path):
    run=tmp_path/'failed';run.mkdir();(run/'result.json').write_text(json.dumps(dict(passed=False)))
    with pytest.raises(ValueError):export_recovery(tmp_path/'base.json',[run],tmp_path/'out',tmp_path)
    assert not (tmp_path/'out').exists()


def test_claimed_success_without_evidence_never_creates_training_output(tmp_path):
    run=tmp_path/'unbound';run.mkdir();(run/'result.json').write_text(json.dumps(dict(passed=True)))
    with pytest.raises(ValueError):export_recovery(tmp_path/'base.json',[run],tmp_path/'out',tmp_path)
    assert not (tmp_path/'out').exists()


def test_model_prefix_remains_context_but_never_supervision_or_normalizer_data(tmp_path):
    from policy.robofactory_dp_panda.dataset import DecisionDataset,fit_train_normalizer
    from fine_tune_cached import sampling_weights
    rows=[]
    metadata=dict(instruction='stack',goal_xy_m=[0.,-.08],sim_step=1,sim_time=.004,physics_dt=.004,
                  contact=dict(states={f'arm_{i}':'FREE' for i in range(3)},gripper_targets={f'arm_{i}':1. for i in range(3)},pending=None,release_adjustment=None),previous_result=None,
                  teacher_label='MUST_NOT_REACH_MODEL',reference_index=12)
    for i,positive in enumerate([False,False,True]):
        arrays={k:np.zeros((240,320,3),dtype=np.uint8) for k in ('head_camera','left_camera','right_camera','third_camera')}
        arrays.update(state=np.ones(24)*i,control_target=np.zeros(24),ee=np.zeros((3,7)))
        target=[.2,.2,.2,.2,.2,.2,.2,1.]*3
        payload=dict(kind='move',action_type='qpos',action=target,holding=[])
        if not positive:payload={'invalid_model_request':'not an expert label'}
        row=dict(index=i,payload=payload)
        rows.append(recovery_record(row,dict(observation=metadata),arrays,positive,tmp_path/f'{i}.npz'))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(episodes=[dict(id='r',split='train',records=rows)])))
    dataset=DecisionDataset(manifest,'train')
    assert dataset[2]['obs']['state'][:,0].tolist()==[0.,1.,2.]
    assert dataset[2]['valid'].tolist()==[False,False,True,False,False,False,False,False]
    assert sampling_weights(dataset,'uniform').tolist()==[0.,0.,1.]
    assert fit_train_normalizer(dataset)['action_max'][:7].tolist()==[.2]*7
    assert not any('teacher_label' in r['observation'] or 'reference_index' in r['observation'] for r in rows)
    assert not any(rows[0]['label']['continuous_valid'])
