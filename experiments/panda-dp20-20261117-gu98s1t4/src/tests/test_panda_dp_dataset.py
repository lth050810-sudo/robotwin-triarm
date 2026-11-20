import importlib
import json
from pathlib import Path
import numpy as np
import pytest

def module():
    try:return importlib.import_module('policy.robofactory_dp_panda.dataset')
    except ModuleNotFoundError:pytest.fail('Event dataset not implemented')

def make_episode(tmp_path,name,n):
    path=tmp_path/name;path.mkdir()
    records=[]
    for i in range(n):
        np.savez(path/f'{i}.npz',head_camera=np.full((2,2,3),i,dtype=np.uint8),state=np.full(24,i),control_target=np.full(24,i+10),ee=np.zeros((3,7)))
        records.append(dict(observation_file=str(path/f'{i}.npz'),positive_label=i!=1,observation=dict(goal_xy_m=[0.,-.08],sim_step=i*50),label=dict(kind=0,continuous=[float(i)]*48,continuous_valid=[True]*24+[False]*24,members=[False]*3,support=[False]*3,duration=0)))
    return dict(id=name,split='train',records=records)

def test_event_windows_keep_rejection_and_do_not_cross_episodes(tmp_path):
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(episodes=[make_episode(tmp_path,'a',4),make_episode(tmp_path,'b',3)])))
    d=module().DecisionDataset(manifest,'train')
    assert len(d)==7
    w=d[2]
    assert w['event_ids'].tolist()==[0,1,2,3,3,3,3,3]
    assert w['valid'].tolist()==[True,False,True,True,False,False,False,False]
    assert w['obs']['state'][:,0].tolist()==[0,1,2]
    assert w['obs']['control_target'][:,0].tolist()==[10,11,12]
    assert d[4]['obs']['state'][:,0].tolist()==[0,0,0]

def test_normalizer_excludes_rejected_and_inactive_fields(tmp_path):
    episode=make_episode(tmp_path,'a',3)
    episode['records'][1]['label']['continuous']=[10000.]*48
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(episodes=[episode])))
    d=module().DecisionDataset(manifest,'train')
    norm=module().fit_train_normalizer(d)
    assert norm['action_max'][:24].tolist()==[2.]*24
    assert norm['action_max'][24:].tolist()==[0.]*24
    assert np.isfinite(norm['action_scale']).all()

def test_validation_cannot_fit_training_normalizer(tmp_path):
    episode=make_episode(tmp_path,'a',3);episode['split']='validation'
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(episodes=[episode])))
    with pytest.raises(ValueError):module().fit_train_normalizer(module().DecisionDataset(manifest,'validation'))

def test_export_rejects_unverified_session(tmp_path):
    try:e=importlib.import_module('policy.robofactory_dp_panda.export')
    except ModuleNotFoundError:pytest.fail('Verified export not implemented')
    source=tmp_path/'bad';source.mkdir()
    with pytest.raises((ValueError,FileNotFoundError)):
        e.export_sessions([source],tmp_path/'out')
