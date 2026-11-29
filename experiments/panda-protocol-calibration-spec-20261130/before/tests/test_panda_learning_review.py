"""Regression for the three final read-only review findings."""
import unittest,tempfile,json,hashlib,copy,math
from pathlib import Path
import numpy as np
from scripts import panda_learning as learning
from scripts.experiment_acceptance import assess
from test_panda_learning import capability,raw

class PublicTask:
    STACK_XY=(.003,-.084)
    def __init__(self):self._sim_step=10;self._sim_time=.04;self.seq=0;self.last_action_result=None;self.early=False
    def get_obs(self):
        r=raw();r['recording'].update(sim_step=self._sim_step,sim_time=self._sim_time);return r
    def get_policy_contact_info(self):return dict(capability(),next_sequence=self.seq)
    def take_action(self,p):
        if self.early:return False
        self.seq+=1;self._sim_step+=50;self._sim_time+=.2
        self.last_action_result=dict(accepted=True,executed_steps=50,sim_step=self._sim_step,sim_time=self._sim_time,safety_abort=False,reason=None)
        return True
    def policy_check_success(self):return True
BODY=dict(kind='move',action_type='qpos',action=[0.,0.,0.,0.,0.,0.,0.,1.]*3,holding=[])
def new_session(root):
    t=PublicTask();s=learning.DecisionSession(t,root,instruction='stack',label_source='scripted_teacher',provenance={'test':'semantic_validator'})
    for _ in range(2):s.observe();s.step(copy.deepcopy(BODY))
    s.finish();return s
def rewrite(root,name,value):
    p=root/name;p.write_text(json.dumps(value))
    m=json.loads((root/'manifest.json').read_text());m['artifacts'][name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (root/'manifest.json').write_text(json.dumps(m))
class ReviewBoundaryTests(unittest.TestCase):
    def test_nested_reason_cannot_leak_geometry_or_fingerprint(self):
        fb=dict(accepted=False,executed_steps=0,reason=dict(reason='COLLISION',input_sha256='secret_hash',
            snapshot_version=[123,20],collision={'pair':['hidden_link','block_0'],'sample_position':[.2,.3,.4]}))
        obs=learning.observation(raw(),'stack',capability(),fb)
        encoded=json.dumps(obs['previous_result'])
        for secret in ('secret_hash','snapshot_version','hidden_link','sample_position'):
            self.assertNotIn(secret,encoded)
    def test_release_gap_has_explicit_safe_semantics(self):
        obs=learning.observation(raw(),'stack',capability(),dict(accepted=False,reason='Release needs client approach: gap_m=0.0012'))
        self.assertEqual(obs['previous_result']['reason'],dict(code='release_approach_required',gap_m=.0012))
    def test_duplicate_sequence_cannot_pass_even_with_updated_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            s=new_session(Path(d)/'new')
            row=json.loads((s.root/'decision-000001.json').read_text());req=json.loads((s.root/'decision-000001-request.json').read_text())
            row['request']['sequence']=0;req['request']['sequence']=0
            rewrite(s.root,'decision-000001.json',row);rewrite(s.root,'decision-000001-request.json',req)
            with self.assertRaises(ValueError):learning.validate_decisions(s.root,require_full=True)
    def test_disconnected_time_chain_cannot_pass(self):
        with tempfile.TemporaryDirectory() as d:
            s=new_session(Path(d)/'new')
            row=json.loads((s.root/'decision-000001.json').read_text());req=json.loads((s.root/'decision-000001-request.json').read_text())
            row['observation_time']+=1.;row['end_time']+=1.;row['feedback']['sim_time']+=1.;req['observation']['sim_time']+=1.
            rewrite(s.root,'decision-000001.json',row);rewrite(s.root,'decision-000001-request.json',req)
            with self.assertRaises(ValueError):learning.validate_decisions(s.root,require_full=True)
    def test_nonfinite_dt_and_feedback_clock_cannot_pass(self):
        for variant in ('dt','feedback'):
            with self.subTest(variant=variant),tempfile.TemporaryDirectory() as d:
                s=new_session(Path(d)/'new')
                row=json.loads((s.root/'decision-000001.json').read_text());req=json.loads((s.root/'decision-000001-request.json').read_text())
                if variant=='dt':req['observation']['physics_dt']=float('nan')
                else:row['feedback']['sim_time']=99.
                rewrite(s.root,'decision-000001.json',row);rewrite(s.root,'decision-000001-request.json',req)
                with self.assertRaises(ValueError):learning.validate_decisions(s.root,require_full=True)
    def test_noncalibrated_observation_clock_is_refused(self):
        r=raw();r['recording']['physics_dt']=.005
        with self.assertRaises(ValueError):learning.observation(r,'stack',capability(),None)
    def test_terminal_early_return_does_not_reuse_previous_success_feedback(self):
        with tempfile.TemporaryDirectory() as d:
            t=PublicTask();s=learning.DecisionSession(t,Path(d)/'new',instruction='stack',label_source='scripted_teacher',provenance={'test':True})
            s.observe();s.step(copy.deepcopy(BODY));t.early=True
            s.observe();self.assertFalse(s.step(copy.deepcopy(BODY)));s.finish()
            try:proof=learning.validate_decisions(s.root)
            except ValueError as error:self.fail('Valid terminal rejection reused stale feedback: '+str(error))
            self.assertEqual(proof['positive_labels'],1)
            row=json.loads((s.root/'decision-000001.json').read_text());self.assertIsNone(row['feedback'])
    def test_missing_qc_is_not_observed_qc_failure(self):
        run=dict(passed=False,source_unchanged=True,episodes=[dict(passed=False,phases={'planning':dict(passed=False,error='planning rejected')})])
        timing=dict(current_budget_s=.1,current_returns=dict(calls=1,rejected=0,outliers=[]))
        a=assess(run,timing)
        self.assertIn('physical_task_failed',a['failures'])
        self.assertIn('physical_task_not_run',a['failures'])
        self.assertIn('data_verification_not_run',a['failures'])
        self.assertNotIn('data_verification_failed',a['failures'])
    def test_missing_success_evidence_is_distinct_from_failed_evidence(self):
        run=dict(passed=True,source_unchanged=True,episodes=[dict(passed=True,phases={'planning':dict(passed=True),'replay':dict(passed=True)})])
        timing=dict(current_budget_s=.1,current_returns=dict(calls=1,rejected=0,outliers=[]))
        a=assess(run,timing)
        self.assertIn('data_verification_missing',a['failures'])
        self.assertNotIn('data_verification_failed',a['failures'])
    def test_actual_hdf_verification_failure_has_explicit_stage(self):
        import h5py
        from test_collection_pipeline import FakeTask
        from scripts.collection_pipeline import run_fixed_collection
        class BrokenHdf(FakeTask):
            def merge_pkl_to_hdf5_video(self,instructions):
                super().merge_pkl_to_hdf5_video(instructions)
                p=Path(self.save_dir)/'data'/f'episode_{self.ep_num:07d}.hdf5'
                with h5py.File(p,'r+') as f:f['timing/state_time'][0]=float('nan')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'new'
            with self.assertRaises(ValueError):
                run_fixed_collection(BrokenHdf(),dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6],task_name='fake',save_freq=15),
                                     [0],root,instruction_builder=lambda *a:{'seen':['stack']})
            r=json.loads((root/'run.json').read_text())['episodes'][0]
            self.assertEqual(r.get('data_checks',{}).get('hdf5'),'failed')
            self.assertEqual(r.get('data_checks',{}).get('raw'),'not_run')
if __name__=='__main__':unittest.main()
