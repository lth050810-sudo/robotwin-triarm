import unittest, importlib.util, tempfile, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def capability():
    return dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',arm_joint_dims=[7,7,7],
                episode_generation='episode-A',next_sequence=0,states={'arm_0':'FREE','arm_1':'FREE','arm_2':'FREE'},
                gripper_targets={'arm_0':1.,'arm_1':1.,'arm_2':1.},pending=None,release_adjustment=None)
def raw():
    return dict(observation={'head_camera':{'rgb':np.zeros((2,3,3),dtype=np.uint8)}},
                joint_state={'vector':np.arange(24,dtype=float)},control_target={'vector':np.arange(24,dtype=float)},
                ee_state={s+'_endpose':[0.,0.,1.,1.,0.,0.,0.] for s in ('left','right','arm_2')},
                recording={'schema_version':2,'sim_step':10,'sim_time':.04,'physics_dt':.004},
                task_stages=['secret'],object_pose='privileged',endpose={'left_endpose':[9]*7})
class LearningTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.panda_learning'),'Missing independent learning adapter')
        from scripts import panda_learning
        return panda_learning
    def test_allowlist_does_not_leak_expert_or_use_command_as_state(self):
        m=self.module();r=raw();r['control_target']['vector'][:]=99
        o=m.observation(r,'stack blue red green',capability(),None)
        self.assertEqual(o['state'][3],3.)
        self.assertNotIn('task_stages',o);self.assertNotIn('object_pose',o)
        self.assertEqual(o['ee'][0][2],1.)
    def test_exact_labels_are_public_payloads_and_dynamic_headers_only(self):
        m=self.module();body=dict(kind='move',action_type='qpos',action=[0.,0.,0.,0.,0.,0.,0.,1.]*3,holding=[])
        packet=m.packet(body,capability());self.assertEqual(packet['action'],body['action']);self.assertEqual(packet['sequence'],0)
        for op in ('begin_close','continue_close','hold','continue_hold','begin_release','continue_release'):
            req=dict(arm='arm_0',object='block_0',op=op)
            if 'release' in op:req['support']='table'
            p=m.packet(dict(kind='contact',duration_steps=20,requests=[req]),capability())
            self.assertEqual(p['requests'][0]['op'],op)
        with self.assertRaises(ValueError):m.packet(dict(body,expert_phase='place_2'),capability())
    def test_legacy_and_feedback_are_not_silently_promoted_to_labels(self):
        m=self.module()
        with self.assertRaises(ValueError):m.packet({'state':[0]*24},capability())
        r=raw();del r['joint_state']
        with self.assertRaises(ValueError):m.observation(r,'stack',capability(),None)
    def test_session_records_exact_pre_observation_zero_step_rejection_and_reset(self):
        m=self.module()
        class Task:
            STACK_XY=(.003,-.084)
            _sim_step=10;_sim_time=.04;last_action_result=None
            def get_obs(self):return raw()
            def get_policy_contact_info(self):return dict(capability(),next_sequence=getattr(self,'_seq',0))
            def take_action(self,p):
                self._seq=getattr(self,'_seq',0)+1
                self.last_action_result=dict(accepted=False,executed_steps=0,sim_step=10,sim_time=.04,safety_abort=False,reason='Not at grasp')
                return False
            def policy_check_success(self):return False
            def play_once(self):raise AssertionError('expert called')
        with tempfile.TemporaryDirectory() as d:
            t=Task();s=m.DecisionSession(t,Path(d)/'new',instruction='stack',label_source='interface_probe',provenance={'test':True})
            s.observe();self.assertFalse(s.step(dict(kind='contact',duration_steps=1,requests=[dict(arm='arm_0',object='block_0',op='begin_close')])))
            row=json.loads((s.root/'decision-000000.json').read_text())
            self.assertEqual(row['observation_step'],10);self.assertEqual(row['end_step'],10);self.assertFalse(row['positive_label'])
            s.observe();t.get_policy_contact_info=lambda:dict(capability(),episode_generation='new')
            with self.assertRaises(ValueError):s.step(dict(kind='contact',duration_steps=1,requests=[dict(arm='arm_0',object='block_0',op='begin_close')]))
    def test_decision_requires_fresh_observation_and_finite_state(self):
        m=self.module();r=raw();r['joint_state']['vector'][0]=float('nan')
        with self.assertRaises(ValueError):m.observation(r,'stack',capability(),None)
        with self.assertRaises(ValueError):m.packet(dict(kind='move',action_type='qpos',action=[0]*23,holding=[]),capability())

    def test_positive_decision_saved_then_detects_artifact_tamper(self):
        m=self.module()
        class Task:
            STACK_XY=(.003,-.084)
            _sim_step=10;_sim_time=.04;last_action_result=None
            def get_obs(self):return raw()
            def get_policy_contact_info(self):return dict(capability(),next_sequence=getattr(self,'_seq',0))
            def take_action(self,p):
                self._seq=getattr(self,'_seq',0)+1
                self._sim_step=60;self._sim_time=.24
                self.last_action_result=dict(accepted=True,executed_steps=50,sim_step=60,sim_time=.24,safety_abort=False,reason=None)
                return True
            def policy_check_success(self):return True
        with tempfile.TemporaryDirectory() as d:
            s=m.DecisionSession(Task(),Path(d)/'new',instruction='stack',label_source='scripted_teacher',provenance={'test':True})
            with self.assertRaises(ValueError):s.step({})
            observed=s.observe();self.assertEqual(observed.get('goal_xy_m'),[.003,-.084])
            s.step(dict(kind='move',action_type='qpos',action=[0.,0.,0.,0.,0.,0.,0.,1.]*3,holding=[]))
            s.finish()
            self.assertTrue(hasattr(m,'validate_decisions'),'Missing label integrity validator')
            result=m.validate_decisions(s.root,require_full=True)
            self.assertEqual(result['positive_labels'],1)
            p=s.root/'decision-000000.npz';p.write_bytes(p.read_bytes()+b'tamper')
            with self.assertRaises(ValueError):m.validate_decisions(s.root)

if __name__=='__main__':unittest.main()
