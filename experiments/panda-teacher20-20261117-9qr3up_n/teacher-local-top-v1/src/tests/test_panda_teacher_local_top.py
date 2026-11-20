import copy,unittest
import numpy as np
from types import SimpleNamespace as NS
from unittest.mock import patch
from panda_teacher_local_top import validate_joint_chord,annotate_local_top,LocalTopGeometry
from panda_scripted_teacher import ScriptedTeacher

def chord():
    start=np.eye(4);start[2,3]=1.;obj=np.eye(4);obj[2,3]=.86625
    delta=np.array([0.,0.,-.00105]);anchors=np.repeat(start[None],101,axis=0)
    anchors[:,2,3]+=np.linspace(0,1,101)*delta[2]
    return dict(q_start=np.zeros(7),q_end=np.ones(7)*.001,anchors=anchors,
                measured_anchor=start,object_matrix=obj,delta=delta,support_height=.84)

def templates():
    result=[]
    for i in range(3):
        result.append(dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=list(range(i+1)),label=f'place_{i}:10'))
        result.append(dict(kind='contact',duration_steps=100,label=f'release_{i}_0',requests=[dict(op='begin_release',arm=f'arm_{i}',object=f'block_{i}',support='table' if i==0 else f'block_{i-1}')]))
    return result

class LocalTopTests(unittest.TestCase):
    def test_small_straight_joint_corridor_preserves_clearance(self):
        proof=validate_joint_chord(**chord())
        self.assertAlmostEqual(proof['minimum_predicted_gap_m'],.0002)
        self.assertLess(proof['maximum_translation_error_m'],1e-12)
    def test_endpoint_nearness_does_not_accept_interior_upward_excursion(self):
        data=chord();data['anchors'][50,2,3]+=.02
        with self.assertRaises(ValueError):validate_joint_chord(**data)
    def test_branch_nonfinite_endpoint_or_rotation_deviation_fail(self):
        for mutate in (lambda d:d['q_end'].__setitem__(0,.06),lambda d:d['anchors'].__setitem__((10,0,3),float('nan')),
                       lambda d:d['anchors'].__setitem__((-1,0,3),.001),
                       lambda d:d['anchors'].__setitem__((50,0,0),.5)):
            data=chord();mutate(data)
            with self.assertRaises(ValueError):validate_joint_chord(**data)
    def test_target_cannot_predict_support_penetration(self):
        data=chord();data['support_height']=.84025
        with self.assertRaises(ValueError):validate_joint_chord(**data)
    def test_only_top_last_nominal_target_is_annotated(self):
        before=templates();after,proof=annotate_local_top(before,2026111710)
        self.assertEqual([i for i,p in enumerate(after) if '_teacher_final_descent' in p],[4])
        self.assertEqual(after[:4],before[:4]);self.assertEqual(after[5:],before[5:])
        self.assertEqual([p['index'] for p in proof],[2])
        with self.assertRaises(ValueError):annotate_local_top(before,2026111711)
    def test_teacher_keeps_original_companions_and_old_release_budget(self):
        script,_=annotate_local_top(templates(),2026111710)
        class Provider:
            def make(self,index,obs,original):
                target=copy.deepcopy(original);target['action'][16:23]=[.1]*7
                return target,{'snapshot':{'index':index}}
        teacher=ScriptedTeacher([script[4]],geometry=Provider())
        obs=dict(previous_result=None,contact=dict(states={'arm_0':'FREE','arm_1':'FREE','arm_2':'HELD'},gripper_targets={'arm_2':.4}))
        payload=teacher.choose(obs)
        self.assertEqual(payload['action_type'],'qpos');self.assertEqual(payload['action'][:16],script[4]['action'][:16])
        self.assertEqual(payload['action'][16:23],[.1]*7);self.assertEqual(payload['action'][23],.4)
        self.assertNotIn('_teacher_final_descent',payload)
        self.assertEqual(teacher.geometry_history[0]['public_payload'],payload)
        state={s+'_ee_pose':[0.,0.,1.,1.,0.,0.,0.] for s in ('left','right','arm_2')}
        feedback=dict(accepted=False,safety_abort=False,executed_steps=0,sim_time=1.,reason='Release needs client approach: gap_m=0.0006')
        teacher.approach.make(0,feedback,state)
        self.assertAlmostEqual(teacher.approach.history[-1]['increment_m'],.0005)

class LocalTopIntegrationTests(unittest.TestCase):
    def fixture(self,gap=.00125):
        # Deliberately permuted active joints catch accidental full-qpos indexing.
        order=['finger_l','panda_joint3','panda_joint1','panda_joint7','panda_joint2','finger_r','panda_joint4','panda_joint6','panda_joint5']
        joints=[NS(get_name=lambda name=name:name) for name in order]
        indices=[order.index(f'panda_joint{i}') for i in range(1,8)]
        live=np.zeros(9);live[0]=.025;live[5]=.025
        anchor=np.eye(4);anchor[2,3]=1.;obj=np.eye(4);obj[2,3]=.865+gap
        def pose(matrix):return NS(to_transformation_matrix=lambda:matrix.copy())
        root=NS(get_name=lambda:'panda_link0',pose=pose(np.eye(4)))
        hand=NS(get_name=lambda:'panda_hand',pose=pose(anchor))
        class Model:
            calls=0
            def compute_forward_kinematics(self,q):self.q=q.copy();self.calls+=1
            def get_link_pose(self,index):
                self.assert_index=index
                value=anchor.copy();value[2,3]+=self.q[indices[0]]
                return pose(value)
        model=Model()
        art=NS(get_qpos=lambda:live.copy(),get_active_joints=lambda:joints,get_links=lambda:[root,hand],create_pinocchio_model=lambda:model)
        actor=object();entry=dict(art=art,anchor=NS(entity=hand))
        task=NS(_sim_step=40,block_2=NS(actor=actor),robot=NS(third_arm_joints=[joints[i] for i in indices]))
        provider=LocalTopGeometry.__new__(LocalTopGeometry);provider.task=task;provider.controller=NS(entries={id(actor):entry})
        snapshot=dict(index=2,arm='arm_2',object='block_2',support='block_1',sim_step=40,sim_time=.16,
                      gap_m=gap,bottom_m=.84+gap,height_m=.84,object_matrix=obj.tolist())
        provider.read=lambda index,obs:copy.deepcopy(snapshot)
        obs=dict(sim_step=40,sim_time=.16,ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,state=[0.]*24,control_target=[.2]*24)
        original=dict(kind='move',action_type='qpos',action=[.2]*24,holding=[])
        endpoint=np.zeros(7);endpoint[0]=-max(0.,gap-.0002)
        plan=dict(status='Success',position=np.array([np.zeros(7),endpoint]))
        return provider,obs,original,plan,live,model
    def test_real_make_assembles_nearby_endpoint_without_actuation(self):
        provider,obs,original,plan,live,model=self.fixture();before=live.copy()
        with patch('envs.robot.triarm_contact_motion.plan_setdown',return_value=plan) as solver:
            payload,audit=provider.make(2,obs,original)
        self.assertEqual(payload['action'][:16],original['action'][:16])
        self.assertEqual(payload['action'][16:23],plan['position'][-1].tolist())
        self.assertEqual(payload['action'][23],original['action'][23]);self.assertEqual(payload['action_type'],'qpos')
        self.assertEqual(model.calls,201);self.assertEqual(model.assert_index,1)
        self.assertTrue(np.array_equal(live,before));self.assertEqual(provider.task._sim_step,40)
        self.assertEqual(solver.call_args.kwargs,{'feedback':False,'recorded_plan':None})
        self.assertEqual(len(audit['kinematics']['chord_anchors']),201)
        self.assertNotIn('kinematics',payload);self.assertNotIn('snapshot',payload)
    def test_live_clock_or_joint_mutation_during_planning_rejected(self):
        for change in ('clock','joints'):
            provider,obs,original,plan,live,model=self.fixture()
            def solve(*args,**kwargs):
                if change=='clock':provider.task._sim_step+=1
                else:live[0]+=.001
                return plan
            with patch('envs.robot.triarm_contact_motion.plan_setdown',side_effect=solve):
                with self.assertRaisesRegex(ValueError,'modified live state'):provider.make(2,obs,original)
    def test_zero_descent_keeps_current_joint_endpoint_without_ik(self):
        provider,obs,original,plan,live,model=self.fixture(gap=.0001)
        with patch('envs.robot.triarm_contact_motion.plan_setdown',side_effect=AssertionError('IK should not be needed')):
            payload,audit=provider.make(2,obs,original)
        self.assertEqual(payload['action'][16:23],[0.]*7);self.assertEqual(model.calls,201)
        self.assertEqual(audit['descent_m'],0.)

if __name__=='__main__':unittest.main()
