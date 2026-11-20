import copy,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from panda_teacher_local_base import annotate_local_base,nominal_base_target,validate_nominal_chord,LocalBaseGeometry
from panda_scripted_teacher import ScriptedTeacher

def templates():
    rows=[]
    for i in range(3):
        for step in ((6595,6613) if i==0 else (9000,)):
            rows.append(dict(kind='move',action_type='qpos',action=[.2]*24,holding=[],support_arms=list(range(i+1)),label=f'place_{i}:{step}'))
        rows.append(dict(kind='contact',duration_steps=100,label=f'release_{i}_0',requests=[dict(op='begin_release',arm=f'arm_{i}',object=f'block_{i}',support='table' if i==0 else f'block_{i-1}')]))
    return rows

def geometry(gap=.015,xy=(.003,-.002)):
    matrix=np.eye(4);matrix[:3,3]=[xy[0],xy[1],.765+gap]
    snapshot=dict(index=0,arm='arm_0',object='block_0',support='table',sim_step=40,sim_time=.16,gap_m=gap,
                  bottom_m=.74+gap,height_m=.74,object_matrix=matrix.tolist())
    obs=dict(sim_step=40,sim_time=.16,goal_xy_m=[0.,0.],ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,state=[0.]*24,control_target=[.2]*24)
    return obs,snapshot

class BaseTargetTests(unittest.TestCase):
    def test_public_goal_is_bound_to_pending_causal_observation(self):
        from panda_teacher_geometry import TeacherGeometry
        obs,snapshot=geometry();obs.update(physics_dt=.004,previous_result=dict(accepted=True,safety_abort=False),
            contact=dict(states={'arm_0':'HELD','arm_1':'FREE','arm_2':'FREE'},gripper_targets={'arm_0':.4}))
        m=np.asarray(snapshot['object_matrix']);actor=NS(pose=NS(to_transformation_matrix=lambda:m.copy()));table=object()
        scene=NS(get_timestep=lambda:.004,get_all_actors=lambda:[actor,table])
        record=NS(actor=actor,arm='arm_0',state='HELD',last_step=40,generation=1)
        support=NS(kind='placement',surface=table,height=.74,revoked=False)
        wrapper=NS(actor=actor)
        entry=dict(entity=actor,actor=wrapper,arm='arm_0',index=0,record=record,last_step=40,support=support,
                   last_support_sample=dict(step=40,bottom_m=.755,height_m=.74))
        book=NS(scene=scene,episode=0,failure=None,_records={id(actor):record})
        controller=NS(book=book,entries={id(actor):entry},episode_generation='g',sequence=0,closed=False,pending=None,release_adjustment=None)
        task=NS(scene=scene,ep_num=0,_sim_step=40,_sim_time=.16,_triarm_contact=controller,safety_abort=False,
                block_0=wrapper,table=table,table_z_bias=0.,LOCAL_MIN=[-.025]*3,LOCAL_MAX=[.025]*3)
        session=NS(task=task,closed=False,generation='g',index=0,pending=(copy.deepcopy(obs),dict(episode_generation='g',next_sequence=0)))
        provider=TeacherGeometry(task,session);self.assertEqual(provider.read(0,obs)['index'],0)
        obs['goal_xy_m'][0]+=.0001
        with self.assertRaisesRegex(ValueError,'unchanged pending observation'):provider.read(0,obs)
    def test_two_existing_candidates_only_have_private_annotations(self):
        before=templates();after,proof=annotate_local_base(before,2026111714)
        self.assertEqual([r['fraction'] for r in proof],[.5,1.])
        self.assertEqual(after[2:],before[2:]);self.assertEqual(len(after),len(before))
        for a,b in zip(after,before):
            a=copy.deepcopy(a);a.pop('_teacher_final_descent',None);a.pop('_teacher_nominal_fraction',None);self.assertEqual(a,b)
    def test_wrong_seed_or_boundary_rejected(self):
        with self.assertRaises(ValueError):annotate_local_base(templates(),2026111710)
        bad=templates();bad[0]['label']='place_0:6495'
        with self.assertRaises(ValueError):annotate_local_base(bad,2026111714)
    def test_fraction_uses_current_geometry_and_public_goal(self):
        obs,snapshot=geometry();target,audit=nominal_base_target(obs,snapshot,.5)
        self.assertTrue(np.allclose(target[:3],[-.0015,.001,.9926]))
        self.assertEqual(target[3:],obs['ee'][0][3:]);self.assertEqual(audit['fraction'],.5)
        obs2,snap2=geometry(.008,xy=(.0018,-.0012));target2,_=nominal_base_target(obs2,snap2,1.)
        self.assertTrue(np.allclose(target2[:3],[-.0018,.0012,.9922]))
    def test_full_remaining_bounds_checked_before_fraction(self):
        for gap,xy in ((.025,(0.,0.)),(.015,(.006,0.)),(float('nan'),(0.,0.))):
            obs,snap=geometry(gap,xy)
            with self.assertRaises(ValueError):nominal_base_target(obs,snap,.5)
        obs,snap=geometry()
        for fraction in (0.,.25,2.,float('nan')):
            with self.assertRaises(ValueError):nominal_base_target(obs,snap,fraction)
    def test_no_lateral_sweep_when_already_at_support(self):
        obs,snap=geometry(.0001,xy=(.003,0.))
        with self.assertRaises(ValueError):nominal_base_target(obs,snap,1.)
    def test_only_two_targets_change_and_private_fraction_is_not_payload(self):
        script,_=annotate_local_base(templates(),2026111714)
        class Provider:
            def make(self,index,obs,original,fraction):
                result=copy.deepcopy(original);result['action'][:7]=[fraction]*7
                return result,dict(snapshot={'index':index},fraction=fraction)
        teacher=ScriptedTeacher(script,geometry=Provider())
        obs=dict(previous_result=None,contact=dict(states={f'arm_{i}':'HELD' for i in range(3)},gripper_targets={f'arm_{i}':.4 for i in range(3)}))
        first=teacher.choose(obs);self.assertEqual(first['action'][:7],[.5]*7)
        self.assertEqual(first['action'][8:15],[.2]*7);self.assertNotIn('_teacher_nominal_fraction',first)
        obs['previous_result']=dict(accepted=True,safety_abort=False)
        second=teacher.choose(obs);self.assertEqual(second['action'][:7],[1.]*7)
        third=teacher.choose(obs);self.assertEqual(third['kind'],'contact')
        self.assertEqual(len(teacher.geometry_history),2);self.assertEqual(len(teacher.script),len(script))

class BaseMakeTests(unittest.TestCase):
    def fixture(self):
        obs,snapshot=geometry();order=['finger_l','panda_joint3','panda_joint1','panda_joint7','panda_joint2','finger_r','panda_joint4','panda_joint6','panda_joint5']
        joints=[NS(get_name=lambda name=name:name) for name in order];indices=[order.index(f'panda_joint{i}') for i in range(1,8)]
        live=np.zeros(9);anchor=np.eye(4);anchor[2,3]=1.
        def pose(m):return NS(to_transformation_matrix=lambda:m.copy())
        root=NS(get_name=lambda:'panda_link0',pose=pose(np.eye(4)));hand=NS(get_name=lambda:'panda_hand',pose=pose(anchor))
        class Model:
            calls=0
            def compute_forward_kinematics(self,q):self.q=q.copy();self.calls+=1
            def get_link_pose(self,index):
                m=anchor.copy();m[:3,3]+=self.q[indices[:3]];return pose(m)
        model=Model();art=NS(get_qpos=lambda:live.copy(),get_active_joints=lambda:joints,get_links=lambda:[root,hand],create_pinocchio_model=lambda:model)
        actor=object();entry=dict(art=art,anchor=NS(entity=hand))
        task=NS(_sim_step=40,block_0=NS(actor=actor),robot=NS(left_arm_joints=[joints[i] for i in indices]))
        provider=LocalBaseGeometry.__new__(LocalBaseGeometry);provider.task=task;provider.controller=NS(entries={id(actor):entry})
        provider.read=lambda index,observed:copy.deepcopy(snapshot)
        target,_=nominal_base_target(obs,snapshot,.5);end=np.zeros(7);end[:3]=np.asarray(target[:3])-obs['ee'][0][:3]
        plan=dict(status='Success',position=np.array([np.zeros(7),end]))
        original=dict(kind='move',action_type='qpos',action=[.2]*24,holding=[])
        return provider,obs,original,plan,live,model
    def test_real_make_uses_nearby_joint_endpoint_with_original_companions(self):
        provider,obs,original,plan,live,model=self.fixture();before=live.copy()
        with patch('envs.robot.triarm_contact_motion.plan_setdown',return_value=plan):payload,audit=provider.make(0,obs,original,.5)
        self.assertEqual(payload['action'][:7],plan['position'][-1].tolist());self.assertEqual(payload['action'][7:],original['action'][7:])
        self.assertEqual(model.calls,201);self.assertEqual(provider.task._sim_step,40);self.assertTrue(np.array_equal(live,before))
        self.assertNotIn('kinematics',payload);self.assertEqual(audit['fraction'],.5)
    def test_read_only_planning_detects_clock_mutation(self):
        provider,obs,original,plan,live,model=self.fixture()
        def solve(*args,**kwargs):provider.task._sim_step+=1;return plan
        with patch('envs.robot.triarm_contact_motion.plan_setdown',side_effect=solve):
            with self.assertRaises(ValueError):provider.make(0,obs,original,.5)

if __name__=='__main__':unittest.main()
