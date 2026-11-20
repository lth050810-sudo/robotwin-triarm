import copy
import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np

from panda_teacher_geometry import annotate_final_descent, final_descent, TeacherGeometry
from panda_scripted_teacher import ScriptedTeacher
from tri_panda_policy_approach import ApproachBudget


def script_fixture():
    rows=[]
    for i in range(3):
        for step in (10,20):
            rows.append(dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],
                             support_arms=list(range(i+1)),label=f'place_{i}:{step}'))
        rows.append(dict(kind='contact',duration_steps=100,label=f'release_{i}_0',
                         requests=[dict(op='begin_release',arm=f'arm_{i}',object=f'block_{i}',
                                        support='table' if i==0 else f'block_{i-1}')]))
    return rows


def fixture(index=1):
    class Pose:
        def __init__(self,z):
            self.m=np.eye(4);self.m[2,3]=z
        def to_transformation_matrix(self):return self.m.copy()
    actors=[NS(pose=Pose(.765+.05*i)) for i in range(3)]
    actors[index].pose.m[2,3]+=.002
    table=NS(pose=Pose(0))
    scene=NS(get_all_actors=lambda:actors+[table],get_timestep=lambda:.004)
    record=NS(actor=actors[index],arm=f'arm_{index}',state='HELD',last_step=42,generation=3)
    support=NS(kind='placement',surface=table if index==0 else actors[index-1],
               height=.740+.05*index,revoked=False)
    wrappers=[NS(actor=a) for a in actors]
    entry=dict(entity=actors[index],actor=wrappers[index],arm=f'arm_{index}',index=index,
               record=record,last_step=42,support=support,
               last_support_sample=dict(step=42,bottom_m=.742+.05*index,height_m=support.height))
    book=NS(scene=scene,episode=0,failure=None,_records={id(actors[index]):record})
    controller=NS(entries={id(actors[index]):entry},book=book,episode_generation='generation-a',
                  sequence=7,closed=False,pending=None,release_adjustment=None)
    task=NS(scene=scene,ep_num=0,_sim_step=42,_sim_time=.168,safety_abort=False,
            _triarm_contact=controller,table=table,table_z_bias=0.,LOCAL_MIN=[-.025]*3,LOCAL_MAX=[.025]*3,
            **{f'block_{i}':v for i,v in enumerate(wrappers)})
    obs=dict(sim_step=42,sim_time=.168,physics_dt=.004,ee=[[.1*i,.2,.9+.1*i,1.,0.,0.,0.] for i in range(3)],
             state=[0.]*24,control_target=[0.]*24,previous_result=dict(accepted=True,safety_abort=False),
             contact=dict(states={f'arm_{i}':'HELD' if i==index else 'FREE' for i in range(3)},
                          gripper_targets={f'arm_{index}':.4},pending=None,release_adjustment=None))
    cap=dict(episode_generation='generation-a',next_sequence=7)
    session=NS(task=task,generation='generation-a',pending=(copy.deepcopy(obs),cap),index=7,closed=False)
    return task,session,obs,entry


class GeometryTests(unittest.TestCase):
    def test_annotations_preserve_every_original_field_and_only_final_moves(self):
        before=script_fixture();after,proof=annotate_final_descent(before)
        self.assertEqual([i for i,v in enumerate(after) if '_teacher_final_descent' in v],[1,4,7])
        for a,b in zip(before,after):
            b=copy.deepcopy(b);b.pop('_teacher_final_descent',None);self.assertEqual(a,b)
        self.assertEqual(len(proof),3);self.assertNotIn('_teacher_final_descent',before[1])

    def test_missing_duplicate_or_wrong_release_boundary_fails(self):
        for mutate in (lambda s:s.pop(),lambda s:s.extend(copy.deepcopy(s[-3:])),
                       lambda s:s[1].update(label='top_transfer:20'),
                       lambda s:s[2]['requests'][0].update(object='block_2')):
            s=script_fixture();mutate(s)
            with self.assertRaises(ValueError):annotate_final_descent(s)

    def test_live_snapshot_is_read_only_and_target_preserves_other_axes(self):
        task,session,obs,e=fixture();provider=TeacherGeometry(task,session)
        before=copy.deepcopy(e['last_support_sample']);snapshot=provider.read(1,obs)
        payload,audit=final_descent(1,obs,snapshot)
        self.assertEqual(e['last_support_sample'],before);self.assertEqual(task._sim_step,42)
        self.assertAlmostEqual(payload['action'][10],obs['ee'][1][2]-.0018)
        for i in range(3):
            for k in range(7):
                if (i,k)!=(1,2):self.assertEqual(payload['action'][8*i+k],obs['ee'][i][k])
        self.assertEqual(audit['clearance_m'],.0002)
        self.assertEqual(snapshot['sequence'],7)

    def test_table_and_top_support_identities(self):
        for i in (0,2):
            task,session,obs,e=fixture(i)
            snap=TeacherGeometry(task,session).read(i,obs)
            self.assertEqual(snap['support'],'table' if i==0 else f'block_{i-1}')

    def test_stale_clock_reset_sequence_or_observation_fail(self):
        for change in (lambda t,s,o,e:setattr(t,'_sim_step',43),
                       lambda t,s,o,e:setattr(t,'ep_num',1),
                       lambda t,s,o,e:setattr(t._triarm_contact,'episode_generation','generation-b'),
                       lambda t,s,o,e:setattr(t._triarm_contact,'sequence',8),
                       lambda t,s,o,e:e['last_support_sample'].update(step=41),
                       lambda t,s,o,e:o['ee'][1].__setitem__(2,0.)):
            t,s,o,e=fixture();p=TeacherGeometry(t,s);change(t,s,o,e)
            with self.assertRaises(ValueError):p.read(1,o)

    def test_wrong_support_actor_state_or_live_height_fail(self):
        for change in (lambda t,s,o,e:setattr(e['support'],'surface',t.block_2.actor),
                       lambda t,s,o,e:e.update(entity=t.block_2.actor),
                       lambda t,s,o,e:setattr(e['record'],'state','RELEASING'),
                       lambda t,s,o,e:setattr(e['support'],'revoked',True),
                       lambda t,s,o,e:setattr(e['support'],'height',.8),
                       lambda t,s,o,e:t.block_0.actor.pose.m.__setitem__((2,3),.766),
                       lambda t,s,o,e:setattr(t,'safety_abort',True),
                       lambda t,s,o,e:o['previous_result'].update(accepted=False)):
            t,s,o,e=fixture();p=TeacherGeometry(t,s);change(t,s,o,e)
            with self.assertRaises(ValueError):p.read(1,o)

    def test_nonfinite_bounds_and_identity_fail(self):
        t,s,o,e=fixture();snap=TeacherGeometry(t,s).read(1,o)
        for gap in (float('nan'),float('inf'),.030001,-.001001):
            bad=dict(snap,gap_m=gap)
            with self.assertRaises(ValueError):final_descent(1,o,bad)
        with self.assertRaises(ValueError):final_descent(2,o,snap)

    def test_no_upward_command_and_no_negative_gap_descent(self):
        t,s,o,e=fixture();snap=TeacherGeometry(t,s).read(1,o)
        for gap in (-.0005,0.,.0001,.0002):
            payload,_=final_descent(1,o,dict(snap,gap_m=gap))
            self.assertEqual(payload['action'][10],o['ee'][1][2])

    def test_teacher_strips_private_fields_and_uses_live_grip(self):
        t,s,o,e=fixture();script,_=annotate_final_descent(script_fixture())
        script[4]['action'][7]=.83;script[4]['action'][23]=.91
        teacher=ScriptedTeacher([script[4]],geometry=TeacherGeometry(t,s))
        payload=teacher.choose(o)
        self.assertEqual(payload['action_type'],'ee');self.assertEqual(payload['action'][15],.4)
        self.assertNotIn('_teacher_final_descent',payload);self.assertNotIn('label',payload)
        self.assertNotIn('gap_m',payload);self.assertEqual(len(teacher.geometry_history),1)
        self.assertEqual(teacher.label,'place_1:20')
        self.assertEqual(payload['action'][7],.83);self.assertEqual(payload['action'][23],.91)

    def test_actual_decision_serialization_excludes_private_geometry(self):
        from scripts.panda_learning import DecisionSession,validate_decisions
        from test_panda_learning import raw,capability
        t,_,_,_=fixture()
        t._sim_step=10;t._sim_time=.04;t.last_action_result=None;t.STACK_XY=[0.,-.08]
        def measured():
            value=dict(raw(),teacher_geometry={'gap_m':123})
            for i in range(3):value['control_target']['vector'][8*i+7]=1.
            return value
        t.get_obs=measured
        cap=capability();t.get_policy_contact_info=lambda:copy.deepcopy(cap)
        def execute(payload):
            cap['next_sequence']+=1
            t._sim_step=11;t._sim_time=.044
            t.last_action_result=dict(accepted=True,executed_steps=1,sim_step=11,sim_time=.044,safety_abort=False,reason=None)
            return True
        t.take_action=execute;t.policy_check_success=lambda:True
        with tempfile.TemporaryDirectory() as directory:
            session=DecisionSession(t,Path(directory)/'decisions',instruction='stack',label_source='scripted_teacher',
                                    provenance={'teacher_geometry':'private source declaration'})
            obs=session.observe()
            # Same allowed model observation, with a private geometry snapshot used only to form the action.
            snap=dict(index=0,arm='arm_0',object='block_0',support='table',sim_step=10,sim_time=.04,gap_m=.002)
            script,_=annotate_final_descent(script_fixture())
            for i in range(3):script[1]['action'][8*i+7]=1.
            teacher=ScriptedTeacher([script[1]],geometry=NS(read=lambda index,observation:copy.deepcopy(snap)))
            payload=teacher.choose(obs);session.step(payload);session.finish()
            self.assertTrue(validate_decisions(session.root,require_full=True)['passed'])
            issued=json.loads((session.root/'decision-000000-request.json').read_text())
            self.assertEqual(set(issued['observation']),{'instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result'})
            self.assertEqual(issued['request']['action'],payload['action'])
            self.assertNotIn('gap_m',json.dumps(issued));self.assertNotIn('teacher_geometry',json.dumps(issued))
            with np.load(session.root/'decision-000000.npz') as saved:
                self.assertEqual(set(saved.files),{'head_camera','state','control_target','ee'})
            self.assertIn('gap_m',teacher.geometry_history[0]['snapshot'])

    def test_missing_geometry_provider_fails_closed(self):
        _,_,obs,_=fixture();script,_=annotate_final_descent(script_fixture())
        with self.assertRaises(ValueError):ScriptedTeacher([script[4]]).choose(obs)


class NearGapTests(unittest.TestCase):
    def feedback(self,gap,now=1.):
        return dict(accepted=False,safety_abort=False,executed_steps=0,sim_time=now,
                    reason='Release needs client approach: gap_m='+str(gap))
    def state(self,z=1.):return {s+'_ee_pose':[0.,0.,z,1.,0.,0.,0.] for s in ('left','right','arm_2')}
    def test_seed11_first_feedback_is_finer_only_when_enabled(self):
        for cap,expected in ((.0005,.0005),(.00025,.00025)):
            b=ApproachBudget(near_gap_cap=cap);b.make(1,self.feedback(.000600716),self.state())
            self.assertAlmostEqual(b.history[-1]['increment_m'],expected)
        b=ApproachBudget(near_gap_cap=.00025);b.make(1,self.feedback(.001),self.state())
        self.assertAlmostEqual(b.history[-1]['increment_m'],.0005)
    def test_old_unsafe_pending_target_still_rejected(self):
        b=ApproachBudget(near_gap_cap=.00025)
        b.used[1]=dict(moved=.0005,attempts=1,start=1.,reference=[0.,0.,1.,1.,0.,0.,0.])
        with self.assertRaisesRegex(ValueError,'Existing target exceeds'):
            b.make(1,self.feedback(.00032181547378518083,1.6),self.state(.9995+.00022935697))
    def test_near_cap_must_not_weaken_existing_increment(self):
        for cap in (0.,-.1,.000501,float('nan')):
            with self.assertRaises(ValueError):ApproachBudget(near_gap_cap=cap)


if __name__=='__main__':unittest.main()
