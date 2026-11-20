import unittest,tempfile,json,hashlib,copy
from pathlib import Path
from scripts.panda_layout import resolve,make_layout,validate_layout,_build,STARTS,STACK
class TeacherContract(unittest.TestCase):
 def test_development_manifest_reconstructs_imported_geometry(self):
  layout=_build(20261114,'development_import',[[-.248,.101],[.248,.100],[-.007,.011]],[.005,-.085])
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'layouts.json';p.write_text(json.dumps(dict(format='panda_layout_split_v1',cases=[dict(episode_seed=20261114,split='development',layout=layout)])))
   config=dict(mode='development_manifest',max_offset_m=.01,manifest=str(p),manifest_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
   self.assertEqual(resolve(dict(seed=20261114,stack_layout_v1=config)),layout)
   doc=json.loads(p.read_text());doc['cases'][0]['split']='test';p.write_text(json.dumps(doc));config['manifest_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
   with self.assertRaises(ValueError):resolve(dict(seed=20261114,stack_layout_v1=config))
 def test_teacher_uses_live_holding_targets_without_headers_or_mutation(self):
  from panda_scripted_teacher import ScriptedTeacher
  template=dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=[0],label='sync_lift:1');original=copy.deepcopy(template)
  obs=dict(previous_result=None,contact=dict(states={'arm_0':'HELD','arm_1':'FREE','arm_2':'FREE'},gripper_targets={'arm_0':.4},pending=None,release_adjustment=None))
  teacher=ScriptedTeacher([template]);payload=teacher.choose(obs)
  self.assertEqual(payload['holding'],[dict(arm='arm_0',object='block_0',support='table')]);self.assertEqual(payload['action'][7],.4)
  self.assertNotIn('label',payload);self.assertNotIn('protocol',payload);self.assertEqual(template,original)
 def test_teacher_stops_on_unrecoverable_rejection(self):
  from panda_scripted_teacher import ScriptedTeacher
  teacher=ScriptedTeacher([dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],label='approach_0:1')])
  obs=dict(previous_result=None,contact=dict(states={f'arm_{i}':'FREE' for i in range(3)}))
  teacher.choose(obs);obs['previous_result']=dict(accepted=False,executed_steps=0,safety_abort=True,reason=dict(code='request_rejected'))
  with self.assertRaises(ValueError):teacher.choose(obs)
 def test_timing_only_gate_rejects_successful_overbudget_query(self):
  from scripts.experiment_acceptance import assess_timing
  t=dict(current_budget_s=.1,current_returns=dict(calls=1,rejected=0,outliers=[dict(wall_s=.101,inner_elapsed_s=.09,accepted=True)]))
  r=assess_timing(t);self.assertFalse(r['passed']);self.assertIn('outer_query_overrun',r['failures'])
  t['current_returns']['outliers']=[];self.assertTrue(assess_timing(t)['passed'])

class TeacherEvidence(unittest.TestCase):
 def test_reference_geometry_must_match_all_blocks_and_goal(self):
  from panda_teacher_evidence import validate_geometry_binding
  layout=make_layout(0,'fixed');witness=dict(starts=copy.deepcopy(layout['starts']),stack_xy=list(layout['stack_xy']))
  measured=[xy+[.765] for xy in layout['starts']]
  validate_geometry_binding(layout,witness,measured)
  for field in ('starts','stack_xy'):
   bad=copy.deepcopy(witness)
   if field=='starts':bad[field][2][0]+=.001
   else:bad[field][0]+=.001
   with self.assertRaises(ValueError):validate_geometry_binding(layout,bad,measured)
 def test_physics_outside_recorded_step_is_rejected(self):
  from panda_teacher_evidence import RecordedPhysics
  class Task:
   def __init__(self):self._sim_step=0
   def _step_scene(self):self._sim_step+=1
  task=Task();guard=RecordedPhysics(task)
  with self.assertRaises(ValueError):task._step_scene()
  class Session:
   def step(self,payload):task._step_scene();return True
  self.assertTrue(guard.step(Session(),{}));self.assertEqual(task._sim_step,1)
  with self.assertRaises(ValueError):task._step_scene()
 def test_release_recovery_is_a_separate_public_move(self):
  from panda_scripted_teacher import ScriptedTeacher
  t=ScriptedTeacher([dict(kind='contact',duration_steps=100,requests=[dict(arm='arm_0',object='block_0',op='begin_release',support='table')],label='release_0_0')])
  obs=dict(previous_result=None,ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,control_target=[0.]*24,contact=dict(states={f'arm_{i}':'HELD' for i in range(3)},gripper_targets={f'arm_{i}':.5 for i in range(3)},release_adjustment=None))
  self.assertEqual(t.choose(obs)['kind'],'contact')
  obs['previous_result']=dict(accepted=False,safety_abort=False,executed_steps=0,sim_time=1.,reason=dict(code='release_approach_required',gap_m=.001))
  move=t.choose(obs);self.assertEqual(move['kind'],'move');self.assertEqual(move['action_type'],'ee');self.assertAlmostEqual(move['action'][2],.9995)
  self.assertTrue(t.label.startswith('approach_feedback_'));self.assertEqual(t.script[-1]['label'],'release_0_0')

class TeacherAcceptance(unittest.TestCase):
 def test_success_flag_alone_cannot_certify_teacher(self):
  from panda_teacher_evidence import assess_teacher
  result=assess_teacher([],[],[],dict(physical_task_success=True,all_arms_home=True),dict(goal_xy=[0,-.08],table_z=.74),0,0)
  self.assertFalse(result['passed']);self.assertTrue(result['failures'])

 def test_regrasp_restarts_full_release_observation_window(self):
  from panda_teacher_evidence import assess_teacher
  poses=[[[1,0,0,0],[0,1,0,-.08],[0,0,1,.765+.05*i],[0,0,0,1]] for i in range(3)]
  trace=[]
  for step in range(1,201):
   held=step==100
   trace.append(dict(step=step,poses=poses,states=['HELD']*3 if held else ['FREE']*3,no_arm_contact=not held,samples=[dict(step=step,arm='arm_'+str(i),state='HELD',fingers=[dict(force_N=0.,depth_m=0.)]*2,slip_m=0.,turn_rad=0.,support_sample=None) for i in range(3)] if held else [None]*3))
  labels=['approach_0:','approach_1:','approach_2:','close_chunk_','sync_prelift:','secure_hold','sync_lift:','park_waiting_green:','top_transfer:','top_staging:']+[f'release_{i}_' for i in range(3)]+[f'withdraw_{i}:' for i in range(3)]
  rows=[dict(positive_label=True,observation_step=1,end_step=200)]*len(labels)
  result=assess_teacher(trace,rows,labels,dict(physical_task_success=True,all_arms_home=True),dict(goal_xy=[0,-.08],table_z=.74),0,200)
  self.assertIn('Independent released physical observation failed',result['failures'])

class TeacherMotionBoundary(unittest.TestCase):
 def test_raise_endpoint_is_explicit_before_horizontal_candidates(self):
  from panda_teacher_evidence import partition_top_transfer
  script=[dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=[0,1,2],label='top_transfer:'+str(i)) for i in (100,201,300)]
  row=dict(step=200,arm_feedback=[dict(tracking=dict(target=[float(i)]*7)) for i in range(3)],jaws=[dict(targets=[.02,.02])]*3)
  events=[dict(event='top_cartesian_plan',phase='top_transfer',step=0,frames=200,start_pose=[0,0,1],target_pose=[0,0,1.03]),dict(event='top_cartesian_plan',phase='top_transfer',step=200,frames=100,start_pose=[0,0,1.03],target_pose=[0,.3,1.03])]
  result,proof=partition_top_transfer(script,[row],events)
  self.assertEqual([x['label'] for x in result],['top_raise:100','top_raise:200','top_transfer:201','top_transfer:300'])
  self.assertEqual(result[1]['action'][16:23],[2.]*7);self.assertEqual(proof['horizontal_reference_start'],200)
  self.assertEqual(script[0]['label'],'top_transfer:100')
 def test_missing_reference_boundary_cannot_be_inferred_from_observed_success(self):
  from panda_teacher_evidence import partition_top_transfer
  with self.assertRaises(ValueError):partition_top_transfer([],[],[])
