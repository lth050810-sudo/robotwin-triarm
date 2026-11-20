"""Exercise Base_Task.move's optional contact route without a simulator."""
import ast,os,unittest
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path('/root/robotwin-triarm/RoboTwin-src')

class Tag:
    def __init__(self,value):self.canonical=getattr(value,'canonical',value)

class MoveFlowTests(unittest.TestCase):
    def setUp(self):
        path=Path(os.getenv('BASE_CANDIDATE',ROOT/'envs/_base_task.py'))
        tree=ast.parse(path.read_text(encoding='utf-8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Base_Task')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='move')
        ns={'ArmTag':Tag,'Action':object};exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),ns)
        self.move=ns['move'];self.events=[];self.actions=[];self.faults=[]
        def prepare(a):self.events.append('prepare');return NS(**dict(vars(a),target_pose=['fresh']))
        def plan(pose,**kw):self.events.append(('plan',pose));return {'position':[pose]}
        def begin(op,c):self.events.append('begin');return c
        def retime(c):self.events.append('retime');return dict(c,retimed=True)
        def execute(c,**kw):self.events.append('execute');self.actions.append(c);return True
        def finish(ok):self.events.append(('finish',ok))
        def abort(stage,result):self.faults.append(result);return False
        self.manager=NS(prepare_action=prepare,plan_action=lambda a:None,begin_action=begin,retime_expert=retime,finish_action=finish)
        self.task=NS(plan_success=True,robot_mode='tri_arm',_triarm_contact=self.manager,
                     left_move_to_pose=plan,right_move_to_pose=plan,third_move_to_pose=plan,take_dense_action=execute,
                     _get_execution_guard=lambda:NS(abort=abort))
        self.action=NS(action='move',arm_tag=Tag('arm_0'),target_pose=['old'],args={})
    def run_move(self):return self.move(self.task,(Tag('arm_0'),[self.action]))
    def test_fresh_pose_resolves_before_planning_without_expert_retiming(self):
        self.assertTrue(self.run_move())
        self.assertEqual(self.events,['prepare',('plan',['fresh']),'begin','execute',('finish',True)])
        self.assertNotIn('retimed',self.actions[0])
    def test_resolution_fault_executes_no_plan_or_motion(self):
        def bad(a):raise ValueError('expired')
        self.manager.prepare_action=bad;self.assertFalse(self.run_move())
        self.assertEqual(self.events,[]);self.assertEqual(len(self.faults),1)
    def test_contact_initialization_fault_executes_no_motion(self):
        def bad(op,c):raise ValueError('expired')
        self.manager.begin_action=bad;self.assertFalse(self.run_move());self.assertEqual(self.actions,[])
    def test_contact_local_plan_goes_through_normal_executor(self):
        local={'position':[[1]],'velocity':[[0]]}
        self.manager.plan_action=lambda action:local
        self.assertTrue(self.run_move());self.assertIs(self.actions[0]['left_arm'],local)
        self.assertNotIn(('plan',['fresh']),self.events)
        self.assertEqual(self.events,['prepare','begin','execute',('finish',True)])
    def test_local_planning_exception_faults_before_any_execution(self):
        def bad(action):raise ValueError('local corridor failure')
        self.manager.plan_action=bad
        self.assertFalse(self.run_move());self.assertEqual(self.actions,[])
        self.assertEqual(self.faults[0]['reason'],'CONTACT_CONTRACT')
    def test_dual_arm_without_controller_keeps_original_path(self):
        del self.task._triarm_contact;self.task.robot_mode='dual_arm'
        self.assertTrue(self.run_move());self.assertEqual(self.events,[('plan',['old']),'execute'])
        self.assertNotIn('retimed',self.actions[0])
    def test_noncontact_triarm_keeps_original_path(self):
        self.task._triarm_contact=None;self.assertTrue(self.run_move())
        self.assertEqual(self.events,[('plan',['old']),'execute'])
    def test_contact_planning_failure_reports_failure_without_execution(self):
        def failed(pose,**kw):self.task.plan_success=False;return None
        self.task.left_move_to_pose=failed
        self.assertFalse(self.run_move());self.assertEqual(self.actions,[])
        self.assertEqual(len(self.faults),1)
        self.assertEqual(self.faults[0]['reason'],'PLANNING_FAILED')
    def test_legacy_planning_failure_keeps_existing_behavior(self):
        self.task._triarm_contact=None;self.task.robot_mode='dual_arm'
        def failed(pose,**kw):self.task.plan_success=False;return None
        self.task.left_move_to_pose=failed
        self.assertFalse(self.run_move());self.assertEqual(self.faults,[]);self.assertEqual(self.actions,[])

if __name__=='__main__':unittest.main(verbosity=2)
