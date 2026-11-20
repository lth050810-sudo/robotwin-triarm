"""Holding orientation is a task-local planner constraint, not time scaling."""
import ast,os,unittest
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path('/root/robotwin-triarm/RoboTwin-src')

class ThirdOrientationTests(unittest.TestCase):
    def make(self,side='third',state='HELD',controller=True):
        path=Path(os.getenv('TASK_CANDIDATE',ROOT/'envs/sort_woodenblocks_triarm.py'))
        tree=ast.parse(path.read_text(encoding='utf-8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='third_move_to_pose']
        class Base:
            def third_move_to_pose(self,pose,constraint_pose=None,**kw):
                self.seen=(pose,constraint_pose,kw);return self.answer
        node=ast.ClassDef(name='Task',bases=[ast.Name(id='Base_Task',ctx=ast.Load())],keywords=[],body=methods or [ast.Pass()],decorator_list=[])
        module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));ns={'Base_Task':Base}
        exec(compile(module,str(path),'exec'),ns);task=ns['Task']();task.answer=object()
        task._triarm_contact=NS(active_entries=lambda:[dict(side=side,record=NS(state=state))]) if controller else None
        return task
    def test_held_third_adds_orientation_constraint(self):
        task=self.make();pose=[0,0,1,1,0,0,0];answer=task.third_move_to_pose(pose)
        self.assertIs(answer,task.answer);self.assertIs(task.seen[0],pose)
        self.assertEqual(task.seen[1],[1,1,1,0,0,0])
    def test_unheld_third_keeps_original_planning(self):
        task=self.make(state='CLOSING');task.third_move_to_pose([0]*7);self.assertIsNone(task.seen[1])
    def test_left_held_does_not_constrain_third(self):
        task=self.make(side='left');task.third_move_to_pose([0]*7);self.assertIsNone(task.seen[1])
    def test_absent_controller_keeps_original_planning(self):
        task=self.make(controller=False);task.third_move_to_pose([0]*7);self.assertIsNone(task.seen[1])
    def test_explicit_constraint_is_preserved(self):
        task=self.make();constraint=[1,1,1,1,0,0]
        task.third_move_to_pose([0]*7,constraint_pose=constraint);self.assertIs(task.seen[1],constraint)
    def test_planner_arguments_are_forwarded(self):
        task=self.make();task.third_move_to_pose([0]*7,use_point_cloud=True,use_attach=True,save_freq=7)
        self.assertEqual(task.seen[2],dict(use_point_cloud=True,use_attach=True,save_freq=7))
    def test_legacy_positional_arguments_are_preserved(self):
        task=self.make();task.third_move_to_pose([0]*7,None,True,False,9)
        self.assertEqual(task.seen[2],dict(use_point_cloud=True,use_attach=False,save_freq=9))
    def test_planner_failure_is_not_retried_or_hidden(self):
        task=self.make();task.answer=None;self.assertIsNone(task.third_move_to_pose([0]*7))

if __name__=='__main__':unittest.main(verbosity=2)
