"""Bounds and failure behavior for explicit expert placement feedback."""
import sys,unittest
sys.path.insert(0,'/root/robotwin-triarm/RoboTwin-src/tests')
import numpy as np
import sapien
import test_triarm_contact_controller as fixtures

class SupportApproachTests(unittest.TestCase):
    setUp=fixtures.ControllerTests.setUp
    contact=fixtures.ControllerTests.contact
    begin=fixtures.ControllerTests.begin
    def configure(self,gap=.001):
        self.begin()
        for step in range(1,21):
            self.manager.book.observe(self.target,step=step,dt=.004,bilateral=True,separated=False,stable=True)
        self.task._sim_step=20;self.manager.finish_action(True)
        self.entry['support'].kind='placement';self.contacts=[]
        self.target.pose=sapien.Pose([0,0,.740947+gap],[.5,.5,.5,.5])
        self.task.get_arm_pose=lambda arm:[0,0,1,1,0,0,0]
        self.plans=[];self.executed=[]
        def plan(target):
            self.plans.append(np.array(target));return dict(status='Success',position=np.zeros((10,2)),velocity=np.zeros((10,2)))
        self.task.left_move_to_pose=plan
        def execute(control):self.executed.append(control);self.task._sim_step+=10;return True
        self.task.take_dense_action=execute
    def run_approach(self):
        self.assertTrue(hasattr(self.manager,'_approach_support'),'Missing bounded expert support approach')
        return self.manager._approach_support(self.entry)
    def test_already_loaded_support_does_not_add_motion(self):
        self.configure();self.contacts=[self.contact(self.target,self.table,[0,0,.74],[0,0,1],[0,0,.001962])]
        self.run_approach();self.assertEqual(self.plans,[])
    def test_one_bounded_segment_stops_on_loaded_support(self):
        self.configure()
        def execute(control):
            self.executed.append(control);self.task._sim_step+=10
            self.contacts=[self.contact(self.target,self.table,[0,0,.74],[0,0,1],[0,0,.001962])]
            return True
        self.task.take_dense_action=execute
        self.run_approach();self.assertEqual(len(self.executed),1)
        self.assertAlmostEqual(self.plans[0][2],.9995)
    def test_third_feedback_accumulates_from_one_fixed_reference(self):
        self.configure(gap=.002);self.entry.update(index=2,side='third')
        self.task.third_move_to_pose=self.task.left_move_to_pose;seen=[];measured=[1.]
        self.task.get_arm_pose=lambda arm:[0,0,measured[0],1,0,0,0]
        def local(entry,target,**kw):
            seen.append((np.asarray(target).copy(),kw));return dict(status='Success',position=np.zeros((10,2)),velocity=np.zeros((10,2)))
        self.manager._plan_setdown=local
        def execute(control):
            self.executed.append(control);self.task._sim_step+=10;measured[0]+=.0002
            if len(self.executed)==2:self.contacts=[self.contact(self.target,self.table,[0,0,.74],[0,0,1],[0,0,.001962])]
            return True
        self.task.take_dense_action=execute;self.run_approach()
        self.assertEqual(len(seen),2);self.assertAlmostEqual(seen[0][0][2],.9995);self.assertAlmostEqual(seen[1][0][2],.999)
        self.assertTrue(seen[1][1]['feedback']);self.assertAlmostEqual(seen[1][1]['descent'],.001)
        np.testing.assert_array_equal(seen[0][1]['reference'],seen[1][1]['reference'])
    def test_far_above_surface_is_not_an_automatic_landing(self):
        self.configure(gap=.01)
        with self.assertRaises(ValueError):self.run_approach()
        self.assertEqual(self.executed,[])
    def test_wrong_region_is_rejected_before_planning(self):
        self.configure();self.target.pose=sapien.Pose([.5,0,.741947],[.5,.5,.5,.5])
        with self.assertRaises(ValueError):self.run_approach()
        self.assertEqual(self.plans,[])
    def test_no_progress_cannot_expand_descent_or_iteration_budget(self):
        self.configure(gap=.002)
        with self.assertRaises(ValueError):self.run_approach()
        self.assertLessEqual(len(self.executed),8)
        self.assertLessEqual(sum(1.-p[2] for p in self.plans),.003+1e-12)
    def test_oversized_feedback_plan_is_never_executed(self):
        self.configure();self.task.left_move_to_pose=lambda target:dict(status='Success',position=np.zeros((251,2)),velocity=np.zeros((251,2)))
        with self.assertRaises(ValueError):self.run_approach()
        self.assertEqual(self.executed,[])
    def test_rejected_execution_is_not_retried(self):
        self.configure()
        def execute(control):self.executed.append(control);return False
        self.task.take_dense_action=execute
        with self.assertRaises(ValueError):self.run_approach()
        self.assertEqual(len(self.executed),1)
    def test_load_on_last_permitted_segment_is_checked_without_extra_motion(self):
        self.configure(gap=.0002)
        def execute(control):
            self.executed.append(control);self.task._sim_step+=10
            if len(self.executed)==8:
                self.contacts=[self.contact(self.target,self.table,[0,0,.74],[0,0,1],[0,0,.001962])]
            return True
        self.task.take_dense_action=execute
        self.run_approach();self.assertEqual(len(self.executed),8)

if __name__=='__main__':unittest.main(verbosity=2)
