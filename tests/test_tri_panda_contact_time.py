import json,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np,sapien
from envs.robot.triarm_contact import ContactController
from envs.robot.triarm_contact_geometry import check_pad

class ContactTimeTests(unittest.TestCase):
    def setUp(self):
        self.finger=sapien.Entity();self.block=sapien.Entity()
        self.pad=json.loads((Path(__file__).resolve().parents[1]/'env_cfg/stack_blocks_triarm_contact.json').read_text())['pads'][0][0]
        self.point=np.asarray(self.pad['triangles'][0]).mean(0)
        self.samples=[];self.task=NS(_sim_step=10,scene=NS(get_contacts=lambda:self.samples))
        self.c=object.__new__(ContactController);self.c.task=self.task
        self.c.entries={'block':{'fingers':[NS(entity=self.finger)]}}
        self.c._native_contact_frames=None;self.c._native_contact_step=None
    def contact(self,point):
        self.samples=[NS(bodies=[NS(entity=self.finger),NS(entity=self.block)],points=[NS(
            position=point,normal=np.array([0,1,0]),impulse=np.array([0,.004,0]),separation=0.)])]
    def check(self):return check_pad(self.c.finger_contact_points(self.finger,self.block),self.pad,dt=.004,force_limit=10,depth_limit=.001)
    def test_solver_points_use_preintegration_finger_frame(self):
        self.c.capture_contact_frames();self.task._sim_step+=1
        self.finger.set_pose(sapien.Pose([0,0,-.01]))
        self.contact(self.point)
        self.assertTrue(self.check()['loaded'])
        np.testing.assert_allclose(self.c.finger_contact_points(self.finger,self.block)[0]['local'],self.point)
    def test_current_pose_cannot_hide_contact_outside_solver_pad(self):
        self.c.capture_contact_frames();self.task._sim_step+=1
        self.finger.set_pose(sapien.Pose([0,0,.01]));self.contact(self.point+[0,0,.01])
        with self.assertRaises(ValueError):self.check()
    def test_missing_or_stale_snapshot_rejects_nonempty_contacts(self):
        self.contact(self.point)
        with self.assertRaises(ValueError):self.check()
        self.c.capture_contact_frames();self.task._sim_step+=2
        with self.assertRaises(ValueError):self.check()
    def test_empty_contacts_grant_no_authority_without_snapshot(self):
        self.assertEqual(self.c.finger_contact_points(self.finger,self.block),[])
    def test_executor_captures_before_integration_and_checks_after(self):
        from envs._base_task import Base_Task
        events=[]
        guard=NS(check=lambda stage:events.append(stage) or True)
        task=NS(robot_mode='tri_arm',_get_execution_guard=lambda:guard,
            robot=NS(apply_passive_forces=lambda:None),_sim_step=0,_sim_time=0.,
            _triarm_contact=NS(capture_contact_frames=lambda:events.append('capture')),
            scene=NS(step=lambda:events.append('physics'),get_timestep=lambda:.004))
        Base_Task._step_scene(task)
        self.assertEqual(events,['before_step','capture','physics','after_step'])
        self.assertEqual(task._sim_step,1)

if __name__=='__main__':unittest.main()
