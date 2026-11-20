import copy, unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
from envs.task_support.stack_blocks_triarm.cube_candidate import CubeProbe


class TransportEntryTests(unittest.TestCase):
    def fixture(self):
        task = object.__new__(FactoryProbe)
        task._top_transfer = True; task.factory_phase = 'top_transfer'
        task._policy_contact_enabled = False; task.eval_mode = False
        task.plan_success = True; task.need_plan = True
        task.third_joint_path = []; task.third_cnt = 0; task._sim_step = 10
        task._collection_journal = None
        task.get_arm_pose = lambda arm: [0.,0.,1.,1.,0.,0.,0.]
        task.block_2 = NS(actor=object())
        entry = {'entity': task.block_2.actor}
        task._triarm_contact = NS(_entry=lambda a,b:entry, events=[])
        plan = dict(status='Success', position=np.zeros((151,7)), velocity=np.zeros((151,7)))
        return task, entry, plan

    def test_scoped_expert_uses_cartesian_plan_and_caches_it(self):
        task, entry, plan = self.fixture()
        with patch('envs.task_support.stack_blocks_triarm.top_transport.plan_top_transport', return_value=plan) as local, \
             patch.object(CubeProbe, 'third_move_to_pose', return_value=None) as old:
            result = task.third_move_to_pose([0,0,1,1,0,0,0])
        self.assertIs(result, plan); old.assert_not_called(); local.assert_called_once()
        self.assertEqual(len(task.third_joint_path), 1)
        self.assertIsNot(task.third_joint_path[0], plan)

    def test_ordinary_moves_and_policy_keep_original_path_and_timing(self):
        for policy, phase, enabled in [(False,'withdraw_2',False),(True,'top_transfer',True)]:
            task, _, original = self.fixture()
            task.factory_phase=phase; task._top_transfer=enabled; task._policy_contact_enabled=policy
            with patch.object(CubeProbe,'third_move_to_pose',return_value=original) as delegate:
                result=task.third_move_to_pose([0,0,1,1,0,0,0])
            self.assertIs(result,original);delegate.assert_called_once()
            self.assertEqual(task.third_joint_path,[])

    def test_replay_validates_then_consumes_saved_transport_exactly_once(self):
        task, entry, plan = self.fixture()
        task.need_plan=False;task.third_joint_path=[copy.deepcopy(plan)]
        with patch('envs.task_support.stack_blocks_triarm.top_transport.plan_top_transport',return_value=plan) as local:
            result=task.third_move_to_pose([0,0,1,1,0,0,0])
        self.assertIs(result,plan);self.assertEqual(task.third_cnt,1)
        self.assertIsNotNone(local.call_args.kwargs['recorded_plan'])

    def test_cartesian_rejection_never_falls_back_to_global_plan(self):
        task, _, _=self.fixture()
        with patch('envs.task_support.stack_blocks_triarm.top_transport.plan_top_transport',side_effect=ValueError('corridor')), \
             patch.object(CubeProbe,'third_move_to_pose') as old:
            with self.assertRaisesRegex(ValueError,'corridor'):task.third_move_to_pose([0,0,1,1,0,0,0])
        old.assert_not_called();self.assertFalse(task.plan_success)
        self.assertEqual(task.third_joint_path,[])

    def test_continuous_waypoints_reach_actual_planner(self):
        task, _, plan=self.fixture()
        task._top_route_waypoints=[[0,-y,1,1,0,0,0] for y in (.075,.15,.225,.3)]
        with patch('envs.task_support.stack_blocks_triarm.top_transport.plan_top_transport',return_value=plan) as planner:
            task.third_move_to_pose(task._top_route_waypoints[-1])
        self.assertEqual(planner.call_args.kwargs.get('waypoints'),task._top_route_waypoints)

    def test_actual_expert_executes_lift_then_one_horizontal_route(self):
        task, _, _=self.fixture();task._top_transfer=False
        m=np.eye(4);m[2,3]=1.
        points=[np.array([0.,0.,1.03])]+[np.array([0.,-y,1.03]) for y in (.075,.15,.225,.30)]
        task._triarm_contact._middle=lambda:None
        task._triarm_contact.middle={'reference':np.eye(4),'height':.94}
        task._triarm_contact.book=NS(record=lambda actor:NS(state='HELD'))
        task.get_arm_pose=lambda arm:[*m[:3,3],1.,0.,0.,0.]
        task.move_by_displacement=lambda arm,**xyz:xyz
        calls=[];starts=[];drift=np.array([.00002,.0005,-.001])
        def execute(delta):
            starts.append(m[:3,3].copy())
            calls.append(copy.deepcopy(getattr(task,'_top_route_waypoints',None)))
            m[:3,3]+=np.array([delta['x'],delta['y'],delta['z']])
            if len(calls)==1:m[:3,3]+=drift
            return True
        task.move=execute
        with patch('envs.task_support.stack_blocks_triarm.factory_task._matrix',side_effect=lambda actor:m.copy()), \
             patch('envs.task_support.stack_blocks_triarm.factory_task.top_route',return_value=points):
            self.assertTrue(task.prepare_top_transport())
        self.assertEqual(len(calls),2)
        self.assertIsNone(calls[0]);self.assertEqual(len(calls[1]),4)
        via=np.asarray(calls[1]);delta=via[-1,:2]-starts[1][:2]
        np.testing.assert_allclose(via[:,2],starts[1][2],atol=1e-10,rtol=0)
        for point in via:
            offset=point[:2]-starts[1][:2]
            self.assertLess(abs(offset[0]*delta[1]-offset[1]*delta[0]),1e-10)
        self.assertFalse(task._top_transfer)
        self.assertIsNone(getattr(task,'_top_route_waypoints',None))
        calls.clear();starts.clear();m[:3,3]=[0.,0.,1.];drift[0]=.003
        with patch('envs.task_support.stack_blocks_triarm.factory_task._matrix',side_effect=lambda actor:m.copy()), \
             patch('envs.task_support.stack_blocks_triarm.factory_task.top_route',return_value=points):
            with self.assertRaisesRegex(ValueError,'tracking'):task.prepare_top_transport()
        self.assertEqual(len(calls),1)
        self.assertFalse(task._top_transfer)
        calls.clear();starts.clear();m[:3,3]=[0.,0.,1.];drift[0]=.00002
        task._triarm_contact.middle['height']=1.01
        with patch('envs.task_support.stack_blocks_triarm.factory_task._matrix',side_effect=lambda actor:m.copy()), \
             patch('envs.task_support.stack_blocks_triarm.factory_task.top_route',return_value=points):
            with self.assertRaisesRegex(ValueError,'overhead'):task.prepare_top_transport()
        self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main()
