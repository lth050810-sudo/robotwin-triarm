import copy,unittest
from types import SimpleNamespace as NS
from test_panda_collection_contract import fixture
from envs.task_support.stack_blocks_triarm.collection_journal import CollectionJournal


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.args,self.cache=fixture()
        self.task=NS(_sim_step=10,_sim_time=.04,factory_phase='approach_0',need_plan=True,
                     scene=NS(get_timestep=lambda:.004))
        self.reader=lambda task:dict(measured={'vector':[0.]*24},targets={'vector':[1.]*24},drives=[])

    def journal(self,replay=False):
        self.task.need_plan=not replay
        return CollectionJournal(self.task,self.args,{'source':'frozen'},
                                 contract=self.cache['panda_stack_v1'] if replay else None,
                                 snapshot_reader=self.reader)

    def test_nominal_reference_and_packet_are_frozen(self):
        j=self.journal();plan=copy.deepcopy(self.cache['left_joint_path'][0])
        j.record_plan('left',0,[0,0,1,1,0,0,0],None,plan)
        control={'left_arm':plan};j.begin_control(control)
        plan['position'][0][0]=99
        self.task._sim_step+=2;j.end_control(True)
        self.assertEqual(j.controls[0]['plan_refs'],[0])
        self.assertEqual(j.controls[0]['control']['left_arm']['position'][0][0],0)
        self.assertIsNone(j.active_control)

    def test_replay_records_requested_and_cached_target_separately(self):
        j=self.journal(True);plan=self.cache['left_joint_path'][0]
        j.record_plan('left',0,[.0001,0,1,1,0,0,0],None,plan)
        self.assertEqual(j.planned_calls[0]['target'][0],0)
        self.assertEqual(j.lineage[0]['requested_target'][0],.0001)
        self.assertEqual(j.cursor.plan_index,1)

    def test_fresh_feedback_never_consumes_cached_nominal_path(self):
        j=self.journal(True);self.task.factory_phase='place_0'
        plan=self.cache['left_joint_path'][0]
        target=[0,0,.9995,1,0,0,0];reference=[0,0,1,1,0,0,0]
        for _ in range(2):j.record_adaptive('left','feedback_setdown',target,plan,reference=reference,descent=.0005)
        self.assertEqual(j.cursor.plan_index,0);self.assertEqual(j.cursor.local_index,0)
        self.task.factory_phase='place_2'
        j.record_adaptive('third','local_setdown',[0,0,.99,1,0,0,0],plan)
        self.assertEqual(j.cursor.local_index,1);self.assertEqual(j.cursor.plan_index,0)

    def test_failed_control_and_pending_path_cannot_complete(self):
        j=self.journal();j.begin_control({'left_arm':self.cache['left_joint_path'][0]});j.end_control(False)
        with self.assertRaises(ValueError):j.assert_finished()
        j=self.journal();j.record_plan('left',0,[0,0,1,1,0,0,0],None,self.cache['left_joint_path'][0])
        with self.assertRaises(ValueError):j.assert_finished()

    def test_grasp_replay_supplies_only_commands(self):
        j=self.journal(True)
        row=j.select_grasp('arm_0',.08,0.)
        self.assertEqual(set(row),{'arm','pre_dis','target_dis','pre','grasp'})
        self.assertEqual(j.selected_grasp('arm_0'),row)
        with self.assertRaises(ValueError):j.select_grasp('arm_0',.08,0.)

    def test_direct_gripper_commands_are_not_mislabelled_as_measured_holds(self):
        j=self.journal();j.begin_control({'left_gripper':dict(result=[1.,.5],num_step=2,per_step=-.5)})
        self.task._sim_step+=2;j.end_control(True)
        self.assertEqual(j.controls[0]['origin'],'expert_checked')
        self.assertEqual(j.controls[0]['control']['left_gripper']['result'],[1.,.5])

if __name__=='__main__':unittest.main()
