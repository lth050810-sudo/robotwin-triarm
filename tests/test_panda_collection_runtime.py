import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from envs.task_support.stack_blocks_triarm.collection_runtime import PandaCollectionMixin
from envs.task_support.stack_blocks_triarm import collection_runtime as runtime


class Base:
    def setup_demo(self,**kwargs):self.setup_called=True
    def left_move_to_pose(self,pose,**kwargs):
        self.left_joint_path.append(copy.deepcopy(self.plan));return copy.deepcopy(self.plan)
    def _take_picture(self):self.picture_called=True
    def set_path_lst(self,args):self.paths_called=True


class Task(PandaCollectionMixin,Base):pass


class RuntimeCollectionTests(unittest.TestCase):
    def setUp(self):
        self.t=Task();self.t._collection_active=False;self.t._collection_journal=None
        self.t.plan=dict(status='Success',position=[[0.]*7,[.1]*7],velocity=[[0.]*7]*2)
        self.t.left_joint_path=[];self.t.left_cnt=0;self.t.need_plan=True;self.t.plan_success=True

    def test_default_expert_path_is_unchanged(self):
        self.assertEqual(self.t.left_move_to_pose([0,0,1,1,0,0,0]),self.t.plan)
        self.assertEqual(len(self.t.left_joint_path),1)

    def test_feedback_plans_are_fresh_without_nominal_path_consumption(self):
        j=NS(feedback_scope=True,record_adaptive=Mock());self.t._collection_journal=j
        self.t.need_plan=False;self.t.robot=NS(left_plan_path=Mock(return_value=self.t.plan))
        target=[0,0,1,1,0,0,0];self.t.left_move_to_pose(target)
        self.assertEqual(self.t.left_cnt,0);self.assertEqual(self.t.left_joint_path,[])
        self.t.robot.left_plan_path.assert_called_once_with(target,constraint_pose=None)
        j.record_adaptive.assert_called_once()

    def test_invalid_collection_mode_rejects_before_setup(self):
        for args in ({'panda_stack_collection_v1':'yes'},
                     {'panda_stack_collection_v1':True,'need_plan':False},
                     {'panda_stack_collection_v1':True,'eval_mode':True}):
            with self.subTest(args=args),self.assertRaises(ValueError):self.t.setup_demo(**args)
            self.assertFalse(getattr(self.t,'setup_called',False))

    def test_existing_raw_cache_is_refused_before_base_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            self.t._collection_active=True;self.t._collection_journal=NS()
            self.t.save_data=True;self.t.save_dir=directory;self.t.ep_num=0;self.t.FRAME_IDX=0
            path=Path(directory)/'.cache/episode0';path.mkdir(parents=True)
            old=path/'0.pkl';old.write_bytes(b'preserve-existing-data')
            with self.assertRaises(FileExistsError):self.t._take_picture()
            self.assertEqual(old.read_bytes(),b'preserve-existing-data')
            self.assertFalse(getattr(self.t,'picture_called',False))

    def test_setup_steps_are_not_recorded_as_demonstration(self):
        self.t._collection_active=True;self.t.save_data=True;self.t._collection_journal=None
        self.t._take_picture();self.assertFalse(getattr(self.t,'picture_called',False))

    def test_unversioned_panda_cache_write_is_blocked(self):
        with self.assertRaises(ValueError):self.t.save_traj_data(0)

    def test_only_explicit_fixed_panda_collection_entry_is_admitted(self):
        runtime.require_fixed_cli({'task_name':'other_dual'},None)
        runtime.require_fixed_cli({'task_name':'stack_blocks_triarm','panda_stack_collection_v1':True},[0,1,2])
        for args,seeds in (({'task_name':'stack_blocks_triarm'},[0]),
                           ({'task_name':'stack_blocks_triarm','panda_stack_collection_v1':True},None),
                           ({'task_name':'other_dual','panda_stack_collection_v1':True},[0])):
            with self.subTest(args=args),self.assertRaises(ValueError):runtime.require_fixed_cli(args,seeds)

if __name__=='__main__':unittest.main()
