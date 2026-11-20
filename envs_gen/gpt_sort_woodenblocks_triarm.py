from envs.robot.triarm_parallel_task import ParallelSortMixin
from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
from envs.utils import ArmTag
import numpy as np
import sapien

class gpt_sort_woodenblocks_triarm(ParallelSortMixin, sort_woodenblocks_triarm):
    def play_once(self):
        if getattr(self, "parallel_sort", False):
            return self.play_parallel_sort()
        a = ArmTag("arm_0")
        b = ArmTag("arm_1")
        c = ArmTag("arm_2")
        if not self.move(self.grasp_actor(self.block_0, a, contact_point_id=0, pre_grasp_dis=0.08)):
            return
        if not self.move(self.move_by_displacement(a, z=0.10)):
            return
        if not self.move(self.place_actor(self.block_0, a, target_pose=self.get_sort_target(a), pre_dis=0.08, dis=0.0, is_open=True, constrain="free", pre_dis_axis=[0.0, 0.0, -1.0])):
            return
        if not self.move(self.move_by_displacement(a, z=0.10)):
            return
        if not self.move(self.back_to_origin(a)):
            return
        if not self.move(self.grasp_actor(self.block_1, b, contact_point_id=0, pre_grasp_dis=0.08)):
            return
        if not self.move(self.move_by_displacement(b, z=0.10)):
            return
        if not self.move(self.place_actor(self.block_1, b, target_pose=self.get_sort_target(b), pre_dis=0.08, dis=0.0, is_open=True, constrain="free", pre_dis_axis=[0.0, 0.0, -1.0])):
            return
        if not self.move(self.move_by_displacement(b, z=0.10)):
            return
        if not self.move(self.back_to_origin(b)):
            return
        if not self.move(self.grasp_actor(self.block_2, c, contact_point_id=1, pre_grasp_dis=0.08)):
            return
        if not self.move(self.move_by_displacement(c, z=0.10)):
            return
        if not self.move(self.place_actor(self.block_2, c, target_pose=self.get_sort_target(c), pre_dis=0.08, dis=0.0, is_open=True, constrain="free", pre_dis_axis=[0.0, 0.0, -1.0])):
            return
        if not self.move(self.move_by_displacement(c, z=0.10)):
            return
        if not self.move(self.back_to_origin(c)):
            return
        return self.info
