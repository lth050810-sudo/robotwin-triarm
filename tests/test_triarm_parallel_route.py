import unittest
from types import SimpleNamespace as NS
from envs.robot.triarm_parallel_task import ParallelSortMixin
from scripts.collection_contract import replay_arguments

class Parent:
    def move(self,*a,**kw):return 'legacy'
class Task(ParallelSortMixin,Parent):pass

class RouteTests(unittest.TestCase):
    def test_disabled_mode_uses_legacy_move(self):self.assertEqual(Task().move(None),'legacy')
    def test_parallel_requires_schedule_metadata_on_replay(self):
        args=dict(robot_mode='tri_arm',parallel_sort=True,arm_joint_dims=[2,2,2])
        cache={s+'_joint_path':[] for s in ('left','right','third')}
        with self.assertRaises(ValueError):replay_arguments(args,cache)
    def test_parallel_cache_cannot_silently_replay_sequential(self):
        args=dict(robot_mode='tri_arm',arm_joint_dims=[2,2,2])
        cache={s+'_joint_path':[] for s in ('left','right','third')}
        cache['parallel_sort_v1']={'schedules':[]}
        with self.assertRaises(ValueError):replay_arguments(args,cache)
    def test_historical_cache_keeps_original_arguments(self):
        args=dict(robot_mode='tri_arm',arm_joint_dims=[2,2,2])
        cache={s+'_joint_path':[] for s in ('left','right','third')}
        result=replay_arguments(args,cache);self.assertFalse(result['need_plan']);self.assertNotIn('parallel_sort_v1',result)
    def test_null_marker_cannot_borrow_preexisting_argument_schedule(self):
        args=dict(robot_mode='tri_arm',parallel_sort=True,arm_joint_dims=[2,2,2],parallel_sort_v1={'schedules':[{'phase':'stale','delays':{}}]})
        cache={s+'_joint_path':[] for s in ('left','right','third')};cache['parallel_sort_v1']=None
        with self.assertRaises(ValueError):replay_arguments(args,cache)
    def test_replay_metadata_comes_only_from_cache(self):
        args=dict(robot_mode='tri_arm',parallel_sort=False,arm_joint_dims=[2,2,2],parallel_sort_v1={'schedules':[{'phase':'stale','delays':{}}]})
        cache={s+'_joint_path':[] for s in ('left','right','third')}
        self.assertNotIn('parallel_sort_v1',replay_arguments(args,cache))
    def test_three_arm_phase_groups_instead_of_complete_arm_turns(self):
        t=Task();t.parallel_sort=True;t.block_0=0;t.block_1=1;t.block_2=2;t.info={};t._parallel_phase=''
        t.grasp_actor=lambda actor,tag,**kw:(tag,[])
        t.move_by_displacement=lambda tag,**kw:(tag,[])
        t.place_actor=lambda actor,tag,**kw:(tag,[])
        t.back_to_origin=lambda tag:(tag,[])
        t.get_sort_target=lambda tag:[0]*7
        calls=[]
        def move(*groups,**kw):calls.append((t._parallel_phase,len(groups)));return True
        t.move=move;t.play_parallel_sort()
        self.assertEqual(calls,[('grasp',3),('lift',3),('transport',3),('retreat',3),('home',3)])

if __name__=='__main__':unittest.main(verbosity=2)
