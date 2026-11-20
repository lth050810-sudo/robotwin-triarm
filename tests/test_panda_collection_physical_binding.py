import copy,unittest
from test_panda_collection_dense import data
from envs.task_support.stack_blocks_triarm import collection_validation as v


class PhysicalBindingTests(unittest.TestCase):
    def fixture(self):
        value=data();trace=[]
        for row in value['frames']:
            after=row['after'];trace.append(dict(step=row['end_step'],arm_feedback=[dict(tracking=dict(
                measured=after['measured']['vector'][8*i:8*i+7],target=after['targets']['vector'][8*i:8*i+7])) for i in range(3)]))
        return value,trace

    def test_saved_physics_and_dense_feedback_agree_on_every_step(self):
        value,trace=self.fixture()
        self.assertEqual(v.validate_physical_binding(value,trace)['matched_physical_frames'],2)

    def test_missing_frame_state_or_target_disagreement_rejects(self):
        for mode in ('missing','duplicate','measured','target'):
            value,trace=self.fixture()
            if mode=='missing':trace.pop()
            elif mode=='duplicate':trace.append(copy.deepcopy(trace[-1]))
            else:trace[0]['arm_feedback'][1]['tracking'][mode][0]+=1
            with self.subTest(mode=mode),self.assertRaises(ValueError):v.validate_physical_binding(value,trace)

if __name__=='__main__':unittest.main()
