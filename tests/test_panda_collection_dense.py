import copy,unittest
from envs.task_support.stack_blocks_triarm.collection_validation import validate_dense


def data():
    snapshot=lambda q,t:dict(measured={'vector':[q]*24},targets={'vector':[t]*24},drives=[])
    initial=dict(step=10,time=.04,**snapshot(0,0))
    frames=[]
    for i in range(2):
        frames.append(dict(start_step=10+i,end_step=11+i,start_time=.04+i*.004,end_time=.044+i*.004,
                           phase='place_0',control_sequence=0,before=snapshot(i,.5+i),
                           after=snapshot(i+1,.8+i),rejected=False))
    return dict(initial=initial,frames=frames,samples=[dict(frame_index=0,**initial),
                dict(frame_index=1,step=12,time=.048,**snapshot(2,1.8))],
                controls=[dict(sequence=0,start_step=10,end_step=12)],completed=True)


class DenseValidationTests(unittest.TestCase):
    def test_every_command_interval_and_feedback_transition_is_accounted(self):
        self.assertEqual(validate_dense(data())['physical_frames'],2)

    def test_missing_or_duplicate_physics_frame_rejects(self):
        for change in ('missing','duplicate','time','before_state','rejected','orphan_control'):
            value=data()
            if change=='missing':value['frames'].pop()
            elif change=='duplicate':value['frames'][1]=copy.deepcopy(value['frames'][0])
            elif change=='time':value['frames'][0]['end_time']+=.001
            elif change=='before_state':value['frames'][1]['before']['measured']['vector'][0]=99
            elif change=='rejected':value['frames'][0]['rejected']=True
            else:value['frames'][0]['control_sequence']=1
            with self.subTest(change=change),self.assertRaises(ValueError):validate_dense(value)

    def test_corrupt_sample_or_nonfinite_target_rejects(self):
        for change in ('sample_state','sample_time','sample_id','target'):
            value=data()
            if change=='sample_state':value['samples'][1]['measured']['vector'][0]=99
            elif change=='sample_time':value['samples'][1]['time']+=.001
            elif change=='sample_id':value['samples'][1]['frame_index']=2
            else:value['frames'][1]['before']['targets']['vector'][0]=float('nan')
            with self.subTest(change=change),self.assertRaises(ValueError):validate_dense(value)

    def test_sampled_target_is_not_mislabelled_as_the_previous_applied_command(self):
        value=data();value['samples'][1]['targets']['vector']=[9.]*24
        # A target may change between physics steps. It must match the raw
        # sampled observation, not be invented as the previous step's command.
        self.assertEqual(validate_dense(value)['image_samples'],2)

if __name__=='__main__':unittest.main()
