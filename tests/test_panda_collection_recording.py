"""Applied commands precede physics; measured feedback and sampled targets follow it."""
import copy,unittest
from types import SimpleNamespace as NS
from envs.task_support.stack_blocks_triarm.collection_recording import StepJournal


class StepRecordingTests(unittest.TestCase):
    def setUp(self):
        self.task=NS(_sim_step=10,_sim_time=.04,factory_phase='place_0')
        self.state={'measured':{'vector':[0.]*24},'targets':{'vector':[1.]*24},'drives':[{'target':1.}]}
        self.j=StepJournal(self.task,reader=lambda task:copy.deepcopy(self.state))

    def test_actual_prephysics_command_and_postfeedback_are_separate(self):
        self.j.before_step()
        self.state['measured']['vector'][0]=.5
        self.state['targets']['vector'][0]=.8
        self.task._sim_step+=1;self.task._sim_time+=.004
        self.j.after_step()
        row=self.j.frames[0]
        self.assertEqual(row['before']['targets']['vector'][0],1.)
        self.assertEqual(row['after']['measured']['vector'][0],.5)
        self.assertEqual(row['after']['targets']['vector'][0],.8)
        self.assertEqual((row['start_step'],row['end_step']),(10,11))

    def test_missing_pre_snapshot_or_skipped_step_rejects(self):
        with self.assertRaises(ValueError):self.j.after_step()
        self.j.before_step();self.task._sim_step+=2;self.task._sim_time+=.008
        with self.assertRaises(ValueError):self.j.after_step()

    def test_before_snapshot_cannot_be_replaced(self):
        self.j.before_step();self.state['targets']['vector'][0]=2.
        with self.assertRaises(ValueError):self.j.before_step()
        self.assertEqual(self.j.pending['before']['targets']['vector'][0],1.)

    def test_samples_keep_frame_ids_and_same_step_target_snapshot(self):
        self.j.sample(0)
        self.j.before_step();self.task._sim_step+=1;self.task._sim_time+=.004;self.j.after_step()
        self.state['targets']['vector'][0]=.7
        self.j.sample(1)
        self.assertEqual(self.j.samples[1]['targets']['vector'][0],.7)
        with self.assertRaises(ValueError):self.j.sample(1)

    def test_changed_dt_and_nonfinite_data_reject(self):
        self.j.before_step();self.task._sim_step+=1;self.task._sim_time+=.005
        with self.assertRaises(ValueError):self.j.after_step()
        self.state['measured']['vector'][0]=float('nan')
        with self.assertRaises(ValueError):StepJournal(self.task,reader=lambda task:self.state)

if __name__=='__main__':unittest.main()
