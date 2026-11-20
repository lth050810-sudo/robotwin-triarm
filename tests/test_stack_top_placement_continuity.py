import unittest
from test_stack_blocks_triarm_expert import FlowFixture
from envs.task_support.stack_blocks_triarm.expert import play_stack


class PlacementContinuityTests(unittest.TestCase):
    def test_third_preplacement_matches_the_existing_15mm_staging_height(self):
        task = FlowFixture()
        requests = []
        original = task.place_actor
        def record(actor, arm, **kwargs):
            requests.append((arm.canonical, kwargs))
            return original(actor, arm, **kwargs)
        task.place_actor = record
        play_stack(task)
        self.assertEqual([arm for arm, _ in requests], ['arm_0', 'arm_1', 'arm_2'])
        self.assertEqual(requests[2][1]['pre_dis'], .015,
                         'Third placement must not climb back from15mm to80mm')
        self.assertEqual([r[1]['pre_dis'] for r in requests[:2]], [.08, .08])
        for _, request in requests:
            self.assertEqual(request['dis'], 0.)
            self.assertTrue(request['is_open'])
            self.assertEqual(request['pre_dis_axis'], [0., 0., -1.])

    def test_failed_third_staging_never_starts_placement_or_release(self):
        task = FlowFixture()
        task.stage_top_for_placement = lambda: False
        with self.assertRaisesRegex(ValueError, 'top staging'):
            play_stack(task)
        self.assertNotIn('place2', task.events)
        self.assertEqual(task.states[2], 'HELD')


if __name__ == '__main__': unittest.main()
