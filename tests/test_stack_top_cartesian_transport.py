import importlib, unittest
from types import SimpleNamespace as NS
import numpy as np
import test_tri_panda_setdown as fixtures


class TopCartesianTransportTests(unittest.TestCase):
    def setUp(self):
        fixtures.PandaSetdownTests.setUp(self)
        self.task.factory_task_version = 'factory-stack-v1'
        self.task.factory_phase = 'top_transfer'
        self.task._top_transfer = True
        self.task._policy_contact_enabled = False
        self.task.eval_mode = False
        self.entry['entity'] = object()
        self.task.block_2 = NS(actor=self.entry['entity'])
        self.task._triarm_contact = NS(
            _entry=lambda actor, arm: self.entry,
            book=NS(record=lambda actor: self.entry['record']))
        self.target = [0., -.075, 1., 1., 0., 0., 0.]

    def run_plan(self, recorded=None):
        module = importlib.import_module('envs.task_support.stack_blocks_triarm.top_transport')
        return module.plan_top_transport(self.task, self.entry, self.target, recorded_plan=recorded)

    def test_horizontal_translation_has_no_vertical_excursion_or_rotation(self):
        p = self.run_plan(); q = p['position']; v = p['velocity']
        self.assertEqual(q.shape[1], 7)
        np.testing.assert_allclose(q[:, 0], 0., atol=2e-7)
        np.testing.assert_allclose(q[:, 2], 1., atol=2e-7)
        np.testing.assert_allclose(q[:, 3:6], 0., atol=2e-7)
        self.assertTrue(np.all(np.diff(q[:, 1]) <= 1e-8))
        np.testing.assert_array_equal(q[0], self.q[:7])
        np.testing.assert_array_equal(v[[0, -1]], np.zeros((2, 7)))
        self.assertLessEqual(abs(v).max(), .5)
        self.assertLessEqual(abs(np.gradient(v, .004, axis=0)).max(), 1.)
        np.testing.assert_array_equal(self.live, self.q)
        self.assertEqual(self.task._sim_step, 100)

    def test_vertical_staging_is_monotone_down_without_rebound(self):
        self.task.factory_phase = 'top_staging'
        self.target = [0., 0., .985, 1., 0., 0., 0.]
        p = self.run_plan()
        self.assertTrue(np.all(np.diff(p['position'][:, 2]) <= 1e-8))

    def test_registered_held_expert_scope_is_required(self):
        for field, value in [('factory_phase', 'place_2'), ('_top_transfer', False),
                             ('_policy_contact_enabled', True), ('eval_mode', True)]:
            old = getattr(self.task, field); setattr(self.task, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError): self.run_plan()
            setattr(self.task, field, old)
        self.entry['record'].state = 'FREE'
        with self.assertRaises(ValueError): self.run_plan()

    def test_other_actor_and_side_cannot_use_scoped_transport(self):
        self.entry['side'] = 'left'
        with self.assertRaises(ValueError): self.run_plan()
        self.entry['side'] = 'third'; self.task.block_2.actor = object()
        with self.assertRaises(ValueError): self.run_plan()

    def test_segment_and_orientation_bounds_reject_before_ik(self):
        for target in ([0., -.10, 1., 1., 0., 0., 0.], [0., -.075, 1., 0., 1., 0., 0.],
                       [0., float('nan'), 1., 1., 0., 0., 0.]):
            self.target = target
            with self.subTest(target=target), self.assertRaises(ValueError): self.run_plan()
        self.assertEqual(self.calls, 0)

    def test_saved_path_reuses_exact_samples_without_ik(self):
        p = self.run_plan(); calls = self.calls
        replay = self.run_plan(p)
        np.testing.assert_array_equal(replay['position'], p['position'])
        self.assertEqual(calls, self.calls)

    def test_saved_path_cannot_hide_oscillation_wrong_feedforward_or_masks(self):
        for kind in ('excursion', 'velocity', 'mask'):
            p = self.run_plan()
            if kind == 'excursion': p['position'][len(p['position'])//2, 2] += .005
            elif kind == 'velocity': p['velocity'][3, 1] += .1
            else: p['update_mask'] = [False]*len(p['position'])
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.run_plan(p)

    def test_native_ik_fk_failures_and_mutation_reject_without_fallback(self):
        for mode in ('ik_fail', 'nan', 'inactive', 'branch', 'initial_fk_bad', 'fk_bad', 'scene_step'):
            self.mode = mode; self.calls = 0; self.task._sim_step = 100
            with self.subTest(mode=mode), self.assertRaises(ValueError): self.run_plan()

    def test_original_joint_limits_remain_enforced(self):
        self.limits[1, 0] = -.01
        with self.assertRaises(ValueError): self.run_plan()


if __name__ == '__main__': unittest.main()
