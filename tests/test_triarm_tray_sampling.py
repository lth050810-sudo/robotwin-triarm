"""Real layout logic; only scene/asset creation is replaced by a recording scene.

Catch fixed-tray dead ends, premature actor creation, relaxed distance checks,
unbounded retries, changed domains and non-deterministic sampling.
"""
import importlib
from itertools import combinations
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import sapien

module = importlib.import_module('envs.place_three_objects_tray_triarm')
Task = module.place_three_objects_tray_triarm
NAMES = ('tray', 'bottle', 'cup', 'block')
DOMAINS = {
    'tray': ((-.015, .015), (-.035, -.005)),
    'bottle': ((-.29, -.21), (-.15, -.04)),
    'cup': ((.21, .29), (-.15, -.04)),
    'block': ((-.055, .055), (.19, .27)),
}
RADII = dict(tray=.19, bottle=np.hypot(.03382, .03433),
             cup=np.hypot(.04321, .04345), block=np.hypot(.01894, .07535))
VALID = dict(tray=(0., -.034), bottle=(-.28, -.14),
             cup=(.28, -.14), block=(.05, .269))
BAD_TRAY = (.009022337384521961, -.005952152889221907)


class RecordingActor:
    def __init__(self, pose):
        self.pose = pose
    def set_name(self, value): self.name = value
    def set_mass(self, value): self.mass = value
    def get_pose(self): return self.pose


class SamplingTest(unittest.TestCase):
    def setUp(self):
        self.rng_state = np.random.get_state()
        self.addCleanup(np.random.set_state, self.rng_state)
        self.task = Task()
        self.task.add_prohibit_area = lambda *a, **k: None
        self.task._refresh_tray_regions = lambda: None
        self.created = []
        self.draws = []
        self.trays = 0

    def create(self, **kw):
        actor = RecordingActor(kw['pose'])
        self.created.append(dict(actor=actor, draws=len(self.draws), **kw))
        return actor

    def name_of(self, kw):
        for name, (xs, ys) in DOMAINS.items():
            if tuple(kw['xlim']) == xs and tuple(kw['ylim']) == ys:
                return name
        self.fail('sampler changed an original XY domain: ' + repr(kw))

    def controlled(self, mode):
        def draw(**kw):
            name = self.name_of(kw)
            self.draws.append(name)
            if name == 'tray':
                self.trays += 1
            bad = mode == 'always_impossible' or (mode == 'first_impossible' and self.trays == 1)
            xy = BAD_TRAY if name == 'tray' and bad else VALID[name]
            if name == 'block' and bad:
                xy = (0., .22)
            if mode == 'first_exhausted' and self.trays == 1 and name == 'block':
                xy = (0., .19)  # domain feasible, but this candidate fails
            return sapien.Pose([*xy, .741], kw['qpos'])
        return draw

    def load(self, draw):
        with patch.object(module, 'rand_pose', draw), patch.object(module, 'create_actor', self.create):
            try:
                self.task.load_actors()
            except RuntimeError as error:
                self.fail('layout should recover before actor creation: ' + str(error))

    def test_seed1_tray_dead_end_resamples_whole_layout_without_partial_actors(self):
        self.load(self.controlled('first_impossible'))
        self.assertEqual(self.trays, 2)
        self.assertEqual(len(self.created), 4)
        np.testing.assert_allclose(self.task.tray.get_pose().p[:2], VALID['tray'], atol=1e-8)
        self.assertEqual(self.created[0]['draws'], len(self.draws))
        # The impossible tray is rejected without wasting block pose draws.
        self.assertEqual(self.draws.count('block'), 1)

    def test_finite_infeasible_budget_fails_without_creating_any_task_actor(self):
        with patch.object(module, 'rand_pose', self.controlled('always_impossible')), \
                patch.object(module, 'create_actor', self.create):
            with self.assertRaises(RuntimeError):
                self.task.load_actors()
        self.assertEqual(len(self.created), 0)
        self.assertEqual(self.trays, 50)
        self.assertEqual(self.draws.count('block'), 0)

    def test_pose_budget_exhaustion_restarts_layout_not_partial_scene(self):
        self.load(self.controlled('first_exhausted'))
        self.assertEqual(self.trays, 2)
        self.assertEqual(self.draws.count('block'), 51)
        self.assertEqual(len(self.created), 4)
        self.assertEqual(self.created[0]['draws'], len(self.draws))

    def test_feasible_first_layout_is_preserved_but_created_only_after_validation(self):
        self.load(self.controlled('valid'))
        self.assertEqual(self.draws, list(NAMES))
        self.assertEqual([r['draws'] for r in self.created], [4]*4)
        for name in NAMES:
            actor = getattr(self.task, name)
            np.testing.assert_allclose(actor.get_pose().p[:2], VALID[name], atol=1e-8)
            self.assertEqual(actor.name, 'triarm_' + name)
        self.assertEqual([r['is_static'] for r in self.created], [True, False, False, False])

    def test_exact_25mm_boundary_is_rejected_and_larger_gap_is_accepted(self):
        threshold = float(RADII['bottle']) + .19 + .025
        # Float64 boundary fixture avoids SAPIEN float32 quantization.
        poses = iter([NS(p=np.array([threshold, 0., .741])),
                      NS(p=np.array([threshold + 1e-6, 0., .741]))])
        occupied = [(np.zeros(2), .19)]
        with patch.object(module, 'rand_pose', lambda **k: next(poses)), \
                patch.object(module, 'create_actor', self.create):
            actor = self.task._create_reachable_actor('bottle', [0, 1], [0, 1], occupied)
        self.assertEqual(actor.get_pose().p[0], threshold + 1e-6)
        self.assertEqual(len(occupied), 2)

    def test_nontray_occupied_object_is_not_ignored(self):
        occupied = [(np.array([10., 10.]), .19), (np.array([0., 0.]), .1)]
        poses = iter([NS(p=np.array([.1, 0., .741])), NS(p=np.array([.3, 0., .741]))])
        with patch.object(module, 'rand_pose', lambda **k: next(poses)), \
                patch.object(module, 'create_actor', self.create):
            actor = self.task._create_reachable_actor('block', [0, 1], [0, 1], occupied)
        self.assertEqual(actor.get_pose().p[0], .3)

    def test_seeded_layouts_keep_all_original_domains_and_all_six_pair_gaps(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                np.random.seed(seed)
                self.created.clear()
                self.load(module.rand_pose)
                poses = {n: getattr(self.task, n).get_pose().p for n in NAMES}
                for name, (xs, ys) in DOMAINS.items():
                    self.assertGreaterEqual(poses[name][0], xs[0] - 1e-8)
                    self.assertLessEqual(poses[name][0], xs[1] + 1e-8)
                    self.assertGreaterEqual(poses[name][1], ys[0] - 1e-8)
                    self.assertLessEqual(poses[name][1], ys[1] + 1e-8)
                for a, b in combinations(NAMES, 2):
                    self.assertGreater(np.linalg.norm(poses[a][:2] - poses[b][:2]),
                                       RADII[a] + RADII[b] + .025)

    def test_same_seed_repeats_identical_layout_and_rng_state(self):
        outcomes = []
        for _ in range(2):
            np.random.seed(1)
            self.load(module.rand_pose)
            outcomes.append(([getattr(self.task, n).get_pose().p.tolist() for n in NAMES],
                             np.random.random()))
        self.assertEqual(outcomes[0], outcomes[1])


if __name__ == '__main__':
    unittest.main()
