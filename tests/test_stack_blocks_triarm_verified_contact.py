import importlib.util
import unittest
from types import SimpleNamespace as S
import numpy as np
from envs.task_support.stack_blocks_triarm.factory_criteria import FactorySpec


class Actor:
    def __init__(self, z):
        self.matrix = np.eye(4); self.matrix[:3, 3] = [0, -.08, z]
        self.pose = S(to_transformation_matrix=lambda: self.matrix)
        self.body = S(linear_velocity=np.zeros(3), angular_velocity=np.zeros(3))
    def find_component_by_type(self, kind): return self.body


class TestFactoryContact(unittest.TestCase):
    def test_release_approach_preserves_original_travel_depth_bounds_without_load(self):
        from envs.task_support.stack_blocks_triarm.factory_contact import release_descent
        self.assertIsNone(release_descent(.0002,0.))
        self.assertEqual(release_descent(.0013,0.),.0005)
        self.assertIsNone(release_descent(-.0005,.002))
        for gap,moved in [(.0031,0.),(-.0011,0.),(.0006,.003),(float('nan'),0.)]:
            with self.subTest(gap=gap,moved=moved),self.assertRaises(ValueError):release_descent(gap,moved)

    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('envs.task_support.stack_blocks_triarm.factory_contact'),
                             'Task-local support controller not implemented')
        from envs.task_support.stack_blocks_triarm.factory_contact import FactoryController
        self.Controller = FactoryController

    def fixture(self):
        blue, red, green, table = Actor(.765), Actor(.815), Actor(.865), object()
        actors = [blue, red, green, table]; records = {}
        c = object.__new__(self.Controller)
        c.spec = FactorySpec(); c.foundation = None; c.middle = None
        c.stack_registered = True; c.top_registered = True; c.entries = {}
        c.events = []; c.stack_samples = []; c.top_samples = []
        c._callback_live_proofs = None; c._batch_closing = None; c._batch_holding_commands = {}
        c.task = S(block_0=S(actor=blue), block_1=S(actor=red), block_2=S(actor=green),
                   table=table, STACK_XY=(0, -.08), table_z_bias=0, _sim_step=1,
                   scene=S(get_all_actors=lambda: actors, get_timestep=lambda: .004))
        c.book = S(record=lambda actor: records.get(actor))
        c.profile = dict(depth_m=.001, support_speed_m_s=.1)
        points = [dict(local=[0, -.08, .79], normal=[0, 0, 1], impulse=[0, 0, 0], separation=0.)]
        c._points = lambda *args: points
        c._pair_keys = lambda: ('blue', 'table', 'red')
        c._top_keys = lambda: ('red', 'green')
        return c, blue, red, green, actors, records, points

    def test_support_speed_and_zero_reported_load_are_diagnostic_only(self):
        c, blue, red, green, actors, records, points = self.fixture()
        blue.body.linear_velocity[0] = .012
        blue.body.angular_velocity[0] = .12
        c.seal_foundation()
        self.assertFalse(c._foundation()['loaded'])
        red.body.angular_velocity[0] = .1
        c.seal_middle()
        self.assertFalse(c._middle()['loaded'])
        self.assertEqual(red.body.angular_velocity[0], .1)

    def test_identity_and_release_ownership_still_required(self):
        c, blue, red, green, actors, records, points = self.fixture()
        c.seal_foundation(); records[red] = S(state='HELD')
        with self.assertRaises(ValueError): c.seal_middle()
        records.clear(); c.seal_middle(); actors.remove(red)
        with self.assertRaises(ValueError): c._middle()

    def test_ten_mm_offset_allowed_without_ninety_percent_overlap(self):
        c, blue, red, green, actors, records, points = self.fixture()
        c.seal_foundation(); red.matrix[0, 3] = .010
        self.assertFalse(c._released_pair()['loaded'])

    def test_force_depth_and_side_collision_are_not_relaxed(self):
        for change in [dict(impulse=[0, 0, .0401]), dict(separation=-.0011),
                       dict(normal=[1, 0, 0])]:
            with self.subTest(change=change):
                c, blue, red, green, actors, records, points = self.fixture()
                c.seal_foundation(); points[0].update(change)
                with self.assertRaises(ValueError): c._released_pair()

    def test_exact_registered_pairs_only_unrelated_collisions_remain(self):
        c, blue, red, green, actors, records, points = self.fixture()
        c.seal_foundation(); c.seal_middle()
        answer = dict(collisions=[['blue', 'table'], ['red', 'blue'], ['green', 'red'],
                                  ['green', 'blue'], ['green', 'robot/link']], warnings=[])
        result = c.classify_current(answer)
        self.assertEqual(result['collisions'], [['green', 'blue'], ['green', 'robot/link']])

    def test_shadow_keeps_invalid_predicted_stack_and_other_pairs_blocked(self):
        c, blue, red, green, actors, records, points = self.fixture()
        c.seal_foundation(); c.seal_middle()
        predicted = green.matrix.copy()
        objects = dict(blue=S(pose=blue.pose), red=S(pose=red.pose),
                       green=S(pose=S(to_transformation_matrix=lambda: predicted)))
        answer = dict(collisions=[['green', 'red'], ['green', 'robot/link']], warnings=[])
        self.assertEqual(c.classify_shadow([], objects, answer)['collisions'], [['green', 'robot/link']])
        predicted[0, 3] = .045
        with self.assertRaises(ValueError): c.classify_shadow([], objects, answer)

    def test_release_geometry_without_fabricated_force_or_success_flag(self):
        c, blue, red, green, actors, records, points = self.fixture()
        c.seal_foundation(); c.seal_middle()
        e = dict(index=2, entity=green, actor=c.task.block_2,
                 support=S(kind='placement', surface=red))
        self.assertTrue(c.release_geometry(e))
        self.assertEqual(points[0]['impulse'], [0, 0, 0])
        green.matrix[2, 3] += .02
        self.assertFalse(c.release_geometry(e))
